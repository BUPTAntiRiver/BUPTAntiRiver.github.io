[Original Paper](http://arxiv.org/abs/2603.05451)

Since FlashAttention-3 is specialized for H100 architecture, and AI industry has transitioned to B200 and GB200, a newly optimized attention, FlashAttention-4, which targets the newest hardware is a must. Probably next year we will see NVIDIA's new hardware and FlashAttention-5.

Let's see what is the difference between FA4 and previous FAs, also what unique hardware features of Blackwell series were utilized.

# Introduction

For self attention, we know that the quadratic context length complexity is the main bottleneck. Meanwhile, longer context length is very important nowadays. However the development of hardware shows an ***asymmetric scaling of hardware units***. Blackwell B200 doubles the tensor core throughput compared to Hopper H100 (2.25 PFLOPS vs 1 PFLOPS), other functional units (shared memory bandwidth, exponential units, and integer/floating unit ALUs) scale more slowly or remain unchanged. Non-MMA (Matrix Multiply-Accumulate) resources emerge as bottlenecks.

The main algorithmic innovations in FA4 are:

1. **Redesigned software pipeline for maximum overlap** between tensor cores, $\text{softmax}$ computation and memory operations.
2. **Exponential unit bottleneck mitigation** with software emulated exponential functions using polynomial approximation and conditional $\text{softmax}$ rescaling.
3. **Shared memory traffic reduction** by leveraging the new 256 KB of tensor memory (TMEM) to store more intermediate results. They also leverage Blackwell's 2-CTA MMA mode.
4. **Improved scheduling and resource allocation**.

# Background

There are somethings you need to know about attention and Blackwell before moving on. If you know well about FA and only wants to find something new about FA4 then jump to Blackwell new features.

## Multi-Head Attention

We've talked about MHA so many times, and I'm going to do it again! Let $\mathbf{Q,K,V}\in \mathbb{R}^{N\times d}$ be the query, key and value input sequences associated to a single head (multi-head just adds one more $h$ head number dimension), where $N$ is sequence length and $d$ is the head dimension (of one single head). The attention output $\mathbf{O}\in \mathbb{R}^{N\times d}$ is computed as:

$$
\begin{align}
	\mathbf{S} & =\alpha \mathbf{Q}\mathbf{K}^{\top}\in \mathbb{R}^{N\times N}, \\
	\mathbf{P}  & = \text{softmax}(\mathbf{S})\in \mathbb{R}^{N\times N}, \\
	\mathbf{O}  & =\mathbf{P}\mathbf{V}\in \mathbb{R}^{N\times d},
\end{align}
$$

where $\text{softmax}$ is applied row-wise and $\alpha=\frac{1}{\sqrt{ d }}$ is the scaling factor. Also remember we subtract $\text{rowmax}(\mathbf{S})$ from $\mathbf{S}$ in practice for numerical stability.

Given output gradient $\mathbf{dO}\in \mathbb{R}^{N\times d}$, the backward computes:

$$
	\begin{align}
		\mathbf{dV} & =\mathbf{P}^{\top}\mathbf{dO}, \quad\mathbf{dP}=\mathbf{dO}\mathbf{V}^{\top}, \\
		\mathbf{dS} & =\text{dsoftmax}(\mathbf{dP}), \\
		\mathbf{dQ} & =\alpha \mathbf{dS}\mathbf{K},\quad\mathbf{dK}=\alpha \mathbf{dS}^{\top}\mathbf{Q},
	\end{align}
$$

where $\text{dsoftmax}(\mathbf{dP})$ denotes row-wise $\text{softmax}$ gradient $\mathbf{d}s=(\text{diag}(p) -pp^{\top})\mathbf{d}p$ for $p=\text{softmax}(s)$.

## GPU Hardware Characteristics and Execution Model

### Memory hierarchy

There many kinds of memories in GPU, with capacity inversely related to bandwidth. *Global memory* (GMEM) also known as *HBM* (high bandwidth memory) is the off-chip DRAM that is accessible to all streaming multiprocessors (SMs). Next each SM contains a *shared memory* (SMEM) on the chip. Lastly there is the register file within each SM. In FA our goal is trying to keep data on SMEM as long as possible in order to reduce IO overhead.

***Blackwell*** introduces a new memory level called *tensor memory* (TMEM), a 256 KB on-chip memory **per SM** specifically designed for storing intermediate results of tensor core operations. The difference between TMEM and SMEM (comparing them two because they are both on-chip and per-SM) is TMEM is **warp-synchronous and tightly coupled with tensor cores**, enabling matrix multiply-accumulate (MMA) units to ***write outputs directly*** to TMEM without consuming registers.

### Thread hierarchy

(explaining the *warp* you don't understand in last paragraph) The GPU's programming model is organized around logical groupings of execution units called ***threads***. From the finest to coarsest level, the thread hierarchy level is comprised of threads, **warps** (32 threads), **warp groups** (4 contiguous warps), **thread blocks** (i.e. cooperative thread arrays or CTAs), thread block clusters, and grids. Threads in the same CTA are co-scheduled on the same SM, and CTAs in the same cluster are co-scheduled on the same GPC (a higher level block). SMEM is directly accessible by all threads within a CTA, whereas each thread has at most 256 registers (RMEM) private to itself.

### Tensor cores and increased asynchrony

***Blackwell*** features fifth generation tensor cores, whose instructions processes $128 \times N$ size tiles (typically $N=128 \text{ or } 256$), compared to $64\times N$ on Hopper. Crucially, Blackwell MMAs write their output directly to TMEM asynchronously, whereas Hopper MMAs write to registers. Since the MMAs no longer block on register writeback, better overlap between computation and other operations is enabled.

### 2-CTA tensor core

***Blackwell*** supports a 2-CTA tensor core MMA mode in which a CTA pair **within the same thread block cluster** cooperatively executes a single MMA, allowing the operation to read and write tensor memory from both CTAs. With 2 CTAs we can process MMAs of bigger tiles (like $256\times N$) by halving the tiles and assigning computation to different CTA. Since these operations touch tensor memory across the CTA pair, kernel must launch CTAs in fixed pairs and use a consistent 2-CTA mode for tensor memory and tensor core operations throughout the kernel.

### Shifting bottlenecks

Tensor core throughput scales faster than other functional units. Some data below:

- **Tensor cores**: On ***Blackwell*** the BF16 MMA has a throughput of 8192 ops / clock / SM (o/c/S in short) and on Hopper it is 4096 o/c/S, a half. This can be derived from the theoretical maximum FLOPs.
- **Exponential units**: The multi-function unit on B200 and GB200 can perform 16 o/c/S, the same as Hopper. Though B300 and GB300 can reach 32 o/c/S, they are not widely available.
- **SMEM**: The read throughput is 128 bytes / clock / SM, the same as Hopper.

So we tell that only tensor cores have double performance compared to Hopper, this is where the asynchrony shows.

# Algorithm

## Attention Forward Pass

### Analysis

Though we can see what is going on in reality with tools like Nsight Systems but building a model and analyzing it first can save a lot of time and give you some intuition. Let the shape of the tile along the length dimension of the sequence of $\mathbf{Q}$ and $\mathbf{K}$ be $M\times N$, and let the head dimension be $d$.

#### MMA Compute

The forward pass performs two MMA computation per iteration: $\mathbf{QK}^{\top}$ and $\mathbf{PV}$. Each MMA requires $2MNd$ (3 nested loop and 1 addition 1 multiplication in each iteration) floating-point operations. With a tensor core of 8192 FLOPs per cycle, we have:

$$
	T_{\text{MMA}}= \frac{4MNd}{8192} \text{cycles}.
$$

#### Shared Memory Traffic

In $\mathbf{QK}^{\top}$, both operands are read from shared memory, while in $\mathbf{PV}$, $\mathbf{P}$ is read from tensor memory (intermediate result, also means no need to read it again) and $\mathbf{V}$ is read from shared memory. Since each MMA operates on tiles of size $128\times 128$ (the $N$ of tensor core tile size is 128 here, we've introduced this before), computing a $M\times N$ output requires $\left\lceil  \frac{M}{128}  \right\rceil \times \left\lceil  \frac{N}{128}  \right\rceil$ MMA instructions. When multiple MMA instructions are needed, the same shared memory operands is read multiple times, for example we have $\mathbf{Q}_{0},\mathbf{Q}_{1}$, and both of them do MMA with $\mathbf{K}_{0}$, which means $\mathbf{K}_{0}$ is read twice here. If we have super huge tensor core, we can read everything only once.

For $\mathbf{QK}^{\top}$, computing the $M\times N$ output requires $\left\lceil  \frac{M}{128}  \right\rceil \times \left\lceil  \frac{N}{128}  \right\rceil$ MMA instructions, each reading a $128\times d$ chunk in $\mathbf{Q}$ and a $d\times 128$ chunk in $\mathbf{K}^{\top}$ from shared memory. For $\mathbf{PV}$ the instructions count is the same, but only reading a $N\times 128$ chunk of $\mathbf{V}$ from shared memory each time. Suppose 2 bytes per element (bf16) and 128 bytes per cycle bandwidth, the shared memory read time is:

$$
	T_{\text{smem}}=2\left\lceil  \frac{M}{128}  \right\rceil \left\lceil  \frac{N}{128}  \right\rceil 256d + 2\left\lceil  \frac{M}{128}  \right\rceil \left\lceil  \frac{d}{128}  \right\rceil 128N= \frac{3MNd}{8192} \text{cycles}
$$

(assuming $M,N,d$ are multiples of 128).

#### Exponential Unit

The exponential unit computes elementwise operations required for the $\text{softmax}$ computation. The forward pass requires exponential operations on $M\times N$ values (corresponding to the attention score $\mathbf{S}$). With a throughput of 16 operations per cycle,

$$
	T_{\exp} =\frac{MN}{16}\text{cycles}.
$$

---

If we fix $d=128$ then $T_{\exp}$ equals $T_{\text{MMA}}$ and $T_{\text{smem}}$ is always lower than those two. This analysis motivates kernel design to:

1. Use larger tile sizes and maximize overlap between MMA operations and $\text{softmax}$ computations,
2. Increase the throughput of exponential by using other hardware units,
3. Reduce the time of unnecessary non-matmul operations.

### Pipeline

![[FA4_FWD_p3.png]]

We want to overlap $\text{softmax}$ and tensor core operations. A ping-pong schedule similar to FA-3 is followed, where **two tiles of the output are computed** per thread block, while one tile's tensor core operations are executed, the other tile computes $\text{softmax}$.

To elucidate the details of this part like how to assign warp groups, how to partition tensor memory, how to alleviate registers' pressure, we need to look at the code.

[Reference](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/cute/flash_fwd_sm100.py)

### Emulation of Exponential Function

On modern GPUs, the exponential function is computed by the multi-function unit (MUFU), which has significantly lower throughput than the tensor cores used for matrix multiplication, so we increase it with software emulation to solve this disparity.

The method is ***polynomial approximation***, which is done by floating-point FMA (fused multiply-add) units, parallel with MUFU. The key insight is to decompose the exponential computation into:

$$
	2^{x}=2^{\lfloor x \rfloor }2^{x-\lfloor x \rfloor }
$$

integer part and fractional part.

The integer part can be computed efficiently with bit manipulation, and for fractional part we approximate it using a polynomial, $x \in [0,1)$ here:

$$
	2^{x} \approx \sum_{i=0}^{n}p_{i}x^{i}
$$

with $p_{0} = 1.0$ and the remaining coefficients chosen to minimize the relative approximation error. Pseudo code implementation:

```python
# 1. clamp x to be at least -127 to avoid underflow
x = clamp(x, -127.0)

# 2. round with magic integer trick
bias = 2 ** 23 + 2 ** 22
x_int = round_down(x, bias)

# 3. extract frac
x_frac = x - x_int

# 4. approximate frac exponent
y_frac = poly_emu(x_frac)

# 5. final construct
y = bitcast_float(get_exp(x_int) | get_mantissa(y_frac))
```

To dig into the magic behind float check this: [[Floating Point Numbers]].

We only apply emulation to a ***subset*** of the entries in each $\text{softmax}$ row (10-25%), with the remaining entries computed via hardware `MUFU.EX2`. The ***exact fraction is tuned empirically*** based on the ratio of MMA and exponential throughput for a given tile configuration. Having emulation doesn't mean MUFU is dead, we still need to utilize them.

Finally, the **accuracy** is pretty good, about $8.8\times 10^{-5}$ with degree-3 polynomial. This also explains why different LLM engines can have different result under fixed seed and config. The implementation itself can have approximations and errors.

### Skipping Online Softmax Rescaling

Can check [[Online Softmax]].

FA computes attention $\text{softmax}(\mathbf{QK}^{\top})\mathbf{V}$ in blocks to minimize **memory traffic**. For numerical stability, the algorithm maintains running statistics as it processes blocks. When computing block $j$, let $\mathbf{S}_{j}=\mathbf{QK}_{j}^{\top}$ be the attention scores for that block. It tracks:

$$
	\begin{align}
	m_{j} & =\max(m_{j-1},\text{rowmax}(\mathbf{S}_{j})) \\
	l_{j} & =e^{m_{j-1}-m_{j}}l_{j-1}+\text{rowsum}(e^{\mathbf{S}_{j}-m_{j}})
	\end{align}
$$

the running max and the running sum of exponential (to normalize). The intermediate result $\mathbf{O}_{j}$ is updated as: $\mathbf{O}_{j}=e^{m_{j-1}-m_{j}}\mathbf{O}_{j-1}+e^{\mathbf{S}_{j}-m_{j}}\mathbf{V}_{j}$. The rescaling here has the same goal as in score, ensuring numerical stability.

The rescaling of output requires one vector multiplication, we have two observations:

1. Rescaling is only necessary when $m_{j}>m_{j-1}$, when larger values are found.
2. Since rescaling's goal is to ensure numerical stability, then we can only rescale when $m_{j}-m_{j-1}>\tau$, where $\tau$ is a threshold (typically set to $\log_{2}(256)=8.0$, corresponding to a rescaling factor of 256.0), we can still get true denominator at the end to get correct output while numerically stable.

The ***conditional rescaling*** in FA-4 is:

$$
	\mathbf{O}_{j}=
	\begin{cases}
	e^{m_{j-1}-m_{j}}\mathbf{O}_{j-1}+e^{\mathbf{S}_{j}-m_{j}}\mathbf{V}_{j}  & \text{if }m_{j}-m_{j-1}>\tau \\
	\mathbf{O}_{j-1}+e^{\mathbf{S}_{j}-m_{j-1}}\mathbf{V}_{j} & \text{otherwise}
	\end{cases}
$$

For $m$ and $l$ we also apply such mechanism, $m_{j}=m_{j-1}$ and $l_{j}=l_{j-1}+\text{rowsum}(e^{\mathbf{S}_{j}-m_{j-1}})$ if no rescale, and final output is still $\frac{\mathbf{O}_{\text{final}}}{l_{\text{final}}}$. The key point to implement this correctly is that we only want to find a big enough reference value to subtract, and that reference should be applied **universally** for that row.

## Attention Backward Pass

### Analyze

![[fa_bwd_p8.png]]

The figure is FA-4 backward computation graph with 5 MMA operations and 2 element-wise operations (at bottom).

Still having tile shape $M\times N$ along the sequence length dimension of $\mathbf{Q}$ and $\mathbf{K}$, and head dimension be $d$. To simplify the formulas, we make an assumption that $M=N=d=128$.

For **MMA compute**, the backward performs 5 MMA operations per iteration. Each MMA involves an $M\times N$ matrix, an $M\times d$ matrix and an $d\times N$ matrix, requiring $2MNd$ floating-point operations. So the total compute time is:

$$
	T_{\text{MMA}}= \frac{10MNd}{8192} \text{cycles}.
$$

**Shared memory traffic.** Of the five MMAs, $\mathbf{S}^{\top}=\mathbf{KQ}^{\top},\mathbf{dP}^{\top}=\mathbf{VdO}^{\top},\mathbf{dQ}=\mathbf{dSK}^{\top}$ have 2 shared memory access, while $\mathbf{dV}=\mathbf{P}^{\top}\mathbf{dO},\mathbf{dK}=\mathbf{dS}^{\top}\mathbf{Q}$ has their left operand in tensor memory since we compute $\mathbf{P}^{\top}$ with element-wise operations on tensor memory, we just use it and $\mathbf{dS}^{\top}$ was the same. So this is also why for $\mathbf{dQ}$ we need to read the store $\mathbf{dS}$ (this one is not transposed). Check the computation graph above to convince yourself. In total we need to read $2Md+3Nd+MN+2Md$ elements from shared memory. At a shared memory bandwidth of 128 bytes per cycle and with each element being 2 bytes, this contributes:

$$
T_{\text{smem}} = \frac{4Md+3Nd+MN}{64} \text{cycles}.
$$

But remember, we have write operations to shared memory when writing back the gradient $\mathbf{dS}$ with size $M\times N$ in bfloat16, which $\frac{MN}{64}$ cycles. Also gradient $\mathbf{dQ}$ of size $M\times d$ in float32 is written to shared memory and then read back via TMA for the **reduction**, totaling $8Md$ bytes which is $\frac{Md}{16}$ cycles. The reduction here means that for each block of $\mathbf{dQ}$, $\mathbf{dQ}_{i}=\sum_{j=0}\mathbf{dS}_{i}\mathbf{K}_{j}$ since we are actually traversing $\mathbf{K}$ in blocks but the computation graph uses the whole $\mathbf{K}$ for representation. This part lacks a bit specification in original paper.

Therefore total time is:

$$
T_{\text{smem}} = \frac{4Md+3Nd+MN}{64}+ \frac{MN}{64}+ \frac{Md}{16} \text{cycles}.
$$

**Exponential units** computes element-wise operations required for the $\text{softmax}$ $\mathbf{P}^{\top}$. The backward pass has exponential operations on the $M\times N$ values (shape of $\mathbf{S}$). With throughput of 16 operations per cycle, the time is:

$$
	T_{\exp}= \frac{MN}{16}\text{cycles}.
$$

The conclusion is shared memory bandwidth becomes the primary bottleneck (in both 1-CTA and 2-CTA case, we will elucidate the later later). Which motivates kernel design to overlap MMA operations and other operations to hide shared memory latency.

### Pipeline

At most, four tiles of 128 by 128 elements can fits, since TMEM has 256 KB capacity, and such tile of float32 data takes 64 KB each.

The computation graph shows the pipeline. For $\mathbf{dV}$ and $\mathbf{dK}$, they need accumulation, so they posses two tiles of tensor memory. Then they let $\mathbf{S}$ and $\mathbf{P}$ share one tile (at offset 0) and $\mathbf{dP},\mathbf{dS},\mathbf{dQ}$ share the other one.

### 2-CTA Backward

![[2cta_figure.png]]

In previous analysis, we set $M=N=d=128$ and it shows shared memory traffic incurs about 30% more cycles than the tensor core compute. To further mitigate the problem, we utilize the 2-CTA mode which enables tile shape of $M=256,N=d=128$, the 2 CTAs act as a single larger tile: each CTA loads and stages half of operand B and keeps its own accumulator slice.

Now we use MMA tile shape of $M=256,N=d=128$, there are some other **modifications** need to do. We take $\mathbf{dQ}=\mathbf{dSK}$ as an example. Originally, we iterate over the $M$ axis, and parallel the $N$ axis, so that with a reduction we can get the correct $\mathbf{dQ}_{i}$ result in each iteration. And now, we have a bigger $M$, and every CTA only process half of $M$ rows (which half depending on its position in its pair), so it only needs to hold half of $\mathbf{Q}_{i}$. Then what about the other half? In next iteration we won't see it, somebody else should handle it, in this case, we let its brother do this by exchanging the rest half with each other (with distributed shared memory), so now ***every CTA holds half the row but double the column***. Corresponding changes should also be applied to the $\mathbf{K}$ and $\mathbf{V}$ each CTA holds.

So this tells us, 2-CTA mode is not some direct boosting method like appending another parallel axis (we only have that much amount of CTAs!). It is **a transformation of CTA arrangement**. From the figure you can see, 2-CTA mode turned our square like CTA responsible area into a thinner, longer rectangle.

A direct **benefit** of this transformation in $\mathbf{dQ}$ computation is that it reduces atomic add operation counts in reduction operation, which needs shared memory access (reduced to a half due to doubled length in $N$ axis).

### Deterministic

Backward kernel introduces non-determinism for the gradient computation due to inter-CTA reductions in global memory. The traditional lock method introduces stalls, so they do CTA swizzling in the head and batch dimensions to reduce it. For causal masking, suppose the mask is on top right, then do top left bottom right diagonal scan schedule, which ensures that no CTA is stalled on its first $\mathbf{dQ}$ write.

## Scheduling

In many situations, such as causal masking or variable sequence length (varlen), the attention kernel is naturally load-imbalanced. FA-4 uses **Longest Processing Time First (LPT)** scheduling: prioritize tiles with longer execution time so that the overall execution finishes more evenly across SMs.

**LPT for causal masking.** The standard attention grid is given by (blocks, heads, batches) and is computed in increasing order left to right. But scores are masked out above diagonal, so for fixed head and batch, SM end up inefficiently processing tiles from shortest to longest. So what we are going to reverse the traversing order of blocks, and add one more loop dimension of ***head sections*** so that in each section only limited amount of heads are being processed in order to ***not overflow L2 cache capacity***. 

**LPT for variable sequence length.** We need to contend with load imbalance due to variation among batches, like different batches may attend to *different amounts of context* and in mixed or continuous batching different batches can be prefill or decode. The list of query, key and value sequence lengths per batch is typically store as attention metadata on device, so we can enforce a LPT order by launching a preprocessing kernel to sort batches according to their maximum per-tile execution time, as well as writing the additional mapping metadata.

# Conclusion

FA-4 addresses asymmetric hardware scaling, designs new pipeline to overlap MMA and softmax. Introducing conditional re-scaling and emulated exponential to reduce non-matmul operations. Leveraging 2-CTA mode and tensor memory to reduce shared memory traffic.