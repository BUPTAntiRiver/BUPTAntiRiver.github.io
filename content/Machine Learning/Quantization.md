# Introduction

Performance and cost are the most important things about a model. Quantization is about **reducing the cost**, both memory and computation cost.

To achieve that, an instinct is to make the model **smaller**, so that it requires less memory and power, also with same amount of power it can run faster, but **at the cost of losing some performance**. While quantization does this by ***reducing the bit-width*** of parameters, activations, and gradients in the model (there are other methods like pruning and compression do it in different ways).

You may read [[Floating Point Numbers]] and [[Transformers and LLM]] first.

# Basics

## Why Quantization Works?

In a matrix-vector multiplication and accumulation, which is the building block of neural networks, we have $\mathbf{y}=\mathbf{W}\mathbf{x}+\mathbf{b}$. Suppose $\mathbf{W}\in \mathbb{R}^{M\times N},\mathbf{x}\in \mathbb{R}^{N},\mathbf{b}\in \mathbb{R}^{M},\mathbf{y}\in \mathbb{R}^{M}$, then we need $MN$ multiplications and $M(N-1)$ additions for the matrix multiplication and $M$ additions for the bias addition. Which is $MN$ **Multiply-Accumulate** (MAC) in total. Commonly, models are trained using `FP32` weights and activations, so we need to perform MAC on and transfer data in `FP32`.

In order to reduce the space and energy consumption here, quantization tries to use a ***lower bit*** or ***quantized*** representation for these quantities. Such as `FP8`, `INT8` and even `INT4`. This reduces the amount of data to transfer, also saves computation time, since the cost of digital arithmetic typically scales linearly to quadratically with the number of bits used.

## How to Do the Transformation?

Using fixed point quantization as example, a floating point vector $\mathbf{x}$ can be expressed approximately as a scalar multiplied by a vector of integer values:

$$
	\hat{\mathbf{x}}=s_{\mathbf{x}}\cdot \mathbf{x}^{\text{INT8}}\approx \mathbf{x}
$$

where $s_{\mathbf{x}}$ is a floating point *scale factor* and $\mathbf{x}^{\text{INT8}}$ is an integer vector, we denote the *quantized* version of the vector as $\hat{\mathbf{x}}$. By quantizing the weights and activations, we can rewrite the matrix-vector multiplication and accumulation:

$$
\begin{align}
	\hat{\mathbf{y}}_{n} & = \hat{\mathbf{b}}_{n} +\sum_{m}\hat{\mathbf{W}}_{n,m} \hat{\mathbf{x}}_{m} \\
	 & =\hat{\mathbf{b}}_{n}+\sum_{m}\left(s_{\mathbf{W}}\mathbf{W}^{\text{INT8}}_{n,m}\right)\left(s_{\mathbf{x}}\mathbf{x}^{\text{INT8}}_{m}\right) \\
	 & = \hat{\mathbf{b}}_{n} +s_{\mathbf{W}}s_{\mathbf{x}} \sum_{m}\mathbf{W}^{\text{INT8}}_{n,m}\mathbf{x}^{\text{INT8}}_{m}
\end{align}
$$

note that we use a **different** *scale factor* for weights, $s_{\mathbf{W}}$ and activations, $s_{\mathbf{x}}$. This provides **flexibility** and **reduces quantization error**, we will talk more about this in *quantization granularity* later.

How to find the *scale factor* $s_{\mathbf{x}}$ and the low-bit vector $\mathbf{x}^{\text{INT8}}$? In other words, what is the ***quantization scheme***?

# Post Training Quantization

You are given a pre-trained model, and performing quantization on it.

## Uniform Affine Quantization

![[SimulatedQuant.pdf]]

Defined by three parameters: the *scale factor* $s$, the *zero point* $z$ and the *bit width* $b$. Stilling using the `INT8` case as example here. The scale factor and the zero point are used to map a floating point to the integer grid, whose size depends on the bit width. The scale factor is commonly represented as a floating point number and specifies the *step-size* of the quantizer. The zero point is an integer ensures that real zero is quantized without error.

Once the three quantization parameters are settled, we can proceed with the quantization operation:

$$
	\mathbf{x}^{\text{INT8}}=\text{clamp}\left(\left\lfloor \frac{\mathbf{x}}{s} \right\rceil +z;0,2^{b}-1  \right)
$$

With zero point, the dequantization becomes:

$$
	\mathbf{x}\approx \hat{\mathbf{x}}=s(\mathbf{x}^{\text{INT8}}-z)
$$

Zero point provides more flexibility but also at some cost. When applied in matrix vector multiplication and accumulation, it becomes

$$
\begin{align}
	\hat{\mathbf{W}}\hat{\mathbf{x}} & =s_{\mathbf{W}}(\mathbf{W}^{\text{INT8}}-z_{\mathbf{W}})s_{\mathbf{x}}(\mathbf{x}^{\text{INT8}}-z_{\mathbf{x}}) \\
 & =s_{\mathbf{W}}s_{\mathbf{x}}\left( \mathbf{W}^{\text{INT8}}\mathbf{x}^{\text{INT8}} - \mathbf{W}^{\text{INT8}}z_{\mathbf{x}} - z_{\mathbf{W}}\mathbf{x}^{\text{INT8}} + z_{\mathbf{W}}z_{\mathbf{x}}\right)	
\end{align}
$$

The first term in parentheses is a must no matter we have zero point or not and the second and forth term can **be fused into bias** since they are all settled after quantization, while the **third** term depends on the input $\mathbf{x}^{\text{INT8}}$ just like the first one, which requires additional computation and brings cost. In this case, we can set $z_{\mathbf{W}}$ to **zero** to avoid that cost. In order to enable **negative value** to be quantized correctly, we can use **signed** `INT8` rather than **unsigned** `INT8`.

## Quantization Range

Now final question, how to decide $s$ and $z$? $z$ decides the centroid, it would be easy to get. While for $s$, a bigger one can have wider range, which means less outliers and clipping error but more rounding error, a smaller one goes to the opposite. Suppose the quantization integer grid range is $(q_{\min},q_{\max})$, and real value range is $(r_{\min},r_{\max})$ then

$$
	s=\frac{r_{\max}-r_{\min}}{q_{\max}-q_{\min}},\quad z=q_{\min}-\frac{r_{\min}}{s}
$$

since $q_{\min}=\frac{r_{\min}}{s}+z$ logically, after that $z$ is also clipped by $(q_{\min},q_{\max})$ to make it valid and rounded to integer.

We are discussing ***post training quantization*** (PTQ) here, ***quantization aware training*** (QAT) will be talked about later, so weights can be quantized without any need of calibration data since they are fixed. However determining parameters for activation quantization often requires a few batches of calibration data.

Introducing several examples here:

1. **Min-Max** simply covers the whole dynamic range of the tensor.
2. **Mean Square Error** chooses the range setting with lowest MSE between original and quantized tensor.
3. **Cross Entropy** focuses on the last layer's output, maintaining the order of largest value after quantization is important, not all values are of the same importance, while MSE treats them equally, so cross entropy is more suitable in this case.
4. **Batch Normaling Based Setting** gives $q_{\max}$ and $q_{\min}$ according to the per-channel mean and variance.

## Quantization Granularity

This term refers to the different weight/activation partitions corresponding to each scale factor and zero point. It determines how finely the scale recovers and the zero point shifts.

**Tensor-wise** is the case discussed so far, and it is the **simplest and coarsest** granularity, which takes a single scale factor and zero point to the entire tensor. It can be the fastest but is incapable of handling the values with a wide variation. Therefore, it is unsuitable for scenarios where accuracy is very important.

**Token-wise** is used in LLM only, which means that each *token* has a scale factor, you may imagine a embedded sequence $\mathbf{x}$ with shape $(B,L,H,D)$ then we have scale factor of shape $(B,L,1,1)$. Usually dynamic token-wise quantization is applied to activations to reduce the quantization error in generative models.

**Channel-wise** means each channel in weight within a tensor uses one scale factor, you can consider channel as column in 2D matrix scenario, since each column represents a hidden feature. However, previous example uses left multiplications, so channel should be row in that case, **understanding the meaning** of notations is the key. Or you can infer it from calculation, channel-wise and token-wise quantization scale factors can **be factored out** during matrix computation.

**Group-wise** balanced computational complexity and the quantization error by grouping tokens or channels with same scale factor.

**Element-wise** is only applied while training the weight, which is always used together with another quantization granularity. **Before inference**, the element-wise scale factors are **fused into the quantized weight**, therefore, only the another chosen quantization granularity needs to be computed in **inference**. This is why we don't use element-wise granularity on activations, we cannot perform the fusion thus requires more budget.

## Dynamic and Static Quantization

These two are both strategies in PTQ, **dynamic** means we quantize the input activations during inference, suitable for scenarios that **require rapid deployment** because it doesn't require calibration data, while **static** means we get the quantization parameters of activations ahead of time through some calibration data like we have mentioned in previous contents.

## Example

Let's make a toy on MNIST. First we need to train the model, my setting is the classic three *fully connected linear layer* with *ReLU* as activation.

```python
class MnistMLP(nn.Module):
    """784 -> 128 -> 64 -> 10 fully connected classifier with ReLU activations."""

    def __init__(self, hidden_1: int = 128, hidden_2: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden_1)
        self.fc2 = nn.Linear(hidden_1, hidden_2)
        self.fc3 = nn.Linear(hidden_2, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)
```

For quantization setting, we use the simplest **tensor-wise** quantization granularity, **Min-Max** quantization range setting, and **static** quantization.

```python
def calculate_qparams(min_value, max_value, qmin=-128, qmax=127):
    # Affine quantization must represent zero exactly.
	# we want range to include 0.0
    rmin = min(min_value, 0.0)
    rmax = max(max_value, 0.0)

    scale = (rmax - rmin) / (qmax - qmin)
    zero_point = round(qmin - rmin / scale)
    zero_point = max(qmin, min(qmax, zero_point))

    return scale, zero_point


def quantize(x, scale, zero_point):
    q = torch.round(x / scale) + zero_point
    return q.clamp(-128, 127).to(torch.int8)


def dequantize(q, scale, zero_point):
    return (q.float() - zero_point) * scale
```

For activations, we need some calibration data to adjust the range:

```python
ranges = {
    "input": [float("inf"), float("-inf")],
    "relu1": [float("inf"), float("-inf")],
    "relu2": [float("inf"), float("-inf")],
}

for images, _ in calibration_batches:
    x = images.flatten(1)

    h1 = torch.relu(model.fc1(x))
    h2 = torch.relu(model.fc2(h1))

    update_range(ranges["input"], x)
    update_range(ranges["relu1"], h1)
    update_range(ranges["relu2"], h2)

activation_qparams = {
    name: calculate_qparams(*bounds)
    for name, bounds in ranges.items()
}

weight_qparams = {
    "fc1": calculate_qparams_from_tensor(model.fc1.weight),
    "fc2": calculate_qparams_from_tensor(model.fc2.weight),
    "fc3": calculate_qparams_from_tensor(model.fc3.weight),
}
```

In `torch`, you can use its native `INT8` backend configuration, we use unsigned for activations because we are using ReLU:

```python
qconfig = torch.ao.quantization.QConfig(
    activation=torch.ao.quantization.MinMaxObserver.with_args(
        dtype=torch.quint8,
        qscheme=torch.per_tensor_affine,
        reduce_range=False,
    ),
    weight=torch.ao.quantization.MinMaxObserver.with_args(
        dtype=torch.qint8,
        qscheme=torch.per_tensor_affine,
        reduce_range=False,
    ),
)
```

Fusing operators is a key to improve performance, we can fuse linear layer and ReLU since the previous one produces activations and the later one works on the same data right after it, if we read it from memory again would waste a lot of time. Also this makes sure that we **only observe the positive activations** after ReLU, so we can have **better activation range setting**. `torch` has its fusion configuration like this:

```python
torch.ao.quantization.fuse_modules(
    model,
    [["fc1", "relu1"], ["fc2", "relu2"]],
    inplace=True,
)
```

Finally we do the benchmark.

| Metric     | Float 32        | Static Int 8    |
|------------|-----------------|-----------------|
| Accuracy   | 97.58%          | 97.53%          |
| Latency    | 0.504 ms        | 0.231 ms        |
| Throughput | 1.98M samples/s | 4.33M samples/s |
| Storage    | 437,544 bytes   | 109,992 bytes   |

If we try bigger model size, we can see the benefits of quantization more obviously:

| Hidden sizes | Throughput speedup |
|--------------|--------------------|
| 128, 64      | 2.30×              |
| 256, 128     | 2.74×              |
| 512, 256     | 3.44×              |
| 1,024, 512   | 4.18×              |
| 2,048, 1,024 | 3.88×              |

## Summary

The key components of PTQ pipeline is pretty simple, only need to define the range and granularity, but implementation is more subtle, you may need to incorporate quantization with many other methods at the same time. There are many other methods in practice to improve quantization performance or reduce difficulty of quantization, like: *cross-layer equalization* (which makes model more quantization friendly), better rounding strategies, bias correction, etc.

# Quantization Aware Training

In previous section, we only discussed how to quantize a pre-trained model while minimizing the performance loss. However, a key limitation of PTQ is that it inevitably loses information from the original model. What if we train the model directly at low bit width, so that it learns solely from training data? Let's see how far can we push the limit.

## Quantization for Backward Path

In forward path we have the *round-to-nearest* operation, whose gradient is either zero (when clipped) or undefined (when rounded) everywhere, which makes gradient based training impossible. A solution would be to approximate the gradient with the *straight-through estimator*, which approximates the gradient of rounding operator as 1:

$$
	\frac{\partial\lfloor y \rceil}{\partial y}=1
$$

So now the gradient w.r.t. scale factor and zero point can be calculated:

$$
\begin{align}
\frac{\partial \hat{\mathbf{x}}_{i}}{\partial \mathbf{x}_{i}} & =
\begin{cases}
1 & \text{if } r_{\min}\leq \mathbf{x}_{i}\leq r_{\max}, \\
0 & \text{otherwise}.
\end{cases} \\

\frac{\partial \hat{\mathbf{x}}_{i}}{\partial s} & =
\begin{cases}
	-\mathbf{x}_{i} / s + \left\lfloor \mathbf{x}_{i} / s \right\rceil  & \text{if } r_{\min}\leq \mathbf{x}_{i}\leq r_{\max}, \\
	r_{\min} & \text{if } \mathbf{x}_{i} < r_{\min}, \\
	r_{\max} & \text{if } \mathbf{x}_{i} > r_{\max}.
\end{cases} \\
\frac{\partial \hat{\mathbf{x}}_{i}}{\partial z} & =
\begin{cases}
	0 & \text{if } r_{\min}\leq \mathbf{x}_{i} \leq r_{\max}, \\
	-s & \text{otherwise}.
\end{cases}
\end{align}
$$

Using this gradient definition we can now back-propagate through the quantization blocks.

![[QauntSimBackwards.pdf]]

## Initialization

Unlike PTQ, we don't have convincing weights or activations on calibration data, so how to initialize our quantization parameters? Well, we can run a few `FP32` training steps first, so that we can start from it.

The techniques in PTQ still work here, like cross layer equalization, etc.

## Summary

QAT works much better in extremely low bit scenarios, but with higher training and design complexity.

# Readings

- [A White Paper on Neural Network Quantization](http://arxiv.org/abs/2106.08295)
- [A Survey of Low-bit Large Language Models: Basics, Systems, and Algorithms](http://arxiv.org/abs/2409.16694)