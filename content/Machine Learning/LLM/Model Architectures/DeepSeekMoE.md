[Paper](http://arxiv.org/abs/2401.06066)

Conventional MoE architectures, such as GShard, activate the top-$K$ out of $N$ experts but struggle to ensure expert specialization, where each expert acquires non-overlapping and focused knowledge. DeepSeekMoE addresses this by finely segmenting experts and isolating $K_s$ shared experts that capture common knowledge and reduce redundancy among the routed experts.

# Introduction

Recent research and practice show that, given sufficient training data, **scaling** language models by increasing parameters and computation budgets can yield substantially stronger models. MoE enables parameter scaling while keeping computation cost modest.

A conventional MoE architecture replaces the FFNs in a Transformer with MoE layers at specified intervals. Each MoE layer contains multiple experts that are structurally identical to the standard FFN, and a gate assigns each token to one or two experts. This design has two potential issues:

1. **Knowledge Hybridization:** With a limited number of experts, a given expert receives tokens covering diverse knowledge rather than one focused area.
2. **Knowledge Redundancy:** Tokens assigned to different experts may still require the same common knowledge.

To address these issues, DeepSeekMoE relies on two core strategies:

1. **Fine-Grained Expert Segmentation:** Keeping the number of parameters constant, each expert FFN is split into finer-grained experts by dividing its intermediate hidden dimension. This allows diverse knowledge to be decomposed more finely and learned more precisely by different experts, while increasing the flexibility of combining knowledge across experts.
2. **Shared Expert Isolation:** Certain experts are isolated as shared experts that are always activated, capturing common knowledge across varying contexts.

The architecture is first tested on a 2B model, which performs competitively with a 2.9B model, and then scaled to larger models. The paper's main contributions are architectural innovation, empirical validation, scalability, alignment for MoE, and public release.

# Preliminaries: Mixture-of-Experts on Transformers

A standard Transformer block can be written as:

$$
\begin{align*}
\mathbf{u}^{l}_{1:T} &= \text{Self-Att}(\mathbf{h}^{l-1}_{1:T}) + \mathbf{h}^{l-1}_{1:T}, \\
\mathbf{h}^{l}_{t} &= \text{FFN}(\mathbf{u}^{l}_{t}) + \mathbf{u}^{l}_{t},
\end{align*}
$$

Layer normalization is omitted here.

A typical practice when constructing an MoE language model is to substitute FFNs in a Transformer with MoE layers at specified intervals. If the $l$-th FFN is replaced with an MoE layer, its output hidden state $\mathbf{h}^{l}_{t}$ is computed as:

$$
\begin{align}
\mathbf{h}^{l}_{t} &= \sum_{i=1}^{N} g_{i,t} \text{FFN}_i(\mathbf{u}^{l}_{t}) + \mathbf{u}^{l}_{t}, \\
g_{i,t} &=
\begin{cases}
s_{i,t}, & s_{i,t} \in \operatorname{Topk}(\{s_{j,t} \mid 1 \leq j \leq N\}, K), \\
0, & \text{otherwise},
\end{cases} \\
s_{i,t} &= \operatorname{Softmax}_i\left({\mathbf{u}^{l}_{t}}^{T}\mathbf{e}^{l}_{i}\right),
\end{align}
$$

Here, $g_{i,t}$ denotes the gate value for the $i$-th expert, $s_{i,t}$ denotes the token-to-expert affinity, and $\mathbf{e}^{l}_{i}$ is the centroid of the $i$-th expert in the $l$-th layer. Note that $g_{i,t}$ is sparse; this sparsity ensures computational efficiency within an MoE layer.

# DeepSeekMoE Architecture

DeepSeekMoE combines two strategies: **fine-grained expert segmentation** and **shared expert isolation**.

## Fine-Grained Expert Segmentation

DeepSeekMoE routes each token to more experts, giving diverse knowledge more opportunities to be decomposed and learned by different experts. It segments each expert FFN into $m$ smaller experts by reducing the FFN intermediate hidden dimension to $\frac{1}{m}$ of its original size. Because each expert is smaller, the number of activated experts is increased by a factor of $m$ to keep the computation cost unchanged. The total number of parameters remains the same as in standard MoE, while the number of possible expert combinations increases substantially.

## Shared Expert Isolation

Under conventional routing, tokens assigned to different experts may require the same common knowledge, leading to redundant copies of common sense across multiple experts. DeepSeekMoE therefore isolates $K_s$ shared experts to capture and consolidate common knowledge across varying contexts. The total number of routed experts is reduced to $mN - K_s$ to keep the computation cost constant.

## Load Balance Considerations

Load imbalance has two notable drawbacks:

1. **Routing collapse:** Only a few experts are always selected, leaving the other experts insufficiently trained.
2. **Computation bottlenecks:** When experts are distributed across multiple devices, load imbalance can exacerbate computation bottlenecks.

### Expert-Level Balance Loss

$$
\begin{align}
\mathcal{L}_{\text{ExpBal}} &= \alpha_1 \sum_{i=1}^{N'} f_i P_i, \\
f_i &= \frac{N'}{K'T} \sum_{t=1}^{T} \mathbb{1}(\text{Token } t \text{ selects Expert } i), \\
P_i &= \frac{1}{T} \sum_{t=1}^{T} s_{i,t},
\end{align}
$$

where $N' = mN - K_s$ and $K' = mK - K_s$.

### Device-Level Balance Loss

If all experts are partitioned into $D$ groups $\{\mathcal{E}_1, \mathcal{E}_2, \ldots, \mathcal{E}_D\}$, with each group on one device, the loss is computed as follows:

$$
\begin{align*}
\mathcal{L}_{\text{DevBal}} &= \alpha_2 \sum_{i=1}^{D} f'_i P'_i, \\
f'_i &= \frac{1}{|\mathcal{E}_i|} \sum_{j \in \mathcal{E}_i} f_j, \\
P'_i &= \sum_{j \in \mathcal{E}_i} P_j.
\end{align*}
$$

where $\alpha_1$ and $\alpha_2$ are hyperparameters. In practice, a _small_ expert-level balance factor is used to mitigate the risk of routing collapse, while a _larger_ device-level balance factor promotes balanced computation across devices. When the goal is to alleviate computation bottlenecks, strict expert-level balance constraints become _unnecessary_, because excessive load-balancing constraints can compromise model performance.
