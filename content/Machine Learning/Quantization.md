# Introduction

Performance and cost are the most important things about a model. Quantization is about **reducing the cost**, both memory and computation cost.

To achieve that, an instinct is to make the model **smaller**, so that it requires less memory and power, also with same amount of power it can run faster, but **at the cost of losing some performance**. While quantization does this by ***reducing the bit-width*** of parameters, activations, and gradients in the model (there are other methods like pruning and compression do it in different ways).

You may read [[Floating Point Numbers]] and [[Transformers and LLM]] first.

# Basics

## Why Quantization Works?

In a matrix-vector multiplication and accumulation, which is the building block of neural networks, we have $\mathbf{y}=\mathbf{W}\mathbf{x}+\mathbf{b}$. Suppose $\mathbf{W}\in \mathbb{R}^{M\times N},\mathbf{x}\in \mathbb{R}^{N},\mathbf{b}\in \mathbb{R}^{M},\mathbf{y}\in \mathbb{R}^{M}$, then we need $MN$ multiplications and $M(N-1)$ additions for the matrix multiplication and $M$ additions for the bias addition. Which is $MN$ **Multiply-Accumulate** (MAC) in total. Commonly, models are trained using `FP32` weights and activations, so we need to perform MAC on and transfer data in `FP32`.

In order to reduce the space and energy consumption here, quantization tries to use a ***lower bit*** or ***quantized*** representation for these quantities. Such as `FP8`, `INT8` and even `INT4`. This reduces the amount of data to transfer, also saves computation time, since the cost of digital arithmetic typically scales linearly to quadratically with the number of bits used.

## How to Do the Transformation?

Using fixed-point quantization as example, a floating point vector $\mathbf{x}$ can be expressed approximately as a scalar multiplied by a vector of integer values:

$$
	\hat{\mathbf{x}}=s_{\mathbf{x}}\cdot \mathbf{x}_{\text{int}}\approx \mathbf{x}
$$