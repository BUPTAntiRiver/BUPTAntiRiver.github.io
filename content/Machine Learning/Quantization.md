# Introduction

Performance and cost are the most important things about a model. Quantization is about **reducing the cost**, both memory and computation cost.

To achieve that, an instinct is to make the model **smaller**, so that it requires less memory and power, also with same amount of power it can run faster, but **at the cost of losing some performance**. While quantization does this by reducing the bit-width of parameters, activations, and gradients in the model (there are other methods like pruning and compression do it in different ways).

# Basics

You may read [[Floating Point Numbers]] and [[Transformers and LLM]] first.

# Further Reading

#TODO add links to other quantization work