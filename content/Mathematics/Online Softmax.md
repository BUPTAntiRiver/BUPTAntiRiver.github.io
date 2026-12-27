Given a tensor of logits $\mathbf{x}$, softmax is a normalization method. Usually $\mathbf{x}$ has a batch dimension for parallel process. It works like this:

$$
	\text{Softmax}(\mathbf{x}) = \frac{\exp(\mathbf{x})}{\sum \exp(\mathbf{x})}
$$

The $\exp$ in denominator and the div is element-wise operation.

Since $\exp$ grows exponentially, for numerical stability we subtract $\max(\mathbf{x})$ for each element, which does not affect final result. So it becomes:

$$
	\text{Softmax}(\mathbf{x}) = \frac{\exp(\mathbf{x}-\max(\mathbf{x}))}{\sum \exp(\mathbf{x}-\max(\mathbf{x}))}
$$

Now there is another problem, memory space limit. For huge tensor with shape `(B, L)`, the processor need to handle `(batch_size, L)` to do softmax operation since it requires a global max and sum. And in modern long context scenario, `L` will be a large number which may lead to insufficient processor memory space.

To solve this problem, we need to divide `L` dimension into pieces too. So maintaining a running max and sum will be the key point.

The following pseudocode computes softmax one tile at a time. It makes two
passes over each tile of the sequence dimension and does not materialize the
full `(B, L)` exponential matrix.

```python
# input and output have shape (B, L); softmax is over the L dimension.
# B_TILE and L_TILE are chosen to fit in on-chip memory.

for b0 in range(0, B, B_TILE):
    b1 = min(b0 + B_TILE, B)
    block_rows = b1 - b0

    # State for each row, with shape (block_rows, 1).
    running_max = fill(block_rows, 1, -inf)
    running_sum = zeros(block_rows, 1)

    # First pass: find the maximum and the rescaled exponential sum.
    for l0 in range(0, L, L_TILE):
        l1 = min(l0 + L_TILE, L)
        x = input[b0:b1, l0:l1]             # shape: (block_rows, l1 - l0)

        block_max = row_max(x)              # keep dimensions: (block_rows, 1)
        new_max = elementwise_max(running_max, block_max)

        # rescale the old sum to the new maximum, then add this tile
        old_weight = exp(running_max - new_max)
        new_weight = exp(x - new_max)       # broadcasts new_max across columns
        running_sum = running_sum * old_weight + row_sum(new_weight)
        running_max = new_max

    # running_max and running_sum now describe the whole L dimension.

    # Second pass: recompute each tile with the final values and normalize.
    for l0 in range(0, L, L_TILE):
        l1 = min(l0 + L_TILE, L)
        x = input[b0:b1, l0:l1]
        unnormalized = exp(x - running_max)
        output[b0:b1, l0:l1] = unnormalized / running_sum
```

After any first-pass iteration, `running_max` is the largest value seen in each
row so far, and `running_sum` is
$\sum \exp(x_j - \text{running\_max})$ over that prefix. When a new tile raises
the maximum, multiplying the previous sum by
$\exp(\text{old\_max}-\text{new\_max})$ changes its normalization from the old
maximum to the new one. Since the maximum never decreases, this factor is at
most one. The second pass uses the final maximum and sum to normalize every
tile without storing the intermediate exponentials.

The pseudocode omits masks, specialized handling of all-$-\infty$ rows, and
low-level details such as vectorization. It requires two reads of `input` and
one write of `output`, with working memory proportional to the tile size
rather than to `L`.

Such technique is also applied in [[FlashAttention]]. While in FA the correction is done to final output but not the intermediate score.
