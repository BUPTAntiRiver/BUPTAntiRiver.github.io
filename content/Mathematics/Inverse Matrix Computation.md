# Theorem

By definition, the inverse $A^{-1}$ of an $n\times n$ matrix $A$ satisfies:

$$
	A\cdot A^{-1}=I
$$

Every row operations you perform on a matrix corresponds to left multiplying that matrix by an **elementary matrix** $E$:

- **Row Swap**: Multiplying by a permutation matrix $P$ (swapped identity matrix).
- **Row Scaling**: Multiplying by a diagonal matrix with $c$ in the $(i, j)$ position.
- **Row Replacement** ($R_{i}\leftarrow R_{i}-kR_{j}$): Multiplying by an identity matrix with $-k$ in the $(i, j)$ position.

If a sequence of row operations transforms $A$ into the identity matrix, then the product of corresponding elementary matrices equals $A^{-1}$.

# Implementation

We deal with the augmented matrix $(A\mid I)$ so that the operations happens on $A$ and $I$ at the same time, right side of augmented matrix becomes inverted matrix directly.

```python
def invert_matrix(matrix: list[list[float]] | list[list[int]]) -> list[list[float]]:
    n = len(matrix)

    if any(len(row) != n for row in matrix):
        raise ValueError("Matrix must be square.")

    # create augmented matrix [A | I]
    aug = [
        [float(matrix[i][j]) for j in range(n)]
        + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]

    for col in range(n):
        # find row with biggest value on this col to provide numerical stability
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))

        # all 0 in one col
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Matrix is singular and can not be inverted.")

        # swap the row
        # using Row Swap
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        # scale the row so that the pivot element becomes 1
        # using Row Scaling
        pivot_val = aug[col][col]
        aug[col] = [val / pivot_val for val in aug[col]]

        # eliminate current column in all other rows
        # using Row Replacement
        for row in range(n):
            if row != col:
                factor = aug[row][col]  # since aug[col][col] is 1
                aug[row] = [aug[row][c] - factor * aug[col][c] for c in range(2 * n)]

    return [row[n:] for row in aug]


import numpy as np

# correctness verification

A = [[4, 7], [2, 6]]

my_inv = np.asarray(invert_matrix(A))
A = np.asarray(A)
np_inv = np.linalg.inv(A)
print(np.allclose(my_inv, np_inv, rtol=1e-9, atol=1e-12))
```