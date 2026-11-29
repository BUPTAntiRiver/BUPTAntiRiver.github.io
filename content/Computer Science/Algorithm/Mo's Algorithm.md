Inspired by https://leetcode.cn/problems/valid-k-unique-subarrays-i/

# Basics

Mo's algorithm can be applied when we need to compute statistics about sub-arrays of given array. We have given array `nums` of length $n$ and query array `queries` consists of left and right index pairs `(l, r)`. We cannot solve this problem under $O(N^{2})$ with naive sliding window, but Mo's algorithm is smarter, it divides `nums` into blocks (block size is usually $\frac{n}{\sqrt{ q }}$) and moves window boarders towards sorted queries.

We sort queries based on `l // b` but if we have an equal, we check `r`. An common optimization here is to sort `r` differently on even and odd indices, like this:

```python
# block size, a sqrt decomposition of the index range
n = len(nums)
q = len(queries)
b = max(1, int(n // (q ** 0.5)))

queries.sort(key=lambda q: (
	q[0] // b,
	q[1] if (q[0] // b % 2) == 0 else -q[1]
))
```

After initialization and defining statistics updating methods, we can run through the queries:

```python
# current window boarders, 0 and -1 means no elements included
ll = 0
rr = -1
for l, r in queries:
	# expand first, contract second, so that remove is only ever called on elements that are in the window
	while ll > l:
		ll -= 1
		add(nums[ll])
	while rr < r:
		rr += 1
		add(nums[rr])
	while ll < l:
		remove(nums[ll])
		ll += 1
	while rr > r:
		remove(nums[rr])
		rr -= 1
	# do some operations with maintained statistics
```

# Complexity

The analysis counts pointer steps: every iteration of one of the four `while` loops is exactly one `add` or `remove` on the window, and the loops start and stop at the two borders of the query, so the number of steps equals the distance the borders travel. Everything else is $\mathcal{O}(1)$ per query.

## Cost model

Let $n$ = `len(nums)`, $q$ = `len(queries)` and $b$ = block size, and assume $0 \le l \le r < n$ for every query. A single `add` or `remove` is $\mathcal{O}(1)$: it updates a frequency counter, a running sum, or a count array, and nothing else. Then the total cost is the sort plus the total distance travelled by the two borders,

$$
T = \mathcal{O}(q\log q) + \bigl(\text{total border movement}\bigr),
$$

and since the left and right borders are moved by disjoint loops, their costs simply add. That is why the analysis splits into two independent sums.

## Left border

Sorting primarily by `l // b` cuts the queries into $\lceil n/b \rceil$ blocks, block $k$ being exactly the queries with $k = \lfloor l/b \rfloor$, that is, $l \in [kb, (k+1)b)$. Two queries of the same block therefore differ by less than $b$ in `l`, whatever their `r` is, so if block $k$ holds $q_k$ queries, the left border travels at most $b\,q_k$ while that block is being processed. Summing over the blocks and using $\sum_k q_k = q$,

$$
\text{left movement} \;\le\; \sum_k b\,q_k \;=\; bq.
$$

This term does not involve $n$: it depends on how many queries land in each block, not on where the blocks are.

## Right border

The second sort key makes `r` monotone inside a block — ascending for even $k$, descending for odd $k$ — so a single block sweeps `r` across at most $n$ positions. Carrying `r` from the last query of one block to the first query of the next costs at most another $n$, hence

$$
\text{right movement} \;\le\; \left\lceil \frac{n}{b} \right\rceil \cdot 2n \;=\; \mathcal{O}\!\left(\frac{n^{2}}{b}\right).
$$

The odd-even rule is what keeps the boundary cheap: an ascending block ends at large `r`, and the descending block that follows starts from large `r` again instead of sweeping back down to $0$. It is a constant-factor optimization, not an asymptotic one — the bound above covers the worst case with or without alternation, and in typical instances it roughly halves this term.

## Optimal block size

Adding the two sums,

$$
T(b) = \mathcal{O}\!\left(q\log q + bq + \frac{n^{2}}{b}\right).
$$

The two movement terms trade off against each other, and AM-GM balances them exactly:

$$
bq + \frac{n^{2}}{b} \;\ge\; 2\sqrt{bq \cdot \frac{n^{2}}{b}} \;=\; 2n\sqrt{q}, \qquad \text{with equality iff } bq = \frac{n^{2}}{b}.
$$

So the optimal block size, and the bound it yields, are

$$
b^{\star} = \frac{n}{\sqrt{q}}, \qquad T = \mathcal{O}\!\left(q\log q + n\sqrt{q}\right).
$$

Keeping the factor $2$ of the right border instead of dropping it into the big $\mathcal{O}$ shifts the optimum to $\sqrt{2}\,b^{\star}$ and the bound to $2\sqrt{2}\,n\sqrt{q}$ — a constant, not a different order.

The familiar claim is the case $q = \Theta(n)$, for which $b^{\star} = \Theta(\sqrt n)$ and

$$
T = \mathcal{O}\!\left(q\log q + n\sqrt{q}\right) = \mathcal{O}(n\sqrt n),
$$

against $\Theta(nq)$ for re-scanning $[l,r]$ from scratch for every query. Concretely, $n = q = 10^{5}$ gives $b = 316$ and at most about $bq + 2n^{2}/b \approx 9.5 \times 10^{7}$ border steps, versus $10^{10}$ element reads for the naive scan.

The subtle point is that $b = \sqrt{n}$ is optimal _only_ because $q \approx n$. The block size the analysis actually prescribes is $b^{\star} = n/\sqrt{q}$:

| number of queries                             | $b^{\star}$ | $T = \mathcal{O}(\cdot)$ |
|-----------------------------------------------|-------------------------------------------|-------------------------------------------|
| $\Theta(n)$     | $\sqrt{n}$ | $n\sqrt{n}$ |
| $\Theta(\sqrt{n})$     | $n^{3/4}$ | $n^{5/4}$ |
| $\Theta(n^{2})$     | $1$ | $n^{2}\log n$ |
| any $q \le n^{2}$ | $n/\sqrt{q}$ | $q\log q + n\sqrt{q}$ |

Two edge cases follow from the formula:

- $b^{\star} < 1$ exactly when $q > n^{2}$, and there are only $n(n+1)/2$ distinct intervals, so such a query list is necessarily full of duplicates. Deduplicate first, then $b = 1$ is the right setting — and with $b = 1$ each block is a single `l`, so the left border never moves in the block and the total collapses to the right-border term.
- At the other extreme, $q = 1$ gives $b^{\star} = n$: one block, monotone `r`, a single $\mathcal{O}(n)$ sweep, which is what the formula predicts. Since $b$ must be an integer in code, `b = max(1, int(n / math.sqrt(q)))` implements $b^{\star}$, and reduces to the usual $\sqrt{n}$ for $q \approx n$.

## Space

$\mathcal{O}(n + q)$: the array itself, the statistic's own state (a count array over the value domain, or a hash map with at most $n$ keys, plus a few counters), and the query list, which is sorted in place. There is no per-query working storage — the window is shared by all queries, which is exactly why the work is amortized instead of charged per query.