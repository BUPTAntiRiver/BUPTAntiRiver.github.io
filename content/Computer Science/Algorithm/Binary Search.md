# Basics

Binary search finds a `target` in a **sorted** array by halving the interval that can still contain it. It keeps a closed window `[left, right]` under the invariant "if `target` is present, its index lies in `[left, right]`", compares the middle element against `target`, and discards the half that cannot hold the answer.

```python
def binary_search(nums, target):
	left, right = 0, len(nums) - 1
	while left <= right:
		mid = (left + right) // 2
		if nums[mid] == target:
			return mid
		elif nums[mid] < target:
			left = mid + 1
		else:
			right = mid - 1
	return -1 # not found
```

Two details carry the correctness: the updates must step past `mid` (`left = mid + 1`, `right = mid - 1`; assigning `mid` leaves the window unchanged and loops forever), and `left <= right` is the condition that matches the closed interval. Sortedness is a precondition, not something the loop checks.

# Complexity

Every iteration halves the window, from `r - l + 1` candidates to at most $\lfloor (r-l)/2 \rfloor$. After $t$ iterations at most $n/2^{t}$ candidates are left, so the loop ends once $n/2^{t} < 1$, that is after

$$
t = \lceil \log_2 (n+1) \rceil = \mathcal{O}(\log n)
$$

iterations, each doing $\mathcal{O}(1)$ work. The iterative form uses $\mathcal{O}(1)$ space, keeping only `left`, `right` and `mid`; the recursive form costs $\mathcal{O}(\log n)$ stack frames.

The bound covers the search alone. On an array that is not already sorted, the $\mathcal{O}(n\log n)$ sort dominates, and one linear scan is cheaper than sorting; for $q$ queries the total is $\mathcal{O}(n\log n + q\log n)$, with the sort done once and reused.
