Reference: https://en.wikipedia.org/wiki/Bloom_filter

# Basics

A Bloom filter is a probabilistic set whose membership test has one-sided error: a false positive is possible, a false negative is not.

An empty filter is a bit array of $m$ bits, all set to 0, together with $k$ hash functions that map an element to positions in $[0, m)$.

- `add(x)`: hash $x$ with all $k$ functions and set those $k$ bits to 1.
- `test(x)`: hash $x$ with all $k$ functions; if any of the $k$ bits is 0 then $x$ is definitely absent, and if all of them are 1 then $x$ is reported present, which may be only an accident of other elements having set the same bits.

```python
# m-bit array, all zero; h(i, x) maps an element to a position in [0, m)
bits = [0] * m

def add(x):
	for i in range(k):
		bits[h(i, x)] = 1

def test(x):
	for i in range(k):
		if bits[h(i, x)] == 0:
			return False # definitely absent
	return True # present, or a false positive
```

Deletion is not supported, because the bits are shared: clearing the bits of one element would also clear them for every other element hashing there.

# Complexity

Each operation performs $k$ hash evaluations and $k$ bit accesses, so `add` and `test` are both $\mathcal{O}(k)$ in time, independent of how many elements $n$ have been inserted. Space is $m$ bits, i.e. $c = m/n$ bits per element.

For the error rate, take uniform hashing: one insertion leaves a given bit at 0 with probability $1 - 1/m$, so after $n$ insertions it is still 0 with probability $(1 - 1/m)^{kn} \approx e^{-kn/m}$, and it is 1 with probability $1 - e^{-kn/m}$. A queried element is a false positive exactly when all $k$ of its bits are already 1:

$$
p = \left(1 - e^{-kn/m}\right)^{k}.
$$

This treats the bits as independent, which is not exactly true, but it is a close approximation: $p$ grows with $n$ (more bits occupied) and shrinks with $m$ (more room), which is the trade-off the filter is tuned by.

For a fixed load factor $c = m/n$, the rate is minimized at

$$
k^{\star} = c\ln 2, \qquad p^{\star} = 2^{-k^{\star}} \approx 0.6185^{\,c},
$$

so $p$ falls geometrically in the number of bits per element. Reaching $p \approx 10^{-2}$ costs $c \approx 9.6$ bits per element with $k \approx 7$ hash functions, against roughly $32$ bits per element for an exact hash set of 32-bit values.
