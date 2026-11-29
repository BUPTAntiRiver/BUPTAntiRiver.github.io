# Basics

Dijkstra's algorithm computes, from a source vertex, the shortest path to every other vertex in a graph with **non-negative** edge weights, and the path itself. Non-negativity is what makes the greedy order correct: the smallest pending distance cannot be improved later, because every other route would arrive through a vertex whose distance is already at least as large.

The algorithm keeps three structures:

1. `distance`, the best known distance from the source to each vertex, initialized to infinity with `distance[source] = 0`.
2. `previous`, the predecessor of each vertex on the current best path, initialized to `null`; it is what reconstructs the path at the end.
3. A min-heap of `(distance, vertex)` pairs, seeded with `(0, source)`.

Then it repeats:

4. Pop the pair with the smallest distance. If the popped distance exceeds the current `distance[vertex]`, the entry is stale — a better route to that vertex was found after the entry was pushed — so skip it.
5. For every edge `(u, v, w)` leaving the vertex `u` that was just settled, relax it: if `distance[u] + w < distance[v]`, then set `distance[v] = distance[u] + w`, set `previous[v] = u`, and push `(distance[v], v)`.

```python
from heapq import heappop, heappush

# graph: adjacency list, graph[u] = [(v, w), ...]
distance = [float("inf")] * V
previous = [None] * V
distance[source] = 0
heap = [(0, source)]

while heap:
	d, u = heappop(heap)
	if d > distance[u]:
		continue # stale entry: a shorter route to u was found after this was pushed
	for v, w in graph[u]:
		if distance[u] + w < distance[v]:
			distance[v] = distance[u] + w
			previous[v] = u
			heappush(heap, (distance[v], v))
```

A vertex is settled on its first non-stale pop; the heap may hold several entries per vertex, and the stale check is what makes that lazy deletion safe. Following `previous` backwards from any settled vertex gives its shortest path to the source.

# Complexity

With a binary heap and an adjacency-list graph of $V$ vertices and $E$ edges:

- Initialization: $\mathcal{O}(V)$ for the two maps and $\mathcal{O}(1)$ for the heap.
- Relaxation: each edge is examined once, when its tail is settled ($2E$ examinations if the graph is undirected), costing $\mathcal{O}(1)$ plus a possible heap push of $\mathcal{O}(\log V)$.
- Pops: at most one entry per successful relaxation is pushed, so at most $E + 1$ entries exist and each is popped at most once, at $\mathcal{O}(\log V)$ each.

$$
T = \mathcal{O}\bigl(V + (V + E)\log V\bigr) = \mathcal{O}\bigl((V + E)\log V\bigr), \qquad \text{space} = \mathcal{O}(V + E).
$$

For a connected graph $E \ge V - 1$, so the bound is $\mathcal{O}(E\log V)$; space is the two maps plus a heap that can hold $\mathcal{O}(E)$ stale entries in the worst case.

The dense-graph variant drops the heap and scans the `distance` array for the minimum each round: $V$ rounds of $\mathcal{O}(V)$ scanning plus $\mathcal{O}(V^{2})$ relaxation in total gives $\mathcal{O}(V^{2})$, which is better than $\mathcal{O}(E\log V)$ exactly when $E$ is $\Theta(V^{2})$. Negative weights break the invariant that a settled distance is final, and need a different algorithm (Bellman-Ford, $\mathcal{O}(VE)$).
