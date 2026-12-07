# Dynamic Random Sampler: Algorithm Documentation

This document provides a detailed explanation of the data structure and algorithms
implemented in this crate, based on the paper "Dynamic Generation of Discrete Random
Variates" by Matias, Vitter, and Ni (1993/2003).

## Problem Statement

Given $N$ elements with weights $w_1, w_2, \ldots, w_N$, we want to:

1. **Sample**: Generate random index $j$ with probability $\frac{w_j}{\sum_i w_i}$
2. **Update**: Change the weight of element $j$ to a new value $w'_j$

The naive approach (store cumulative weights, binary search) achieves $O(\log N)$ for
sampling but $O(N)$ for updates (rebuilding cumulative sums). This implementation
achieves:

- **Sampling**: $O(\log^* N)$ expected time
- **Updates**: $O(\log^* N)$ amortized expected time

where $\log^* N$ is the iterated logarithm - the number of times you must apply $\log_2$
to $N$ before reaching $\leq 1$. For all practical values of $N$ (up to $2^{65536}$),
$\log^* N \leq 5$.

## Core Data Structure

### Weights in Log Space

All weights are stored internally as $\log_2(w)$ rather than $w$ directly. This provides:

1. **Numerical stability**: Weights spanning from $10^{-300}$ to $10^{300}$ work correctly
2. **Efficient range computation**: Range membership is a simple floor operation
3. **Overflow prevention**: No risk of overflow when computing weight sums

### Ranges

Elements are partitioned into **ranges** $R_j$ based on their weights. Range $R_j$
contains all elements with weights in the interval $[2^{j-1}, 2^j)$.

In log space, this becomes: element with $\log_2(w)$ belongs to range
$j = \lfloor \log_2(w) \rfloor + 1$, i.e., $\log_2(w) \in [j-1, j)$.

**Example**:
- Weight 1.0 ($\log_2 = 0$) goes to range $j=1$
- Weight 2.0 ($\log_2 = 1$) goes to range $j=2$
- Weight 0.5 ($\log_2 = -1$) goes to range $j=0$

### Degrees and Tree Structure

Each range has a **degree** = number of children it contains.

- **Root ranges**: degree = 1 (a single child)
- **Non-root ranges**: degree >= 2 (multiple children)

(Section 4 of the paper generalizes this to a degree bound $d$: roots are the
ranges with degree less than $d$. See below.)

Non-root ranges at level $\ell$ become "elements" at level $\ell+1$, where their
"weight" is the total weight of all children. This creates a forest of trees:

```
Level 3:  [Ranges containing ranges from level 2]
          |
Level 2:  [Ranges containing ranges from level 1]
          |
Level 1:  [Ranges containing actual elements]
          |
Level 0:  [Actual elements with their weights]
```

A root range may be at any level: it is the top of one tree of the forest.

The number of levels is at most $\log^* N + 1$ (Theorem 4 of the paper). The
reason is that a range with many children must have very many descendants: a
range $R_j$ with $m$ children has total weight in $[m 2^{j-1}, m 2^j)$, so it
lands in a range numbered about $j + \lg m$ one level up (Lemma 1). For a range
one level up to have $m$ children, those children must therefore have widely
differing degrees, the largest at least $2^{m-1} + 1$ (Lemma 2). Going down the
tree the degrees grow as a tower of exponentials, which runs out of elements
after $\log^* N$ levels.

### Level Tables

At each level $\ell$, we maintain a **level table** $T_\ell$ containing all root
ranges at that level. The total weight of $T_\ell$ is the sum of weights of all
its root ranges.

## Sampling Algorithm

The sampling algorithm has three steps:

### Steps 1 and 2: Select a Root Range

The paper first selects level $\ell$ with probability proportional to the total
weight of its level table $T_\ell$:

$$P(\text{level } \ell) = \frac{\text{weight}(T_\ell)}{\sum_i \text{weight}(T_i)}$$

and then selects a root range $R_j$ from $T_\ell$ with probability proportional
to its total weight, by searching the root ranges from the largest $j$ down.
The search is fast because the weights of root ranges fall geometrically with
$j$, so it expects to stop within the first few.

Together these two steps select one root range, out of all the root ranges at
every level, with probability proportional to its weight. This implementation
does both at once, with the same largest-first search, over the root ranges of
all the levels together.

The paper's search compares a uniform variate with the cumulative weights
divided by the total weight $W$. Rather than maintain $W$, the implementation
decides for each root range in turn whether to stop there, which it should do
with probability

$$\frac{\text{weight}(R)}{S}, \quad S = \text{weight of } R \text{ and all the root ranges after it.}$$

$S$ is not known without looking at every remaining root range, but it is
bounded. A root range numbered $j$ has fewer than $d$ children each weighing
less than $(2+b) 2^{j-1}$, so all the root ranges numbered $j$ or less, on all
$L$ levels, weigh less than $L (d-1) (2+b) 2^j$ between them. So after looking
at the next few root ranges,

$$\text{seen} \leq S < \text{seen} + L (d-1) (2+b) 2^{j'}$$

where $j'$ is the number of the first range not yet looked at. To decide, draw
$U$ uniformly from $[0, 1)$: stop if $U \cdot \text{upper} < \text{weight}(R)$,
move on if $U \cdot \text{lower} \geq \text{weight}(R)$, and otherwise look at
one more range to tighten the bounds. The bounds close in geometrically, so
this settles after a constant expected number of ranges, and the decision is
exactly the one the true $S$ would give.

All of this is done relative to $2^j$ for the range being decided, so that
weights spanning the whole `f64` range cannot overflow.

### Step 3: Walk Down the Tree

Starting from the selected root range at level $\ell$, walk down to level 1:

For each range $R_j$ at the current level:
1. Use **rejection sampling** to select a child:
   - Pick a random child uniformly
   - Accept with probability $\frac{w_{\text{child}}}{2^j}$
   - If rejected, repeat
2. Move to the selected child at the next lower level
3. Continue until reaching level 1

At level 1, the selected child is an actual element index.

### Rejection Sampling Analysis

Within range $R_j$, all children have weights in $[2^{j-1}, 2^j)$, so:

$$\text{accept probability} = \frac{w_{\text{child}}}{2^j} \geq \frac{2^{j-1}}{2^j} = \frac{1}{2}$$

This guarantees an expected 2 trials per rejection step. Combined with the
$O(\log^* N)$ tree height, step 3 takes $O(\log^* N)$ expected time.

With a tolerance factor $b$ (Section 4, below), children of $R_j$ have weights in
$[(1-b) 2^{j-1}, (2+b) 2^{j-1})$. A child can then weigh more than $2^j$, so the
acceptance probability is instead $\frac{w_{\text{child}}}{(2+b) 2^{j-1}}$, which
is at least $\frac{1-b}{2+b}$.

## Update Algorithm

When element $i$'s weight changes from $w$ to $w'$:

### Basic Update (Section 2.3)

1. If $w'$ is in a different range than $w$:
   - Remove element from old range $R_j$
   - Add element to new range $R_{j'}$
   - Propagate changes up the tree as range weights change

2. If $w'$ is in the same range:
   - Just update the weight within the range
   - Propagate weight changes up

### Section 4 Optimizations

The basic update affects up to $2^\ell$ ranges at level $\ell$, since each range
that changes can cause two changes one level up, so it takes $O(2^{\log^* N})$
expected time (Theorem 3). The Section 4 optimizations achieve $O(\log^* N)$
amortized expected time:

#### Tolerance Factor $b$

Instead of moving elements immediately when they cross range boundaries, we
allow a tolerance. Range $R_j$ accepts weights in:

$$[(1-b) \cdot 2^{j-1}, (2+b) \cdot 2^{j-1})$$

An element is still inserted into the range whose unexpanded interval
$[2^{j-1}, 2^j)$ holds its weight. It only changes ranges when its weight moves
outside the expanded interval, requiring a change of at least $b \cdot 2^{j-1}$.

With $b = 0.4$:
- Range $R_j$ normally covers $[2^{j-1}, 2^j)$
- With tolerance, accepts $[0.6 \cdot 2^{j-1}, 2.4 \cdot 2^{j-1})$

#### Degree Bound $d$

Ranges need at least $d$ children to be non-root. The paper takes

$$d = \frac{1}{2} \left(\frac{2+b}{1-b}\right)^2 2^c$$

for an integer $c \geq 0$, with $b$ chosen so that $\frac{2+b}{1-b}$ is a power
of 2. The amortized bound holds when $c > \lg((\frac{2}{b} + 1)(1 - b))$
(Lemma 9). The paper's example is $b = 0.4$ and $d = 32$ (that is, $c = 2$),
which `OptimizationConfig::optimized()` provides. With $d \geq 16$ the number of
levels is at most $\log^* N - 1$ (Theorem 4').

The paper remarks that in practice $b = 0$ and $d = 2$ are probably good enough.
That is `OptimizationConfig::basic()`, and it is what the Python bindings use.

## Insert and Delete Operations

### Insert

1. Append new element to the element array
2. Insert into appropriate range at level 1
3. Bring the entry for that range in the level above up to date, and so on
   upward: the range's weight has changed, and it may have become non-root

### Delete (Soft Delete)

Elements are soft-deleted by setting weight to 0 ($\log_2(w) = -\infty$):

1. Mark element as deleted (weight = NEG_INFINITY)
2. Remove from its range at level 1
3. Bring the entry for that range in the level above up to date, and so on
   upward: the range's weight has changed, and it may have become a root or empty

Soft deletion preserves index stability - existing indices remain valid.

## Implementation Details

### Log-Sum-Exp Trick

To compute $\log(\sum_i w_i)$ from $\log(w_i)$ values without overflow:

$$\log\left(\sum_i w_i\right) = \max_i(\log w_i) + \log\left(\sum_i 2^{\log w_i - \max}\right)$$

### Numerical Considerations

- Weights stored as $\log_2(w)$ in `f64`
- Deleted elements use `NEG_INFINITY` as sentinel
- Range numbers are `i32` to support negative ranges (weights < 1)

## Complexity Summary

These are the paper's bounds:

| Operation | Time Complexity |
|-----------|-----------------|
| Construction | $O(N)$ expected |
| Sample | $O(\log^* N)$ expected |
| Update (basic) | $O(2^{\log^* N})$ expected |
| Update (Section 4) | $O(\log^* N)$ amortized expected |

Space complexity: $O(N)$

## Differences from the Paper

- **Selecting a root range** (steps 1 and 2 of sampling) searches the root
  ranges largest first, as the paper does, but over all levels at once and
  without maintaining the total weight; see above. Each step of the search
  finds the next root range by an ordered-set lookup per level, so costs
  $O(L \log R)$ for $R$ root ranges rather than constant time.

- **Finding a range's entry in the level above** during an update is done by
  searching the ranges of that level, rather than by following a stored pointer.
  There is at most one range per level for each distinct binary exponent among
  the weights at that level, so this is a handful of ranges unless the weights
  are spread over a very wide range of magnitudes, and never more than about
  2100 for `f64` weights.

- **Inserting and deleting elements.** The paper keeps $N$ fixed. Here, an
  element is deleted by setting its weight to zero, which removes it from its
  range but keeps its index, and elements can be appended.

- **Weights are stored as logarithms**, where the paper assumes exact arithmetic
  on the weights themselves. Sums of weights are therefore subject to
  floating-point rounding.

- **Range numbers are bounded.** They are 32-bit integers, and a log-weight
  given to the Rust core directly can be any finite number, so the lowest and
  highest ranges are open-ended: they hold every weight below $2^{-2^{31}+1}$
  and every weight of at least $2^{2^{31}-2}$. Weights in the same one of these
  ranges need not be within a factor of two of each other, so sampling from one
  uses its largest weight as the bound for the rejection method, which takes
  time linear in the number of elements in it. No `f64` weight is anywhere near
  either range, so the Python bindings never use them.

## Optimizations Implemented

### 1. O(1) Random Child Access

The rejection sampling step requires uniform random selection from range children.
Naive `HashMap` iteration with `nth()` is O(n). We use dual storage:

- `children_vec: Vec<Child>` - O(1) random access by index
- `children_idx: HashMap<usize, usize>` - O(1) lookup by child ID

Removal uses swap-remove to maintain O(1) operations:
1. Look up position via `children_idx`
2. Swap-remove from `children_vec`
3. Update moved element's position in `children_idx`

**Impact**: Up to 83% faster sampling for uniform distributions with 1000 elements.

### 2. Root Selection Without a Total

Selecting a root range needs neither the total weight nor a pass over all the
root ranges; see [Steps 1 and 2](#steps-1-and-2-select-a-root-range).

### 3. Incremental Range Totals

Each range keeps a running sum of its children's weights, relative to the top
of its interval, so that reading the total and changing one child both take
constant time. The sum is recomputed from scratch after as many changes as the
range has children, to stop rounding errors accumulating.

### 4. Lazy Propagation (Section 4)

With tolerance factor $b$, small weight changes don't propagate through the
tree, reducing amortized update cost.

## Benchmark Results

Historical measurements of the effect of optimization 1 (on a development
machine; run `just bench` for current figures):

| Benchmark | Before | After | Improvement |
|-----------|--------|-------|-------------|
| single_sample/uniform/1000 | 1175ns | 198ns | 83% faster |
| single_sample/power_law/1000 | 501ns | 362ns | 28% faster |
| batch_1000/uniform/1000 | 1165us | 199us | 83% faster |
| construction/uniform/1000 | 169us | 135us | 20% faster |

## References

Matias, Y., Vitter, J. S., & Ni, W. (2003). "Dynamic generation of discrete
random variates." Theory of Computing Systems, 36(4), 329-358.

Original conference version: SODA 1993.
