# Method E: Outlier Detection and Graph Signal Recovery

This file explains Method E from the graph signal assignment: the detection idea, how the implementation works, how its parameters are trained, and how to register and evaluate it in the notebook.

## 1. The method

**Neighbourhood-median outlier detection followed by confidence-weighted Laplacian smoothing.**

The main idea is to compare each sensor's reading with a robust estimate from its neighbours. A sensor that differs substantially from its neighbours is treated as potentially unreliable. Instead of always deleting its reading, Method E reduces its influence and then performs graph smoothing.

### 1.1 Neighbourhood weighted median

For node \(i\), let \(\mathcal{N}(i)\) be its neighbours. The reference value is the weighted median of their current readings:

\[
m_i = \operatorname{WeightedMedian}
\left(
\{y_j:j\in\mathcal{N}(i)\},
\{W_{ij}t_j:j\in\mathcal{N}(i)\}
\right),
\]

where \(W_{ij}\) is the edge weight and \(t_j\) is the current trust assigned to neighbour \(j\).

The weighted median is less sensitive to extreme neighbour readings than the arithmetic mean.

### 1.2 Residual and robust scale

The deviation of node \(i\)'s original reading from its neighbourhood reference is

\[
r_i = y_i-m_i.
\]

The method estimates a global robust scale using the median absolute deviation (MAD):

\[
s = \max\left(
1.4826\operatorname{median}_i
\left|r_i-\operatorname{median}(r)\right|,
10^{-6}
\right).
\]

The factor \(1.4826\) makes the MAD comparable to the standard deviation for normally distributed data.

### 1.3 Outlier flag

A node is flagged when its residual is larger than the threshold and it has enough neighbours:

\[
\operatorname{flag}_i =
\left(|r_i|>ks\right)
\land
\left(\deg(i)\geq d_{\min}\right).
\]

The minimum-degree condition avoids making an outlier decision from a very small neighbourhood.

### 1.4 Soft confidence weights

In the current configuration, Method E uses `mode="soft"`. A normal node keeps full trust:

\[
t_i=1.
\]

For a flagged node, its trust is reduced according to

\[
t_i =
\max\left(
\frac{ks}{\max(|r_i|,10^{-12})},
a_{\min}
\right).
\]

Thus, a larger residual receives a smaller confidence weight, with a lower bound \(a_{\min}\).

### 1.5 Final graph reconstruction

Let \(T=\operatorname{diag}(t_1,\ldots,t_n)\) and let \(L=D-W\) be the graph Laplacian. Method E solves

\[
\hat{x}
=
\arg\min_x
\left[
(x-y)^\top T(x-y)
+
\lambda x^\top Lx
\right].
\]

The corresponding linear system is

\[
(T+\lambda L)\hat{x}=Ty,
\]

so the implementation computes

\[
\boxed{\hat{x}=(T+\lambda L)^{-1}Ty}.
\]

The confidence matrix reduces the effect of suspicious measurements, while the Laplacian term encourages connected nodes to have similar reconstructed values.

## 2. Implementation structure

The implementation is split into four functions.

| Function | Responsibility |
|---|---|
| `weighted_median(values, weights)` | Computes a weighted median |
| `neighbors_median(W, y, trust)` | Computes one neighbourhood reference per node |
| `detect_outliers(W, y, y_now, trust, k, min_deg)` | Computes residuals, robust scale, and flagged nodes |
| `solve_E(G, y, ...)` | Builds the graph matrices, updates trust, and solves the final system |

### 2.1 Serving function

The serving function accepts the NetworkX graph and its readings, converts the graph to an adjacency matrix, and returns the reconstructed signal as a NumPy array.

```python
def weighted_median(values, weights):
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights)
    return values[np.searchsorted(cumulative, 0.5 * cumulative[-1])]


def neighbors_median(W, y, trust):
    med = y.copy()
    for i in range(len(y)):
        neighbors = np.where(W[i] > 0)[0]
        if len(neighbors) > 0:
            med[i] = weighted_median(
                y[neighbors],
                W[i, neighbors] * trust[neighbors]
            )
    return med


def detect_outliers(W, y, y_now, trust, k, min_deg):
    degree = (W > 0).sum(axis=1)
    med = neighbors_median(W, y_now, trust)
    residual = y - med

    scale = 1.4826 * np.median(
        np.abs(residual - np.median(residual))
    )
    scale = max(scale, 1e-6)

    flagged = (
        (np.abs(residual) > k * scale)
        & (degree >= min_deg)
    )
    return flagged, residual, med, scale


def solve_E(
    G, y, lam=0.3, k=3.0, mode="drop", rounds=2,
    min_deg=3, a_min=0.05, hybrid_deg=4
):
    y = np.asarray(y, dtype=float)
    n = len(y)

    W = nx.to_numpy_array(
        G,
        nodelist=range(n),
        weight="weight",
        dtype=float
    )
    L = np.diag(W.sum(axis=1)) - W
    degree = (W > 0).sum(axis=1)

    trust = np.ones(n)
    y_now = y.copy()

    if rounds < 1:
        rounds = 1

    for _ in range(rounds):
        flagged, residual, med, scale = detect_outliers(
            W, y, y_now, trust, k, min_deg
        )

        soft = np.maximum(
            k * scale / np.maximum(np.abs(residual), 1e-12),
            a_min
        )

        trust = np.ones(n)
        y_now = y.copy()

        if mode == "drop":
            trust[flagged] = a_min
        elif mode == "soft":
            trust[flagged] = soft[flagged]
        elif mode == "hybrid":
            trust[flagged] = np.where(
                degree[flagged] < hybrid_deg,
                soft[flagged],
                a_min
            )
        elif mode == "impute":
            y_now[flagged] = med[flagged]
        else:
            raise ValueError(
                "Can't detect mode. drop/soft/hybrid/impute"
            )

    x_hat = np.linalg.solve(
        np.diag(trust) + lam * L,
        trust * y_now
    )
    return x_hat
```

**Important implementation details:**
- The graph is converted using `nodelist=range(n)`, so this implementation assumes node labels are `0, 1, ..., n-1`, as in the assignment simulator.
- `rounds` repeats the detection and trust-update procedure. The reconstruction system is solved once, after the loop; the code does not reconstruct `x_hat` during each round.
- In `soft` mode, `y_now` remains the original reading vector. The trust weights, rather than imputed values, reduce the influence of flagged readings.
- The code supports `drop`, `soft`, `hybrid`, and `impute`; the current training setup uses `soft`.

## 3. Parameters and training

The method has two parameters selected by the current training function:

| Parameter | Meaning |
|---|---|
| `lam` | Strength of graph Laplacian smoothing |
| `k` | Outlier threshold multiplier applied to the robust scale |

Other settings are fixed in the current training setup:

| Parameter | Current value | Meaning |
|---|---:|---|
| `mode` | `"soft"` | Reduce the confidence of flagged readings |
| `rounds` | `2` | Number of detection/trust-update rounds |
| `min_deg` | `3` | Minimum number of neighbours required to flag a node |
| `a_min` | `0.05` | Minimum trust assigned to a flagged node |
| `hybrid_deg` | `4` | Degree threshold used only by `hybrid` mode |

### 3.1 Training search

The current `train_E()` performs a grid search over:

```python
lambda_grid = [0.03, 0.1, 0.3, 1, 3, 10]
k_grid = [2.0, 2.5, 3.0, 3.5, 4.0]
```

For each pair, it calls the shared `score_method()` function. That function returns per-trial RMSE arrays for the simulator families. The training function first averages the RMSE within each family, then averages the family means to obtain the `Average` score used to rank parameter pairs.

The current training setup evaluates the main case: `noise_level="mid"` and `scenario="O1"`.

```python
E_TRAINED, E_RESULTS = train_E()

print("Best parameters:")
print(E_TRAINED)

display_E_training(E_RESULTS)
```

The returned parameter dictionary contains the selected `lam` and `k`, together with the fixed settings used by the method.

**Avoid data leakage:** tune parameters on the designated tuning seeds. Keep reporting or confirmation seeds for the team's separate final evaluation.

## 4. How to run and register Method E

1. Run the notebook cells that define the simulator, graph utilities, `score_method()`, and the shared evaluation functions.
2. Run the cells defining `weighted_median`, `neighbors_median`, `detect_outliers`, and `solve_E`.
3. Run the training cell to create `E_TRAINED` and `E_RESULTS`.
4. Register Method E in the dictionary passed to the shared checks and robustness-table functions:

```python
METHODS = {
    # Keep the team's existing method entries here.
    "Method E": (solve_E, E_TRAINED),
}
```

Do not replace the other methods in the team's dictionary; add the Method E entry alongside them.

5. Run the shared evaluation:

```python
display(check_methods(METHODS))
display(make_robustness_table(METHODS))
```

The health check verifies basic solver behaviour, while the robustness table compares performance across the assignment's standard scenarios.

## 5. Current observed results

In the run discussed during development, the robustness table was:

| Method | Main case | Less noise | More noise | No outliers | Big outliers | Neighbor outliers |
|---|---:|---:|---:|---:|---:|---:|
| Do nothing | 0.933 | 0.783 | 1.170 | 0.697 | 1.415 | 1.032 |
| **Method E** | **0.561** | **0.496** | **0.678** | **0.480** | **0.661** | **0.617** |

These values are the observed results from that run, not guaranteed results for every notebook version or random seed. Lower RMSE indicates better reconstruction accuracy. Method E improved on the Do nothing baseline in all six reported scenarios.

However, RMSE alone does not establish that the detector correctly identifies outlier nodes. If the report makes claims about outlier detection quality, also evaluate detection metrics such as precision, recall, and F1 using the simulator's known `outlier_nodes`.

## 6. Limitations and interpretation

- **Neighbourhood assumption:** the method assumes a node's neighbours provide useful evidence about its expected value. A legitimate sharp boundary in the underlying graph signal can therefore look like an outlier.
- **Global robust scale:** the MAD scale is computed globally from all node residuals. If residual distributions differ substantially across graph regions, one global threshold may not fit every node.
- **Minimum degree:** nodes with fewer than `min_deg` neighbours cannot be flagged by the current detector, even if their readings are abnormal.
- **Repeated detection:** `rounds` updates the trust values used in later neighbourhood medians, but the final reconstruction is still solved only once.
- **Detection versus reconstruction:** a low reconstruction RMSE is evidence of useful signal recovery, but it is not by itself evidence of high outlier-detection precision or recall.

