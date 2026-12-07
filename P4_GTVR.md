# P4 GTVR Method — Guide and Running Instructions

This guide covers the P4 cells in Section VII of [the group assignment notebook](Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb). They follow P3 and precede P5. The mathematical derivations are in [the P4 report subsection](report/sections/03_3_gtvr.tex).

## 1. The method

Graph Total Variation Regularization (GTVR) assumes that a clean sensor value is usually close to the weighted average of its neighbors. Let $W$ be the weighted adjacency matrix, $D_{ii}=\sum_j W_{ij}>0$, and $A=D^{-1}W$. Then $(Ax)_i$ is the weighted neighborhood average of $x$ at vertex $i$. P4 uses the quadratic graph-shift penalty from Chen et al. [Signal Recovery on Graphs: Variation Minimization, Section IV](https://arxiv.org/abs/1411.7414v3)

With $B=I-A$ and $H=B^\top B$, the serving function minimizes

$$
J_\alpha(x)=\tfrac12\|x-y\|_2^2+\tfrac{\alpha}{2}\underbrace{\|(I-A)x\|_2^2}_{x^\top Hx},
\qquad \alpha\geq 0.
$$

The first term fits the observations and the second penalizes deviations from neighborhood averages. Both terms are quadratic. The edgewise $\ell_1$ total variation introduced in Chapter 2 measures absolute differences along individual edges.

| Parameter | Code name | Effect |
|---|---|---|
| $\alpha$ | `alpha` | Controls smoothing. At $\alpha=0$ the estimate equals the readings. As $\alpha$ increases, the estimate approaches the arithmetic mean of the readings at every vertex. |

**Why the solve works.** The gradient is $x-y+\alpha Hx$, so the solution satisfies $(I+\alpha H)\hat x=y$. For every nonzero $v$, the system matrix has quadratic form $\|v\|_2^2+\alpha\|Bv\|_2^2>0$. The objective is strictly convex and the system has one solution. Because $A\mathbf{1}=\mathbf{1}$, we have $H\mathbf{1}=0$, which gives mean preservation and the constant-shift property tested by P1.

## 2. Serving and training cells

| Cell | What it does |
|---|---|
| **Serving** | `solve_gtvr(G, y, alpha=None)` builds $H$ from the supplied graph and calls `np.linalg.solve` once. It returns one estimate per node in `node_id` order. |
| **Training** | `p4_train(trial_count=N_TRIALS)` searches for $\alpha$ on the shared simulator. It returns the recommended settings, the best score at each stage, and all scored values. |
| **Run training** | Runs the search, displays `p4_stages`, plots `p4_grid`, and prints the recommended and saved settings. `P4_APPLY_RESULT` defaults to `False`. |
| **Checks** | Runs P1's health check, main-case scoreboard, six-situation robustness table, and hide-and-predict check using the saved settings. |
| **Serving on the real readings** | Produces `p4_x_hat` and `p4_predictions`, verifies the linear-system residual and mean, displays the five largest corrections, and plots the observed and recovered values on the same color scale. |

The solver uses NumPy and NetworkX. The training and diagnostics use the simulator's pandas and Matplotlib imports. The expected graph has positive weighted degree at every node and labels `0, ..., len(y)-1`. The solve is deterministic and preserves both input arguments.

## 3. Saved setting and team registration

The saved setting in the serving cell is

```python
P4_TRAINED = {"alpha": 3.0}
```

`solve_gtvr(G, y)` reads this setting at call time. The Checks cell creates the registration dictionary

```python
P4_METHODS = {"GTVR (P4)": (solve_gtvr, P4_TRAINED)}
```

Include this entry in the team's `methods` dictionary and set `simplicity["GTVR (P4)"] = 3` for `run_competition`. Use `seed_set="reporting"` for the team's joint run after the settings are fixed. The hide-and-predict fixed point solves the masked GTVR problem exactly, up to the stopping tolerance, for $\alpha=3.0$. The entry can be used without an `approximate` label.

## 4. How to run

1. Keep `public_cases.json` beside the notebook. Run Sections III and IV and check that the representative MSSV `2670265` maps to case `20260066` with 32 nodes and 81 edges.
2. Run `SIMULATOR` and `CHOOSING THE METHOD` in Section VII, then the five P4 cells in order. For a quick run with the saved setting, run **Serving**, **Checks**, and **Serving on the real readings** after those shared cells.
3. If the team selects P4 for submission, run the Section VIII cell defining `save_submission` and call `save_submission(p4_x_hat)` after confirming the group IDs in Section III.

## 5. How to retrain

Training uses the main case (`mid` noise, $\sigma=0.7$, and O1 outliers) on the `tuning` seeds. It evaluates the same 300 trials per family for each candidate and scores $\alpha$ by the average RMSE against the known synthetic truth.

1. **Coarse grid.** Evaluate $\alpha\in\{0.5,2,6\}$ and keep the lowest average RMSE.
2. **Refinement.** Evaluate five points centered at the best $\alpha$ on the log scale. Begin with a log step of $\tfrac12\log(2/0.5)$ and halve the step at each subsequent stage.
3. **Stop.** Finish after two consecutive gains smaller than $0.001$, or after six fine stages.
4. **Round.** Try one significant digit, then two. Accept a rounded value when the increase in average RMSE is at most one paired standard error or below $0.001$.

To retrain, run **Training** and **Run training**. Set `P4_APPLY_RESULT = True` before running the second cell to apply the result in the current session, then rerun the downstream P4 cells. To persist a new value, update `P4_TRAINED` in **Serving** and rerun that cell.

## 6. Current results

### Tuning search

| Stage | Best $\alpha$ | Mean RMSE | Gain |
|---|---:|---:|---:|
| 0 (coarse) | 2.00000 | 0.544527 | — |
| 1 | 4.00000 | 0.540784 | 0.003743 |
| 2 | 2.82843 | 0.538997 | 0.001787 |
| 3 | 2.82843 | 0.538997 | 0.000000 |
| 4 | 3.08442 | 0.538837 | 0.000160 |

The rounded setting $\alpha=3.0$ scores $0.538840$. Its paired gap from the refined minimum is $3.45\times10^{-6}$, with a standard error of $5.05\times10^{-5}$.

### Main-case scoreboard (tuning seeds)

| Method | Gradient | Regions | Event | Average |
|---|---:|---:|---:|---:|
| Do nothing | 0.933 | 0.935 | 0.931 | 0.933 |
| **GTVR (P4), $\alpha=3.0$** | **0.449** | **0.629** | **0.538** | **0.539** |

### Robustness (average RMSE on tuning seeds)

| Method | Main case | Less noise | More noise | No outliers | Big outliers | Neighbor outliers |
|---|---:|---:|---:|---:|---:|---:|
| Do nothing | 0.933 | 0.783 | 1.170 | 0.697 | 1.415 | 1.032 |
| **GTVR (P4)** | **0.539** | **0.499** | **0.625** | **0.471** | **0.708** | **0.638** |

GTVR beat the raw-reading reference in all six situations. All P1 health checks passed. The timing check estimated about 0.1 s for 900 solves on the verification machine.

### Assigned graph

The arithmetic mean stayed at $21.5719$, and the standard deviation fell from $1.575$ to $1.407$. The infinity norm of the linear-system residual was approximately $4.1\times10^{-14}$, below the notebook's $10^{-8}$ threshold.

| Node ID | Reading $y_i$ | Estimate $\hat x_i$ | Correction $\hat x_i-y_i$ |
|---:|---:|---:|---:|
| 11 | 23.207 | 22.198 | −1.009 |
| 23 | 18.656 | 19.561 | +0.905 |
| 30 | 20.271 | 19.395 | −0.876 |
| 18 | 22.788 | 22.007 | −0.781 |
| 29 | 19.944 | 20.701 | +0.757 |

| Hide-and-predict method | Median absolute miss | Mean absolute miss | Unsettled nodes |
|---|---:|---:|---:|
| GTVR (P4) | 0.6436 | 0.6805 | 0 |
| Neighbor average | 0.6747 | 0.6910 | 0 |

The misses are measured against held-out readings. The true recovery RMSE on the assigned graph requires the instructor's ground truth.

## 7. Limitations

- Squared fidelity gives high leverage to extreme readings. Increasing $\alpha$ can spread their effects through the graph.
- The neighborhood penalty can smooth real boundaries and attenuate localized events. On the simulator's main case, the regional family has the highest RMSE of the three families.
- The saved $\alpha$ was tuned for this graph and the simulator's signal and noise assumptions. If the assignment dataset or simulator changes, rerun the tuning and checks.
