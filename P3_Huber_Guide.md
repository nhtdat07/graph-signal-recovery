# P3 Huber Method: Guide and Running Instructions

This file explains the P3 cells in `Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb`: what the method is, what each cell does, how to run it, and how to retrain its two knobs. The P3 cells come right after P1's "CHOOSING THE METHOD" cell in Section VII.

## 1. The method

Huber data term plus Laplacian smoothing, solved by IRLS (Iteratively Reweighted Least Squares).

**Model.** Minimize

$$\sum_i \varphi_\delta(y_i - x_i) + \lambda\, x^\top L x,
\qquad
\varphi_\delta(r) =
\begin{cases}
r^2 & |r| \le \delta \\
\delta\,(2|r| - \delta) & |r| > \delta
\end{cases}$$

This is the scaling used by Boyd & Vandenberghe. Small misses count as normal noise. Big misses grow only linearly, so one bad sensor cannot drag its neighbours far.

**The two knobs.**

| Knob | Code name | Meaning |
|---|---|---|
| λ | `_lambda` | How strongly connected sensors are pulled toward each other (smoothness) |
| δ | `delta` | How big a miss must be before a sensor is trusted less (same units as the readings) |

## 2. Serving vs training

| Cell | Role | Loop inside | Uses the real `y`? |
|---|---|---|---|
| **Serving** | `solve_huber(G, y, _lambda, delta)`, the function the simulator, the team's competition and the final submission call | **Inner loop (IRLS):** reweight → solve $(W + \lambda L)x = Wy$ → repeat until the largest change < `P3_TOLERANCE` | Yes, when serving |
| **Training** | `p3_train(...)`, a coarse-to-fine search for `_lambda` and `delta` | **Outer loop:** see below | No. Only the simulator's **tuning** seeds |
| **Run training** | With `P3_RETRAIN = True`, runs the search, applies the result for this session, and prints one line to paste into the serving cell. With `False` (the default), it skips the search | — | No |
| **Checks** | P1's health check, robustness table, IRLS round counts (tuning seeds only) | — | No |
| **Serving on real data** | Huber on the real readings: inner-loop convergence and the sensors Huber trusts less | — | Yes |

**How the outer loop (training) searches:**
1. **Stage 0, coarse grid:** P1's λ list `[0.03, 0.1, 0.3, 1, 3, 10]` × δ at 0.5, 1, 1.345 and 2 times the noise size (σ = 0.7), plus "huge δ", which is the plain Laplacian baseline.
2. **Stages 1, 2, …, fine grids:** a 5×5 grid around the best pair, with the step on a log scale halved each stage.
3. **Stop** when 2 stages in a row each improve the best Average by less than 0.001, or after 5 fine stages.

**Notes:**
- Huber has **no learned weights**. Training only chooses the two knobs. The IRLS trust weights are recomputed from scratch for every new input, and IRLS round 1 is exactly the Laplacian method.
- The **"reporting"** and **"confirmation"** seed sets are not used by the P3 cells. They are kept for the team's official run (`run_competition`).

## 3. The saved knobs ("checkpoint")

The trained knobs are saved as a literal at the top of the **serving** cell:

```python
P3_TRAINED = {"_lambda": 0.3, "delta": 0.7}
P3_TRAINED_BASELINE_LAMBDA = 0.5
```

`solve_huber(G, y)` with no knobs given reads `P3_TRAINED` **every time it is called**, so it always serves the latest saved knobs. For the scoreboard or the competition, register the method as either of these. Both use the latest saved knobs:

```python
"Huber (P3)": (solve_huber, {})
"Huber (P3)": (solve_huber, P3_TRAINED)
```

`P3_TRAINED_BASELINE_LAMBDA` is the best λ for the plain Laplacian (δ huge). The checks use it as a fair baseline for comparison. It is P2's fine-tuned value (`P2_TRAINED`, λ = 0.5), not the best value of P3's coarse grid (0.3): P3's fine stages only refine λ around the winning δ, so the huge-δ column never gets past the coarse grid, which jumps from 0.3 to 1 and misses the optimum (see `P2_Laplace_Guide.md`, section 6). Retraining P3 does not change it. If P2 retrains, the run-training cell prints a note when the two values differ.

## 4. How to run

1. Run Sections III and IV, then every cell of Section VII from the top: P1's simulator, P1's "CHOOSING THE METHOD", then the P3 cells in order.
2. With `P3_RETRAIN = False` (the default), the P3 cells take about 1–2 minutes in total. The checks cell is the slowest.

## 5. How to retrain (for example when P1 adds test sets)

1. Run everything down to the P3 cells, as in section 4.
2. In the **Run training** cell, set `P3_RETRAIN = True`.
   - `P3_SITUATIONS` chooses which situations the knobs are trained on. It can be any subset of `P3_ALL_POSSIBLE_CASES`, and by default it is **all of them**.
   - For a quick look, set `P3_TRIALS = 50`. Use 300, the default `N_TRIALS`, for values you send to P1.
3. Run that cell. It shows the stages, the coarse grid and a plot of every pair scored, and it **applies the new knobs straight away** for the rest of the session.
   - Time grows with the number of situations: about 15–25 minutes per situation with 300 trials. All 12 cases take about 3–5 hours with 300 trials, or about 40 minutes with 50 trials.
4. At the end it prints one line. **Paste it over the old `P3_TRAINED` line** at the top of the serving cell, then run the serving cell again. This makes the new knobs permanent.
5. Set `P3_RETRAIN` back to `False`, so "Run All" does not retrain every time.

⚠️ Do not run two long simulator jobs at the same time. Both slow down a lot.

**Which situations to train on.** The training cell builds the full list from P1's dicts:

```python
P3_ALL_POSSIBLE_CASES = [{"noise_level": noise_level, "scenario": scenario}
                         for noise_level in SIGMA for scenario in OUTLIER_SCENARIOS]
P3_DEFAULT_TRAINING_CASE = [{"noise_level": "mid", "scenario": "O1"}]    # P1's main case
```

There are 3 noise levels × 4 outlier scenarios, so 12 cases today. If P1 adds a noise level to `SIGMA` or a scenario to `OUTLIER_SCENARIOS`, the list grows by itself. If P1 adds a family to `SIMULATOR_FAMILIES`, nothing needs changing, because every situation is already scored on every family. A retrain with the default `P3_SITUATIONS` then covers the new cases.

Other choices for `P3_SITUATIONS`:

```python
P3_SITUATIONS = P3_ALL_POSSIBLE_CASES       # default: every case
P3_SITUATIONS = P3_DEFAULT_TRAINING_CASE    # only P1's main case (what the saved knobs used)
P3_SITUATIONS = list(SITUATIONS.values())   # the six situations of P1's robustness table
P3_SITUATIONS = [case for case in P3_ALL_POSSIBLE_CASES if case["noise_level"] == "mid"]
```

With more than one situation, a knob pair's score is its error averaged over all the chosen situations, so every case counts equally.

## 6. Current results (tuning seeds)

**Trained knobs:** λ = 0.3, δ = 0.7, from the main case only (`P3_DEFAULT_TRAINING_CASE`: mid noise, O1 outliers) with 300 trials. They were trained before the all-cases default existed and have not yet been retrained on all 12 cases. The fine stages found nothing better than this pair from the coarse grid. Its neighbour (λ = 0.3, δ = 0.94) scores almost the same, so the choice is not fragile.

**Coarse grid** (Average error, smaller is better):

| λ \ δ | 0.35 (0.5σ) | 0.7 (1σ) | 0.94 (1.345σ) | 1.4 (2σ) | huge (Laplacian) |
|---|---|---|---|---|---|
| 0.03 | 0.816 | 0.834 | 0.834 | 0.834 | 0.834 |
| 0.1 | 0.597 | 0.672 | 0.691 | 0.699 | 0.699 |
| 0.3 | 0.594 | **0.549** | 0.553 | 0.567 | 0.575 |
| 1 | 0.887 | 0.699 | 0.648 | 0.611 | 0.600 |
| 3 | 1.218 | 1.027 | 0.946 | 0.863 | 0.806 |
| 10 | 1.411 | 1.320 | 1.267 | 1.196 | 1.116 |

**Robustness** (Average error):

| Method | Main case | Less noise | More noise | No outliers | Big outliers | Neighbor outliers |
|---|---|---|---|---|---|---|
| Do nothing | 0.933 | 0.783 | 1.170 | 0.697 | 1.415 | 1.032 |
| **Huber (P3)** | **0.549** | **0.490** | 0.654 | 0.494 | **0.576** | **0.580** |
| Laplacian (λ = 0.5, huge δ) | 0.558 | 0.515 | **0.645** | **0.487** | 0.731 | 0.640 |

The Laplacian row uses λ = 0.5 and its numbers come from P2's run of the same simulator (`P2_Laplace_Guide.md`). Rerun the checks cell to refresh the notebook's own table. With λ = 0.3, the old baseline, it scored 0.575 / 0.511 / 0.689 / 0.473 / 0.804 / 0.665, which made it look worse than it is.

Huber is better in the main case, with less noise, and with big or neighbouring outliers. It is slightly worse than the tuned Laplacian with no outliers (0.494 vs 0.487) and with more noise (0.654 vs 0.645). Being suspicious costs a little when no sensor is broken, or when large honest noise looks like outliers.

**Health check:** all pass. One scoreboard row takes about 6 seconds.

**Inner loop:**
- On 300 simulated datasets, it always converged: 20.6 rounds on average and 43 at most, against a cap of 200.
- On the real readings, it converged in 15 rounds, and the objective never went up.
- On the real readings, Huber trusts **sensor 23** (weight 0.65) and **sensor 11** (weight 0.79) less.
