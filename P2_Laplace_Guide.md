# P2 Laplacian Method: Guide and Running Instructions

This file explains the P2 cells in `Student_Graph_Signal_Assignment_MSSV_MODULO.ipynb`: what the method is, what each cell does, how to run it, and how to retrain its one knob. The P2 cells come right after P1's "CHOOSING THE METHOD" cell in Section VII, before P3's cells.

## 1. The method

Laplacian smoothing (Tikhonov regularisation on the graph). It has a closed-form solution, so there is no inner loop.

**Model.** Minimize

$$J(x) = \tfrac12\|x-y\|^2 + \tfrac{\lambda}{2}\, x^\top L x
       = \tfrac12\sum_i (x_i-y_i)^2 + \tfrac{\lambda}{2}\sum_{(i,j)\in E} w_{ij}(x_i-x_j)^2,$$

where $L = D - W$ is the weighted graph Laplacian. Setting the gradient to zero gives

$$(I + \lambda L)\,\hat x = y,$$

which has exactly one solution, because $I + \lambda L$ is symmetric positive definite.

In words, each sensor is pulled toward its own reading and toward its neighbours, with edges of larger weight pulling harder. One way to picture it is a system of springs: a spring of stiffness 1 joins each $x_i$ to its reading $y_i$, a spring of stiffness $\lambda w_{ij}$ joins the two ends of each edge, and $\hat x$ is where the system comes to rest.

**The knob.**

| Knob | Code name | Meaning |
|---|---|---|
| λ | `_lambda` | How strongly connected sensors are pulled toward each other (smoothness). λ = 0 returns `y` unchanged; a very large λ returns the mean of `y` at every node. |

**Same λ scale as P3.** Multiplying both terms of $J$ by 2 gives $\|x-y\|^2 + \lambda x^\top L x$, the form used by P3. The factor ½ is on both terms, so λ means the same thing in P2 and P3, and the plain Laplacian inside P3 (huge δ) is exactly this method.

**Bayesian reading.** With Gaussian noise $\mathcal N(0,\sigma^2)$ and the prior $p(x)\propto\exp(-x^\top L x/2\tau^2)$, $\hat x$ is the posterior mode and mean, and $\lambda = \sigma^2/\tau^2$. More noise calls for a larger λ. A rougher true signal calls for a smaller one.

## 2. Serving vs training

| Cell | Role | Uses the real `y`? |
|---|---|---|
| **Serving** | `solve_laplacian(G, y, _lambda)`. This is the function that the simulator, the team's competition and the final submission call. It makes one linear solve per call, with no inverse and no loop. | Yes, when serving |
| **Training** | `p2_train(...)`, a coarse-to-fine search for `_lambda`, plus helpers for paired comparisons and rounding | No. Only the simulator's **tuning** seeds |
| **Run training** | Runs the search every time, because it takes about 5–10 s. It shows the stages and a plot, and checks that the result matches the saved knob. It changes the served knob only if `P2_APPLY_RESULT = True`. | No |
| **Checks** | Seven checks (detailed below) | No. Tuning seeds only |
| **Serving on real data** | Laplacian on the real readings: mean kept, largest corrections, SURE and GCV checks of λ without any truth, maps of `y` and `x_hat`, and all 32 estimates | Yes |

The Checks cell runs these seven checks:
1. The inner problem is solved exactly.
2. Why λ is not chosen by the smallest loss.
3. Error against λ for each signal family.
4. P1's health check.
5. Scoreboard.
6. Robustness table.
7. Spectral properties.

**What training minimizes.** The outer loop minimizes the **average RMSE against the known fake truth** on the tuning datasets. It does **not** minimize the loss $J$. For a fixed λ, $\min_x J$ grows with λ (its derivative in λ is $\tfrac12\hat x^\top L\hat x \ge 0$), so "smallest loss" would always pick λ = 0, which is "Do nothing". Check 2 prints this:

| λ | min J (loss) | RMSE vs truth |
|---|---|---|
| 0 | **0.000** | 0.935 |
| 0.1 | 5.990 | 0.703 |
| 0.5 | 15.136 | **0.561** |
| 3 | 29.460 | 0.806 |

(main case, 100 trials per family)

**How the outer loop searches:**
1. **Stage 0, coarse grid:** P1's λ list `[0.03, 0.1, 0.3, 1, 3, 10]`.
2. **Stages 1, 2, …, fine grids:** 5 points around the best λ, on a log scale, with the step halved each stage.
3. **Stop** when 2 stages in a row each improve the best Average by less than 0.001, or after 6 fine stages.
4. **Round:** take the roundest value (1, then 2 significant digits) that is tied with the raw best. Tied means its extra error is at most one paired standard error, or less than 0.001.

## 3. The saved knob ("checkpoint")

The trained knob is saved as a literal at the top of the **serving** cell:

```python
P2_TRAINED = {"_lambda": 0.5}     # trained on: tuning seeds, main case (mid noise, O1), 300 trials
```

`solve_laplacian(G, y)` with no knob given reads `P2_TRAINED` **every time it is called**. For the scoreboard or the competition, register the method as either of:

```python
"Laplacian (P2)": (solve_laplacian, {})
"Laplacian (P2)": (solve_laplacian, P2_TRAINED)
```

Simplicity number for the tie rule: **1** (the simplest method).

## 4. How to run

1. Run Sections III and IV, then every cell of Section VII from the top: P1's simulator, P1's "CHOOSING THE METHOD", then the P2 cells in order (P3's cells follow).
2. The P2 cells take about 15 seconds in total.
3. P2 builds $L = D - W$ with numpy only, so it does not need `scipy`. P3's cells do need it (`nx.laplacian_matrix`). To run the whole notebook on your own computer rather than in Colab, run `pip install scipy`.

## 5. How to retrain (for example when P1 changes the simulator)

1. Run everything down to the P2 cells, as in section 4.
2. In the **Run training** cell, choose `P2_SITUATIONS`. The options are:
   - `P2_DEFAULT_TRAINING_CASE`: the default, mid noise with O1. This is the team protocol: the report's Section 4.5 chooses each method's hyperparameters on the main case.
   - `P2_ALL_POSSIBLE_CASES`: all 12 cases, about 2 minutes. Built from P1's `SIGMA` and `OUTLIER_SCENARIOS`, so new cases are picked up automatically.
   - `list(SITUATIONS.values())`: the six situations of P1's robustness table.
3. Run the cell. If the result differs from `P2_TRAINED`, it prints one line. **Paste it over the old line** at the top of the serving cell and run the serving cell again.
   - `P2_APPLY_RESULT = True` applies the new value to the current session only.
4. The same search also runs outside the notebook:

```
python p2_laplacian_train.py                      # main case, 300 trials
python p2_laplacian_train.py --situations all     # all 12 cases
python p2_laplacian_train.py --figures            # also writes report/figures/p2_lambda_curve.pdf and p2_spectrum.pdf
```

The script reads the simulator and the checks from the notebook's own cells, so it always scores exactly like the notebook.

## 6. Current results (tuning seeds)

**Trained knob:** λ = 0.5, from the main case with 300 trials.

**Search stages:**

| Stage | Step factor | Best λ | Best Average | Gain |
|---|---|---|---|---|
| 0 (coarse) | – | 0.3 | 0.5751 | – |
| 1 | ×1.826 | 0.548 | 0.5593 | 0.0158 |
| 2 | ×1.351 | 0.548 | 0.5593 | 0.0000 |
| 3 | ×1.162 | 0.471 | 0.5582 | 0.0011 |
| 4 | ×1.078 | 0.471 | 0.5582 | 0.0000 |
| 5 | ×1.038 | 0.489 | 0.5582 | 0.0001 |

- The raw best is 0.489. **0.5** is tied with it (0.00006 worse), so it is used.
- The bottom of the curve is flat: anything from 0.45 to 0.55 scores 0.558–0.559.
- **λ = 0.3, the best value of the coarse grid, is clearly worse:** the paired gap is +0.0169 with a standard error of 0.0012, about 14 standard errors. The coarse grid jumps from 0.3 to 1 and misses the optimum.

**Scoreboard (main case):**

| Method | gradient | regions | event | Average |
|---|---|---|---|---|
| Do nothing | 0.933 | 0.935 | 0.931 | 0.933 |
| Laplacian λ = 0.3 | 0.520 | 0.630 | 0.575 | 0.575 |
| **Laplacian (P2), λ = 0.5** | **0.474** | 0.636 | **0.564** | **0.558** |

Raising λ from 0.3 to 0.5 helps `gradient` a lot and costs `regions` a little, because sharp borders get blurred more.

**Robustness (Average error):**

| Method | Main case | Less noise | More noise | No outliers | Big outliers | Neighbor outliers |
|---|---|---|---|---|---|---|
| Do nothing | 0.933 | 0.783 | 1.170 | 0.697 | 1.415 | 1.032 |
| **Laplacian (P2)** | 0.558 | 0.515 | 0.645 | 0.487 | 0.731 | 0.640 |

- "Failed in": none.
- For comparison, from the same simulator: Huber (P3) scores 0.549 / 0.490 / 0.654 / 0.494 / 0.576 / 0.580. P2 is better than P3 with more noise (0.645 vs 0.654) and without outliers (0.487 vs 0.494). It is clearly worse with big outliers (0.731 vs 0.576).

**Health check:** all pass. One scoreboard row takes about 0.1 s for 900 datasets.

**Spectral view, λ = 0.5:**
- Effective degrees of freedom $\mathrm{tr}(H)$ = 12.45 of 32.
- Filter gains of the 4 smoothest modes: 1, 0.923, 0.871, 0.818. Gain of the roughest mode: 0.194.
- Noise variance left per node: 0.097, against 0.49 without smoothing.
- An outlier of size 2 keeps 0.54–0.92 at its own node and spills up to 0.27 to another node. Outliers are diluted, not detected.

**On the real readings:**
- The mean is kept exactly: 21.5719 → 21.5719, because $L\mathbf 1 = 0$. The sd goes from 1.575 to 1.275.
- The largest corrections are at nodes 23 (−1.12), 11 (+0.96), 25 (−0.87), 18 (+0.82) and 7 (+0.80). Nodes 23 and 11 are also the two sensors that Huber (P3) trusts less.
- **SURE** (σ = 0.7) on the real readings picks λ ≈ 0.51, which agrees with the simulator.
- **GCV**, which needs no σ, picks λ ≈ 0.24, with an implied σ ≈ 0.56. The real readings may be less noisy than the simulator's main case assumes. This is a limitation to report, not a fault.

## 7. Notes for the team

- **For P3:** `P3_TRAINED_BASELINE_LAMBDA = 0.3` came from the coarse grid only. The plain Laplacian's best λ is 0.5. With λ = 0.5, the Laplacian scores 0.558 rather than 0.575 in the main case and 0.731 rather than 0.804 with big outliers. Huber still ranks first: the gap is 0.0093 with a standard error of 0.0013. But the "Laplacian" row of P3's robustness table understates the baseline.
- **Ranking today**, with P2 and P3 only: 1. Huber (P3), 2. Laplacian (P2). Laplacian is the fallback that `check_first_choice` tests if Huber fails hide-and-predict. In hide-and-predict, the median miss is 0.633 for Laplacian, 0.609 for Huber and 0.675 for the neighbor average.
- These cells do not write the submission CSV.
