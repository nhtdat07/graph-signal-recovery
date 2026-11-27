## Hand-off note for P2–P5: how to test your method

The simulator creates fake sensor data where the true answer is known, runs your method on it, and measures the **error**. **Smaller is better.**

### 1. Run these first

1. Put `public_cases.json` in the same folder as the notebook (in Colab, upload it).
2. Run **Section III**, **Section IV**, then every simulator code cell in **Section VII**, from top to bottom.
3. Section IV must print the data set `20260066`. If it prints something else, tell P1.

### 2. Write your method

```python
def solve_yourname(G, y, setting_one = 1.0, setting_two = 0.5):
    ...
    return x_hat
```

| Part | Meaning |
|---|---|
| `G` | The graph (networkx). Edge weights are called `"weight"`. The position of node `i` is `G.nodes[i]["pos"]`. |
| `y` | NumPy array of readings. `y[i]` belongs to node `i`. |
| settings | Your own knobs, each with a default value. For λ, write `_lambda` (`lambda` is a reserved word in Python). |
| `x_hat` | Your answer. |

**Five rules**

1. Do not rename or reorder `G` and `y` in your function signature, and do not modify `G`.
2. Return **one finite number for each node**, in the same order as `y`.
3. When your method function receives the same `G`, `y` and settings, it must return the same `x_hat` every time. So do not use random numbers **inside your method function** (for example, no random starting guess). Keep the function fast, because it runs 900 times for each row of the results table.
4. In your function signature, write each setting by its name, and do **not** add `**params`.
5. Start every name you create **outside** a function with your own prefix, for example `p3_table`, so you do not overwrite the simulator's names.

**Example for rule 4** (illustration only)

```python
def solve_good(G, y, mix = 0.5):              # each setting is written by name
    ...

def solve_risky(G, y, mix = 0.5, **params):   # avoid this
    ...

solve_good(G, y, mixx = 0.9)    # misspelled "mix": Python stops with an error
solve_risky(G, y, mixx = 0.9)   # misspelled "mix": no error, and mix silently stays 0.5
```

Put your code in your own new cells, after the simulator cells in **Section VII**.

### 3. Try the example

**Tip:** copy the code from `P2-P5_Handoff_Note.md`, because copying from a PDF can lose the indentation.

This very simple method is for practice only. It mixes each reading with the average of its neighbours. Copy it into a new cell and run it.

```python
def solve_example_blend(G, y, mix = 0.5):
    weights = nx.to_numpy_array(G, nodelist = range(len(y)), weight = "weight")
    neighbor_average = weights @ y / weights.sum(axis = 1)
    return (1 - mix) * y + mix * neighbor_average


example_methods = {
    "Do nothing": (solve_nothing, {}),
    "Blend 0.25": (solve_example_blend, {"mix": 0.25}),
    "Blend 0.5": (solve_example_blend, {"mix": 0.5}),
    "Blend 0.75": (solve_example_blend, {"mix": 0.75}),
}
display(make_scoreboard(example_methods))
```

Each line reads: `"name shown in the table": (your function, {your settings})`.

You should see about these numbers (a difference of up to 0.03 is fine):

| Method | gradient | regions | event | Average |
|---|---|---|---|---|
| Do nothing | 0.93 | 0.93 | 0.93 | 0.93 |
| Blend 0.25 | 0.71 | 0.73 | 0.72 | 0.72 |
| Blend 0.5 | 0.53 | 0.62 | 0.57 | 0.58 |
| Blend 0.75 | 0.46 | 0.67 | 0.56 | 0.56 |

Your method should aim for an average below about **0.56**.

### 4. Test your own method

Copy each step into a new cell. Replace `solve_yourname` with the name of your function, and `_lambda` with the name of your setting.

**Step 1: Does it run?** This is a short test with only 20 trials.

```python
p3_test = {"My method": (solve_yourname, {"_lambda": 1})}
display(make_scoreboard(p3_test, trial_count = 20))
```

If a table appears with no error, go to Step 2.

**Step 2: Which value works best?**

```python
p3_tries = {}
for p3_value in [0.03, 0.1, 0.3, 1, 3, 10]:
    p3_tries[f"lambda = {p3_value}"] = (solve_yourname, {"_lambda": p3_value})
display(make_scoreboard(p3_tries))
```

- Find the row with the **smallest `Average`**. That is your best value.
- If it is the first or last value in the list, add more values beyond it and run again.
- For λ, please start with this list, so that we can compare our results.

**Step 3: Is it still good in other situations?** Put your best value in place of `0.3`.

```python
p3_best = {
    "Do nothing": (solve_nothing, {}),
    "My best": (solve_yourname, {"_lambda": 0.3}),
}

for p3_noise in ["low", "mid", "high"]:
    print("Noise:", p3_noise)
    display(make_scoreboard(p3_best, noise_level = p3_noise))

for p3_outliers in ["O0", "O1", "O2", "O3"]:
    print("Outliers:", p3_outliers)
    display(make_scoreboard(p3_best, scenario = p3_outliers))
```

Your method should usually do better than "Do nothing". If it is very bad in one situation, try your second-best value.

**How to read the tables**

| Name | Meaning |
|---|---|
| `gradient` | The true values form a smooth slope |
| `regions` | The true values form two areas with a sharp border |
| `event` | A smooth slope with one small unusual patch |
| `low`, `mid`, `high` | How noisy the readings are |
| `O0` | No outliers |
| `O1` | 3 small outliers |
| `O2` | 3 big outliers |
| `O3` | 2 outliers next to each other |

If you do not choose, the table uses `mid` noise and `O1` outliers.

**Remember**

- Choose **one** value for all three columns together, not a different value for each.
- If your method is slow (for example with `cvxpy`), add `trial_count = 100` in Steps 2 and 3.
- Do not change `seed_set`.

### 5. Send to P1

- [ ] Your method in its own code cell
- [ ] Your chosen settings as a dictionary, for example `{"_lambda": 0.3}`
- [ ] Your tables from Steps 2 and 3
- [ ] Two or three sentences explaining how your method works
- [ ] The names of any extra libraries you used

**Deadline:** _to be agreed by the team_

### 6. If something goes wrong

| What you see | Likely cause |
|---|---|
| `A method must return one finite number per node` | Your answer has the wrong length, or contains `nan` or infinity |
| `NameError: name 'make_scoreboard' is not defined` | The simulator cells were not run |
| `TypeError: ... unexpected keyword argument` | A setting name in the dictionary does not match your function |
| Different settings give identical rows | Your function does not use the setting |

If anything is unclear, ask P1.
