# Feedback on Point 3: Basic methods (KNN and Trees)

**What I checked:** the current working copy of `Assignment 1.ipynb`, from the heading "## 3. Basic methods: KNN and Trees" up to "## 4. Advanced methods". I compared it against Section 3 of `P1_assignment_BDI_2026_vfinal5.pdf`.

**How I checked it:** I did not run any code. Every number below comes from the outputs saved in the notebook. To check your interpretation of the shallow tree, I opened the tree plot saved in the notebook.

**How to use this document:** each item says where the change goes (the cell is identified by its first words), what the problem is, and gives replacement text or code that you can paste. Markdown replacements are inside `markdown` blocks so that you can copy the raw text. Changes to text don't need a re-run. Changes to code only take effect after you re-run the notebook (see item 17).

---

## Summary

### Does Point 3 cover what the assignment asks for?

| Assignment step | Status |
|---|---|
| 3.1 Shallow tree for interpretability | Done, but the written interpretation contradicts the plotted tree (item 2) |
| 3.2 Default KNN and Tree, plus a dummy model | Done, but the numbers in the text don't match the table (item 4) |
| 3.3 HPO with Random/Grid Search, Optuna and Successive Halving, for both methods | Done |
| 3.4 Summary, conclusions based on inner evaluation **and execution time**, choice of HPO method | Partly done: wrong numbers, almost no use of execution time, no comparison of default vs. tuned models (item 16) |

### Items by priority

| # | Where | Issue | Priority |
|---|---|---|---|
| 2 | Markdown after the shallow tree plot | Interpretation contradicts the tree (the age rule is reversed, the strongest rule is missing) | **Must fix** |
| 4 | Markdown after the default models table | Numbers don't match the table; the time comparison is misleading | **Must fix** |
| 15 | Results cell (`### Printing results of HPO/CASH`) | Best alternative is hard-coded as "Random Search Tree", but Optuna Tree has the higher inner accuracy | **Must fix** |
| 16 | Final conclusions markdown | Wrong numbers; times barely used; no default vs. HPO comparison | **Must fix** |
| 9 | HPO intro, "Parameter grids" bullet | "We asked Claude" is not a justification of the ranges; the claim about the full feature set is wrong | Should fix |
| 11 | HPO intro, "Optuna" bullet | Parallel Optuna (`n_jobs=-1`) is not fully reproducible, which is a stated requirement | Should fix |
| 1, 5–8, 10, 12–14 | Various | Headings, wording, typos, warnings, a redundant line | Low |
| 3 | Shallow tree code cell | Optional: report the shallow tree's inner accuracy | Optional |
| 17 | Whole of Point 3 | Final check of the numbers after the last run | Process |

### Already working well (keep as is)

- All preprocessing is done inside pipelines, including feature selection, so nothing leaks from the validation folds.
- Random Search uses multi-metric scoring with `refit="Accuracy"`, so you get F1 at no extra cost.
- You split the budget so that each method gets roughly the same time, and you explain the reasoning.
- Seeds are set everywhere they are needed.

---

## Items, in notebook order

### 1. Section headings: number them 3.1–3.4 *(Low)*

**Where:** the markdown cell that starts "## 3. Basic methods: KNN and Trees".

**Problem:** the subsections are numbered "### 1.", "### 2." and "### 3.", which restarts the numbering. Section 4 uses "### 4.1". Step 4 of the assignment (summary and choice of HPO method) has no heading, so a grader may not find it. Items 2, 6 and 16 already use the new headings 3.2, 3.3 and 3.4.

**Fix:** replace the cell with:

```markdown
## 3. Basic methods: KNN and Trees
### 3.1 Shallow trees
To get a first understanding of the problem and of which predictors are most relevant, we first fit a shallow, interpretable tree (maximum depth 3) on the training partition.
```

---

### 2. Shallow tree interpretation contradicts the plotted tree *(Must fix)*

**Where:** the markdown cell that starts "From the previous tree we can extract the following conclusions".

**Problems** (checked against the saved plot):

- **Conclusion 3 is reversed.** Customers with at most 5 calls who are **24 or younger** are classified as *Cancelled* (64% cancel). Those of them with `Discount_Usage_Rate <= 30.05` practically all cancelled. The safe group is the customers aged **25 or over**.
- **Conclusion 2 skips a split.** The `Cart_Drop_Rate` split (≤ 71.75) comes after the age split (age > 24.5), not directly after "few calls".
- **The right branch (6 or more calls) is not discussed.** `Lifetime_Value > 1872.8` gives a node with 14% of the customers that are practically all *Cancelled*. This is the purest and clearest rule in the tree.
- The text doesn't relate the tree to the EDA. The tree confirms what the EDA found about `Customer_Service_Calls` and `Cart_Drop_Rate`. `Age` and `Lifetime_Value` looked weak in the boxplots, but they matter when combined with the number of calls.
- Typo: "the time the spent select items".

**Fix:** replace the whole cell, including the 3.2 heading at the end, with:

```markdown
From the shallow tree we can extract the following conclusions (percentages are shares of the training customers):

1. **Customer service calls is the most informative variable** (it is the root split). Customers with 6 or more calls (57% of the sample) cancel in 64% of the cases, compared to 31% for those with 5 or fewer calls. This makes sense: many calls suggest many problems with the service, or a poor customer service experience.

2. **Among customers with 6 or more calls, a high lifetime value means cancellation.** Those with a *Lifetime_Value* above ~1,873 (14% of the sample) practically all cancelled; this is the purest node of the tree. For the rest of the customers with many calls, the cart drop rate decides: above ~69% the cancellation rate rises to 76%, and below it falls to 32%.

3. **Among customers with 5 or fewer calls, young customers are at risk.** Customers aged 24 or younger cancel in 64% of the cases, and those of them who also use few discounts (in 30% or less of their transactions) practically all cancelled.

4. **The safest group** are customers with 5 or fewer calls, aged 25 or over and with a cart drop rate of at most ~72%: they are 30% of the sample and only 16% of them cancel. Above that cart drop rate, the cancellation rate rises to 62%. Dropped carts are a reasonable sign of a bad buying experience: the customer has probably run into some problem and has wasted the time they spent selecting items.

These results are consistent with the bivariate analysis, where *Customer_Service_Calls* and *Cart_Drop_Rate* already stood out as strong predictors. On the other hand, *Age* and *Lifetime_Value* looked like weak predictors in the boxplots, but the tree shows that they matter in combination with the number of calls, an interaction that the bivariate analysis could not reveal. With only 8 leaves, this tree already classifies about 80% of the training customers correctly. Note that the last split (*Lifetime_Value* ≤ 1879.54) does not change the prediction: both of its leaves predict "Cancelled".

### 3.2 Dummy and default models

The next step in our analysis is to compare the default KNN and Decision Tree with each other and with a dummy model.
```

> The "about 80%" is the weighted accuracy of the leaves on the training data, which I calculated from the proportions shown in the plot. To report a cross-validated figure instead, see item 3.

---

### 3. Report the shallow tree's inner accuracy *(Optional)*

**Where:** the end of the code cell that starts "# Preprocessing for trees", after `plt.show()`.

**Why:** one extra line tells you how much a 3-level tree already captures. You can also compare it with the default tree in 3.2.

**Fix:** add the following lines:

```python
# Inner evaluation of the shallow tree, to see how much a 3-level tree already captures
print(f"Shallow tree inner accuracy: {cross_val_score(shallow_tree, X_train, y_train, cv=inner, scoring='accuracy').mean():.4f}")
```

If you add it, replace the sentence "With only 8 leaves, this tree already classifies about 80% of the training customers correctly." in item 2 with the sentence below. Only add the last clause if the value is close to the default tree's 0.7981:

```markdown
With only 8 leaves, this tree reaches an inner accuracy of 0.XXXX, similar to the fully grown default tree of Section 3.2, which suggests that the default tree overfits.
```

---

### 4. Default models conclusions: wrong numbers and a misleading time comparison *(Must fix)*

**Where:** the first two paragraphs of the markdown cell after the default models table. They start "In the previous table we see…" and end "…the Decision Tree seems to be the better choice."

**Problems:**

- The text says "0.7363 vs 0.7920", but the table shows **0.7304 vs 0.7981**. These numbers seem to be left over from an earlier run.
- "The default KNN model is faster to compute" is misleading. Fitting a KNN essentially just stores the training data. Its real cost is at prediction time.
- Readers aren't told that the time column means a single fit here, while for the HPO methods it means the whole search.
- The text doesn't say why the default models underperform. Saying it would motivate the HPO.
- Typo: "simliar".

**Fix:** replace those two paragraphs with:

```markdown
The table shows that both default models clearly outperform the dummy classifier, whose inner accuracy (0.4985) is the 50% expected from random guessing in a balanced problem. This was expected, but it confirms that the models are learning from the data. The default Decision Tree is the better of the two, both in accuracy (0.7981 vs 0.7304) and in F1 (0.7979 vs 0.7137).

The default KNN has a shorter fit time than the default tree (0.06 s vs 0.31 s), but this is misleading: fitting a KNN essentially just stores the training data, and its real cost appears at prediction time, when the distances to all the training instances must be computed. Note also that, for these three models, the time column measures a single fit on the training partition, while for the HPO methods below it measures the whole search.

Both default models leave room for improvement. The default tree has no depth limit, so it grows until its leaves are pure and probably overfits, while the default KNN uses only 5 neighbours on all 76 columns after encoding, most of which are one-hot columns of little relevance. Based on the default results the Decision Tree seems the better choice, but we need hyper-parameter tuning before drawing any conclusion.
```

> **Where 76 comes from:** 20 numerical columns, plus the one-hot columns: Gender 3 + "Missing" = 4, Signup_Quarter 4, Country 8 and City 40, so 56 in total. This is also why `max_features` stops at 75 (see item 9).

---

### 5. Default models code: wrong comment, and an optional simplification *(Low)*

**Where:** the code cell that starts "## Preprocessing for KNN".

**a) Wrong comment.** The KNN line says "Tree with default parameters". Replace it with:

```python
    ("KNN", KNeighborsClassifier()) # KNN with default parameters
```

**b) Optional: call `cross_validate` once instead of `cross_val_score` twice.** The current loop runs the 5-fold cross-validation twice, once for accuracy and once for F1. `cross_validate` computes both metrics in a single pass. The results are identical, because the folds and seeds are the same, and it takes half the time.

First, add `cross_validate` to the import line in the libraries cell:

```python
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score, cross_validate, KFold, HalvingRandomSearchCV
```

Then replace the loop with:

```python
for name, model in models.items():
    start_time = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start_time
    scores = cross_validate(model, X_train, y_train, cv=inner, scoring=["accuracy", "f1"])
    metrics[name] = {"Inner Accuracy": scores["test_accuracy"].mean(),
                     "Inner F1": scores["test_f1"].mean(),
                     "Time (s)": elapsed}
```

---

### 6. HPO heading and introduction *(Low)*

**Where:** in the same markdown cell as item 4, the heading "### 3. Hyperparameter tuning for Decision Trees and KNN" and the paragraph below it, down to "Some comments regarding the procedure we have chosen to follow for HPO:".

**Problems:** the heading numbering (item 1); typo "Succesive"; some awkward wording.

**Fix:** replace them with:

```markdown
### 3.3 Hyper-parameter tuning for Decision Trees and KNN
We will now conduct hyper-parameter optimization (HPO) on both methods to improve their performance, using Random Search, Optuna and Successive Halving. We will also conduct CASH, to determine not only which combination of hyper-parameters is best for each method (Tree or KNN), but also which of the two methods is best for our problem.

Some comments on the procedure we have followed:
```

---

### 7. "Feature selection" bullet *(Low)*

**Where:** the first bullet of the HPO introduction.

**Problems:** typos ("algorithims", "categorcial", "aproach"). The cause is stated loosely: it isn't the number of categorical *variables* (there are only 4) but the number of one-hot *columns* they create. The bullet also misses a strong point: because the selection is inside the pipeline, there is no leakage.

**Fix:** replace the bullet with:

```markdown
- **Feature selection**: our first attempts at HPO gave KNN models that performed poorly compared to the decision trees. We found that the cause was the large number of one-hot encoded columns (56 of the 76 columns after encoding, 40 of them from *City*), which KNN handled badly and slowly. In the EDA we had seen that the categorical predictors were probably not very relevant, so we added a feature selection step and let the HPO methods decide how many features to keep. This gave better results, particularly for KNN. To select the features, a depth-8 tree is fitted and the features are ranked by their importance in this tree; `max_features`, the number of top-ranked features that are kept, is tuned by HPO. Since this step is inside the pipeline, it is fitted again within each cross-validation fold, so the selection never sees the validation data.
```

---

### 8. "Decision Trees parameters" and "KNN parameters" bullets *(Low)*

**Where:** the second and third bullets of the HPO introduction.

**Problems:** typo "euclidian"; the text doesn't say what `p` and `weights` do.

**Fix:** replace the two bullets with:

```markdown
- **Decision Tree hyper-parameters**: we optimize the usual `max_depth` and `min_samples_split`, which control the size of the tree and therefore how much it overfits. The results were good, so we did not add more hyper-parameters.

- **KNN hyper-parameters**: on top of the usual `n_neighbors`, we also optimize `weights` (whether closer neighbours get more weight in the vote) and `p`, the exponent of the Minkowski distance (1 = Manhattan, 2 = Euclidean). Since many of our columns are binary one-hot variables, the default Euclidean distance might not be the best choice.
```

---

### 9. "Parameter grids" bullet: justify the ranges *(Should fix)*

**Where:** the fourth bullet of the HPO introduction.

**Problems:**

- "We asked Claude for an appropriate search space" is not a justification. The assignment says you are graded on "the soundness of your justifications for design choices", so justify the ranges themselves. The AI usage belongs in the separate AI Usage Statement that the assignment requires. A short pointer to it is fine.
- The claim "we made the grid big enough to allow the methods to use the full dataset" is not quite right. `randint(5, 76)` and `IntDist(5, 75)` go up to **75**, and there are **76** columns after encoding. I suggest fixing the text, not the code: changing the code would mean re-running all the HPO, and the best values found (7 to 14 features) are far from the limit anyway.
- It's worth saying that none of the best values found is at the edge of its range. This is the standard check that a range was wide enough.

**Fix:** replace the bullet with:

```markdown
- **Search ranges**: `max_depth` goes from 2 (a very shallow tree) to 20 (a deep tree); `min_samples_split` goes from the default value, 2, up to 200 (about 1.4% of the training set), acting as a regularization parameter; `n_neighbors` goes from 1 to 100, close to the square root of the training set size (√14,168 ≈ 119), a common rule of thumb for *k*; and `max_features` goes from 5 to 75, i.e. practically all of the 76 columns after encoding. These ranges started from a suggestion by Claude (see our AI usage statement), and we checked afterwards that none of the best values found lies at the edge of its range.
```

---

### 10. "Random Search" bullet *(Low)*

**Where:** the fifth bullet of the HPO introduction.

**Problems:** a garbled sentence ("to Trees that to KNN because, in order to dedicate…"). The reason for choosing Random Search over Grid Search could be more concrete.

**Fix:** replace the bullet with:

```markdown
- **Random Search** was chosen over Grid Search because, for the same number of evaluations, it tries many more different values of each hyper-parameter, and it usually reaches similar results at a much lower computational cost. We gave each method a different number of iterations (`n_iter`): 250 for the Tree and 125 for KNN, because each KNN evaluation is slower. This way both methods get roughly the same computation time, and we can compare which one performs better with the same resources.
```

---

### 11. "Optuna" bullet: reproducibility of parallel Optuna *(Should fix)*

**Where:** the sixth bullet of the HPO introduction. The related code is in the cell that starts "### Optuna".

**Problem:** the assignment requires reproducible results. `OptunaSearchCV(..., n_jobs=-1)` runs several trials in parallel threads. Optuna's documentation (FAQ, "How can I obtain reproducible optimization results?") warns that parallel optimization is not deterministic, even with a fixed seed. The bullet currently says the number of trials was chosen "to ensure reproducibility", which this undermines.

**Recommended fix (no re-run needed):** keep `n_jobs=-1`, so that Optuna's times stay comparable with Random Search, which also runs in parallel. Say so explicitly by replacing the bullet with:

```markdown
- **Optuna** can be stopped either by a time limit (`timeout`) or by a maximum number of trials. We use a number of trials, because a time limit would make the results depend on the speed of the computer. Since we observed that Optuna is slower per trial, we gave it half the number of trials of Random Search, so that both get roughly the same time. Note that Optuna runs its trials in parallel here (`n_jobs=-1`), to make its times comparable with Random Search; Optuna's documentation warns that parallel optimization is not fully reproducible, even with a fixed seed, so re-running these cells may give slightly different values.
```

**Alternative (fully reproducible, but needs a re-run):** in the `OptunaSearchCV` call, replace `n_jobs=-1, verbose=0,` with:

```python
        n_jobs=1, verbose=0,   # sequential trials: parallel Optuna trials are not reproducible
```

Optuna will then be noticeably slower than now. Its times in the text would need updating, and the time comparison with Random Search would no longer be like-for-like, so I recommend the first option. (`rf_optuna` in Section 4 doesn't set `n_jobs`, so it already runs sequentially and is not affected.)

---

### 12. "Successive Halving" bullet *(Low)*

**Where:** the last bullet of the HPO introduction.

**Problems:** typos ("Succesive", "chose" instead of "choose"). The bullet doesn't explain `factor=2`, which differs from the default of 3.

**Fix:** replace the bullet with:

```markdown
- **Successive Halving** can be applied to Grid Search or to Random Search; for consistency with our previous choice we use the latter (`HalvingRandomSearchCV`). It starts with the same number of candidates as Random Search and, with `factor=2`, keeps the best half of the candidates in each round while doubling the number of training instances used. `min_resources="exhaust"` sets the starting number of instances so that the last round uses the whole training set. We expect this method to give results close to those of Random Search in a fraction of the time.
```

---

### 13. Typos in code comments, and a redundant line *(Low)*

Changing only comments doesn't change any result. Replace each line on the left with the one on the right:

| Cell | Current line | Corrected line |
|---|---|---|
| `# Preprocessing for trees` | `# Missing categorical values imputes as the constant value "Missing"` | `# Missing categorical values imputed as the constant value "Missing"` |
| `### Iteration budgets.` | `# This requires adding one step to the pipelinest` | `# This requires adding one step to the pipelines` |
| `### Optuna` | `optuna.logging.disable_default_handler() # Hide trial ouputs` | `optuna.logging.disable_default_handler() # Hide trial outputs` |
| `### Sucessive Halving` | `### Sucessive Halving` | `### Successive Halving` |

In the `### Iteration budgets.` cell, delete the redundant line below. The next line reassigns `param_grids` anyway:

```python
param_grids = {}
```

---

### 14. Hide Optuna's `ExperimentalWarning` *(Low)*

**Where:** the libraries cell, next to the existing `warnings.filterwarnings(...)` line.

**Problem:** every `OptunaSearchCV` call prints an `ExperimentalWarning` (two in Point 3, one more in Section 4). The warning clutters the report. It also prints a teammate's local file path (`C:\Users\alfre\AppData\...`) into the saved output.

**Fix:** add this line after the existing filter:

```python
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning) # Omit OptunaSearchCV "experimental" warnings
```

The warnings disappear from the outputs at the next top-to-bottom run.

---

### 15. Best alternative is hard-coded, and it's the wrong one *(Must fix)*

**Where:** the code cell that starts "### Printing results of HPO/CASH", under `### Overall best alternative according to the inner evaluation`.

**Problem:** `best_name = "Random Search Tree"` is written by hand, but the table shows that **Optuna Tree** has the higher inner accuracy (0.8504 vs 0.8498). The cell's own heading says the best alternative is selected "according to the inner evaluation", so the code should compute it.

**Fix:** replace these lines:

```python
results = pd.DataFrame(metrics).T.apply(pd.to_numeric, errors="coerce")
best_name = "Random Search Tree"
```

with:

```python
results = pd.DataFrame(metrics).T.apply(pd.to_numeric, errors="coerce")
best_name = results["Inner Accuracy"].idxmax()   # chosen from the inner evaluation, not hard-coded
```

> If you re-run only this cell in a kernel where Section 4 has already run, `metrics` also contains the Random Forest results, and the cell will pick "Optuna RF". In a normal top-to-bottom run it picks among the Point 3 models only.

---

### 16. Final conclusions: correct the numbers and base them on time too *(Must fix)*

**Where:** the markdown cell that starts "After conducting HPO, both methods reach inner accuracies of around 0.84–0.85."

**Problems:**

- **Wrong numbers:** "Random Search and Optuna (0.8494)": no model has 0.8494. Random Search Tree has 0.8498 and Optuna Tree 0.8504. "KNN (0.8476 vs 0.8484)": Optuna KNN is **0.8470**. "Reached the same best accuracy": Optuna is actually slightly higher.
- **Execution time is barely used.** The assignment asks for conclusions "based mainly on inner evaluation and execution time". The text only gives times implicitly, for Halving.
- **No comparison of default vs. tuned models.** This is the most visible result of Point 3: +5 points for the Tree and +12 points for KNN. The consistent best hyper-parameters (all KNN models choose `p=1`, distance weighting and a large *k*; all models keep only a few features) are also not discussed.
- "Clearly within the margin of error" is asserted without a number. It's easy to give one: about ±0.006 for roughly 14,000 cross-validated predictions.
- **Inconsistency:** the text first says all methods are equivalent, then uses Halving's lower accuracy as an argument against it. The fixed version handles this by saying Halving's gap is "at the limit of the margin".
- **Halving's evaluations:** "it stops some of its evaluations in the middle of execution" is inaccurate. Halving evaluates many candidates on *small subsets* of the data and discards the worst ones.
- **The log-scale argument doesn't hold.** Random Search can also sample on a log scale (`scipy.stats.loguniform`). The real advantage of Optuna is that it learns from previous trials.
- There is no explicit statement of which basic method is best (CASH).
- "Going forwards" should be "going forward".

**Fix:** replace the whole cell with:

```markdown
### 3.4 Summary of results and choice of HPO method

**HPO vs. default models.** HPO clearly pays off for both methods. The Decision Tree goes from an inner accuracy of 0.7981 with default hyper-parameters to 0.8504 (Optuna), about 5 points more, and KNN from 0.7304 to 0.8484 (Random Search), almost 12 points more. The best hyper-parameters are very consistent across the three HPO methods:

- All tuned models keep only a few features (7 to 14 out of 76), so adding feature selection was worthwhile.
- The tuned trees limit their depth (6 to 10) and need 23 to 31 instances to split a node, which avoids the overfitting of the default tree.
- All tuned KNN models use many neighbours (53 to 75), distance weighting and the Manhattan distance (`p=1`).

None of the numerical values found lies at the edge of its search range, which suggests the ranges were wide enough.

**Best basic method (CASH).** After HPO, both methods reach inner accuracies of 0.84–0.85. The best alternative is the Decision Tree tuned with Optuna (0.8504), closely followed by the Decision Tree with Random Search (0.8498) and KNN with Random Search (0.8484). With about 14,000 training instances evaluated in cross-validation, the 95% margin of error of an accuracy around 0.85 is roughly ±0.006 (1.96·√(0.85·0.15/14,168)), so these differences are not significant. Successive Halving is about one point lower (0.8406 and 0.8430), which is at the limit of that margin. F1 follows the same pattern as accuracy. Since the Tree is as accurate as KNN, much faster at prediction time and easier to interpret, we keep the tuned Decision Tree as our best basic model.

**Choice of HPO method.** Since accuracy hardly separates the HPO methods, we base our choice on execution time and on the needs of the next section:

- **Random Search** took 42.6 s for the Tree (250 evaluations) and 57.9 s for KNN (125 evaluations).
- **Optuna** obtained a slightly higher accuracy for the Tree (0.8504 vs 0.8498) and a very similar one for KNN (0.8470 vs 0.8484) with half the evaluations (125 and 62), in a similar or shorter time (39.6 s and 44.2 s). Each Optuna trial is slower than a Random Search evaluation, but it needs fewer of them, because it uses the results of previous trials to focus on the most promising regions of the search space instead of sampling at random.
- **Successive Halving** was the fastest (24.9 s and 18.1 s, 42% and 69% less than Random Search), but it obtained the lowest accuracies. Its number of evaluations (500 and 250) is not comparable with the other methods, because most of them use only a small part of the training set: the first round uses only 110 instances for the Tree and 221 for KNN. Such small subsets may wrongly discard models that need more data to show their real performance, as is the case for the ensembles of the next section.

The advanced methods of Section 4 are much more expensive to train, so finding good hyper-parameters with few evaluations becomes the most important property. They also have more hyper-parameters, some of them continuous (such as the learning rate). Random Search can sample these too, but it does not learn from previous trials, so it needs more and more evaluations as the search space grows. Therefore, from now on we will use **Optuna** for hyper-parameter optimization and CASH.
```

---

### 17. After your final run, check every number in the text *(Process)*

The mismatches in items 4 and 16 show that the text was written for an earlier run. After your final top-to-bottom run:

1. Compare every number quoted in the Point 3 markdown cells with the tables printed by the code. This matters most for Optuna: with `n_jobs=-1` its results can change slightly from one run to the next (item 11).
2. Check that the results cell (item 15) now prints "Optuna Tree" as the best method. If the numbers have changed, make sure the text in item 16 still names the same winner.
3. Check that no `ExperimentalWarning` output is left (item 14).
