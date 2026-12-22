# Review of `Assignment 1 with feat_sel.ipynb`

Reviewed on 2026-12-22 against the notebook's saved outputs and the brief (`P1_assignment_BDI_2026_vfinal5.pdf`). The notebook was not modified.

**Locating findings:** each item gives the section and the cell index. Cell indices count from 0 and include markdown cells (cell 0 is the imports cell, cell 1 is "## 1. Simplified EDA").

**Before fixing any numbers in the text:** most of the mismatches in Part B come from the notebook having been run in several sessions and partly out of order (see B1). Do a **Restart Kernel → Run All** first, then update the text against the new outputs.

---

## A. Methodological errors

Ordered from most to least serious.

### A1. ECE function is broken: the reported ECE is not ECE (§6, cell 62)
`np.linspace(0,1,n_bins + 1)[-1:1]` is an **empty array** (I checked: the slice `[-1:1]` of an 11-element array is `[]`). As a result, `np.digitize` puts every prediction in bin 0, and the function returns `|mean(y_true) − mean(y_prob)|`, which only measures overall bias, not calibration across bins. The values 0.0234 and 0.0017, and every conclusion drawn from them in cell 63, are therefore invalid.
**Fix:** use the interior edges: `np.digitize(y_probs, np.linspace(0, 1, n_bins + 1)[1:-1])`. This gives bin ids 0–9, and p = 1.0 falls in bin 9. Then rerun and rewrite cell 63.

### A2. `subsample` is tuned but has no effect in LightGBM (§4.2, cell 48)
The grid's own comment says `LGBM__subsample` "needs subsample_freq=1 on the estimator", but neither `LGBMClassifier` sets `subsample_freq`. Its default is 0, which turns bagging off, so Optuna spends trials on a hyper-parameter that changes nothing.
**Fix:** use `LGBMClassifier(..., subsample_freq=1)` in `lightgbm_sel`, or drop `LGBM__subsample` from the grid.

### A3. The "best method" of §3 is hard-coded and contradicts the table (§3.4, cell 39)
`best_name = "Random Search Tree"` is fixed in the code, but the table above it shows Optuna Tree with a higher inner accuracy (0.8504 vs 0.8498). The text in cell 40 also says Optuna Tree is best.
**Fix:** `best_name = results.drop(index=["Dummy"]).loc[lambda d: d.index.str.contains("Tree|KNN")]["Inner Accuracy"].idxmax()`, or simply `results["Inner Accuracy"].idxmax()` at this point of the notebook.

### A4. Optuna with `n_jobs=-1` is not reproducible (§3.3, cell 37)
With parallel trials, TPE's suggestions depend on the order in which trials finish, so a fixed `random_state` does not make the result reproducible. The brief requires reproducibility (General considerations, point 1). There is evidence of run-to-run drift elsewhere too: the Optuna LightGBM search gave inner accuracy 0.8888 in one run (cells 50–51) and 0.8893 in another (cell 48). LightGBM with `n_jobs=-1` can also vary slightly unless `deterministic=True` is set.
**Fix:** set `n_jobs=1` on `OptunaSearchCV` and parallelise inside the estimator instead, or keep `n_jobs=-1` and state that results may vary slightly. Consider `LGBMClassifier(deterministic=True, force_row_wise=True)`.

### A5. The saved model does not include the data-cleaning step (§5.2, cells 16, 59–60)
`clean_invalid` (invalid values → NaN, drop `Customer_ID`) runs outside the pipeline. The `.joblib` file therefore expects pre-cleaned data. If it gets raw data, `Customer_ID` is passed through by `remainder="passthrough"` and the model breaks, and the invalid ages and purchase counts are not cleaned. The brief asks for "the entire pipeline, with preprocessing included".
**Fix:** add `("Clean", FunctionTransformer(clean_invalid))` as the first step of the pipelines, or at least of the final one.

### A6. Missing requirement: post-hoc "more data" analysis (brief §5c)
The brief asks for a post-hoc analysis of whether the best model would benefit from more data. The notebook has none.
**Fix:** add a learning curve for the final pipeline (`sklearn.model_selection.learning_curve` with `cv=inner`, `train_sizes=np.linspace(0.1, 1, 8)`), plot train and validation accuracy, and discuss whether the validation curve has plateaued.

### A7. Competition CSV does not match the requested format (§5.2, cell 60)
The brief says: "One prediction (values 0 or 1) per line, without header/index." The saved `predictions_competition.csv` has a header and a `Customer_ID` column (3,632 lines in total).
**Fix:** `pd.Series(y_pred).to_csv("predictions_competition.csv", index=False, header=False)`. If you want to keep the ID version, save it under a different filename.

### A8. Missing requirement: group members' names (brief, "What to hand in")
The notebook starts directly with the imports cell. Add a title cell with the group members' names.

### A9. Final model re-runs HPO on the full data instead of refitting the selected model (§5.2, cell 59)
Fitting a fresh `OptunaSearchCV` on `X, y` can pick different hyper-parameters from the ones that were evaluated. The CI quoted in cell 58 then belongs to a different model. This is defensible (you re-apply the whole method), but the text says "train the model on the whole dataset", which suggests a simple refit. The final fit time is also computed (`elapsed`) but never printed, and the brief asks for training time for every fit.
**Fix:** either `final_model = clone(lightgbm_optuna.best_estimator_).fit(X, y)`, or keep the re-search and say so explicitly. In both cases, print `elapsed`.

### A10. Conceptual error in the Random Forest description (§4.1, cell 43)
"a concrete group of attributes from all features **for each tree**": Random Forest draws a random subset of features **at each split (node)**, not once per tree.
**Fix:** "...and, at each split, only a random subset of the features is considered."

### A11. LightGBM text lists 4 tuned hyper-parameters; the code tunes 7 plus feature selection (§4.2, cells 46 vs 48)
The text names n_estimators, num_leaves, min_child_samples and learning_rate. The grid also tunes `colsample_bytree`, `subsample` (see A2), `reg_lambda` and `Select__max_features`.
**Fix:** describe all tuned hyper-parameters, or at least add one sentence on the extra regularisation ones.

### A12. Text says City should not be used, but it is kept (§1, cell 22 vs §3, cell 31)
Cell 22 says that including City "would add many columns after encoding it without adding much information", but `categorical_features` still contains City (40 one-hot columns out of 76).
**Fix:** either drop City (and possibly Country), or add a sentence saying it is kept and that the `SelectFromModel` step is expected to discard it.

### A13. Bootstrap CIs use only 200 resamples (§5.1, cell 54)
200 resamples are few for stable 2.5% and 97.5% percentiles.
**Fix:** `n_boot=1000` (cheap, because predictions are computed once per model). It also helps to report the point estimate next to each CI.

### A14. Number of training instances per fold is wrong (§2b, cell 28)
"Each fold will therefore have around 13000 instances". With 14,168 training rows and 5 folds, each model is trained on about **11,334** rows and validated on about **2,834**.

### A15. Comparison of SH accuracy against the margin of error (§3.4, cell 40)
"Successive Halving is about one point lower ... which is at the limit of that margin". The gap to the best tree (0.8504 − 0.8406 = 0.0098) is larger than the ±0.006 margin quoted, and also larger than the ≈±0.0083 margin for a difference of two estimates. Say it is slightly beyond the margin rather than "at the limit".

### A16. Optuna "needs fewer evaluations" is circular (§3.4, cell 40)
Optuna got half the evaluations **by design** (cell 34, point 2), so "it needs fewer of them" is not a finding. Rephrase: "with half the budget, Optuna reached the same accuracy".

### A17. Calibrated model is also an ensemble (§6, cell 62), minor
`CalibratedClassifierCV(cv=inner)` averages 5 models, each trained on 80% of the data, so part of the small accuracy gain may come from ensembling, not from calibration. One sentence acknowledging this is enough.

### A18. Code bug with no numerical effect (§6, cell 64)
In `total_cost`, `fp * C_TP` should be `tp * C_TP`. The results are unaffected only because `C_TP = 0`.

### A19. Cost comparison over-interpreted (§6, cell 67)
The difference between 2099 and 2125 (26 cost units out of about 2,100) is very likely within sampling noise. Explaining it ("may be due to the calibrator being fitted on out-of-fold predictions") is speculative. Say the two approaches are practically equivalent, or bootstrap the cost difference.
A better explanation for the lower empirical threshold (0.122 < 0.167) is in your own reliability diagram: the uncalibrated model **underestimates** probabilities at the low end (predicted ≈0.03 → observed ≈0.11), so a lower raw threshold is needed.

---

## B. Inconsistencies between code output and written text

### B1. The notebook's outputs come from different runs (whole notebook)
Execution counts are out of order and repeated. Cell 48 (Optuna LightGBM) has count 34, **after** cells 50, 51 and 54 (29–31). Its printed table already contains the stacking rows and the outer CIs, which means it was re-run after §5. Cells 62/64/66 have counts 31/32/35, the same numbers as cells 54/55, so they come from another kernel session. Consequences:
- Optuna LightGBM appears as 0.8888 / 0.8840 / 129.8 s in cells 50–51, but as 0.8893 / 0.8847 / 198.3 s in cell 48 and in the final table (cell 56).
- Tuned Stacking (cell 51) was built from the **earlier** `lightgbm_optuna`.
- Cell 60 shows a DataFrame preview, but the code in that cell ends with `to_csv(...)` and returns nothing. The output is left over from an older version of the cell.

**Fix:** Restart → Run All, then re-check every number below.

Many of the numbers below match neither run. They look like they were written for the earlier version of the notebook, before feature selection was added.

### §1 EDA
| Cell | Text says | Output shows |
|---|---|---|
| 6 | "20240 instances and 26 features" | 26 **columns**, which include `Customer_ID` (ID) and `Canceled` (target): **24 features**. |
| 15 | "Only Membership_Years, … Lifetime_Value are complete" | Also complete: `Signup_Quarter`, `Country`, `City` (and `Customer_ID`). Say "only these *numerical* variables". |
| 20 | Age and Lifetime_Value are "weak predictors" | The shallow tree (cell 31) splits on **Age** at depth 2 and on **Lifetime_Value** at depth 2. The Age boxplot also shows a lower Q1 for canceled customers (≈26 vs ≈31). Soften the claim or mention the interaction. |

### §3.1 Shallow tree (cell 32 vs tree plot in cell 31)
- **Conclusion 3 is wrong.** The tree shows that customers with ≤5 calls and **Age ≤ 24.5** have a **64% cancellation rate** (class "Cancelled"), so younger customers are *more* likely to cancel, not "safer and longer lasting". That branch also splits on `Discount_Usage_Rate`, not on `Cart_Drop_Rate`.
- **Conclusion 2 leaves out a condition.** The "few calls + low Cart_Drop_Rate → not cancelled" path also requires **Age > 24.5**.
- **Missing finding.** On the >5-calls side, `Lifetime_Value > 1872.8` leads to an almost pure "Cancelled" leaf (14.3% of samples, value [0.0, 1.0]). This is the clearest rule in the tree and it is not mentioned.

### §3.2 Default models (cell 34 vs cell 33)
| Text | Output |
|---|---|
| KNN vs Tree accuracy "0.7363 vs 0.7920" | **0.7304 vs 0.7981** |

Also: "KNN is faster to compute" is true only for **fit** time. KNN's cost is at prediction time. This contradicts cell 40, which says the Tree is "much faster at prediction time".

### §3.4 Summary of HPO (cell 40 vs cell 39)
| Text | Output |
|---|---|
| Tree tuned with Optuna "~0.8509" (stated 3 times) | **0.8504** |
| "keep only a few features (7 to 14 out of 76)" | Tree: 14, 18, 9; KNN: 8, 12, 7 → **7 to 18** |
| Trees "need 23 to 31 instances to split" | min_samples_split = 23, 16, 28 → **16 to 28** |
| KNN "use many neighbours (53 to 75)" | n_neighbors = 75, 26, 67 → **26 to 75** |
| Random Search "21.3 s (Tree) and 18.6 s (KNN)" | **19.5 s and 18.4 s** |
| Optuna KNN "0.8460 vs 0.8484" | **0.8447** vs 0.8484 |
| Optuna "similar or shorter time (20.7 s and 17.3 s)" | **20.2 s and 19.6 s**. Optuna KNN (19.6 s) is *slower* than RS KNN (18.4 s), so "shorter" no longer holds. |
| Successive Halving "10.9 s and 7.2 s" | **11.1 s and 6.7 s** |
| Text says best basic model is Optuna Tree | Code prints "Best method: Random Search Tree" (see A3) |

### §4 Advanced methods
| Cell | Text | Output |
|---|---|---|
| 46 | "the Random Forest search alone already took around 318 seconds" | **163.7 s** |
| 52 | RF "0.8727 to 0.8821 (+0.9 points)" | 0.8727 → **0.8834 (+1.1)** |
| 52 | LightGBM "0.8866 to 0.8886 (+0.2)" | → **0.8888** (cells 50–51) or **0.8893** (final table) |
| 52 | Stacking "0.8848 to 0.8876" | → **0.8875** |
| 52 | Time "from 0.3 s to 123 s for RF and to 168 s for LightGBM" | RF **0.26 → 163.7 s**; LightGBM **0.13 → 129.8 s** (or 198.3 s) |
| 52 | "tuned Stacking achieves a slightly higher F1 (0.8836 vs 0.8831)" | LightGBM F1 = **0.8840** (or 0.8847) and Stacking = **0.8838**: LightGBM is higher on **both** metrics, so the sentence should be removed. |

### §5 Results (cells 57–58 vs table in cell 56)
| Cell | Text | Output |
|---|---|---|
| 57 | Optuna LightGBM "Inner Accuracy of 0.8886 and Inner F1 of 0.8831" | **0.8893 and 0.8847** |
| 57 | "Optuna LightGBM performs slightly worse than its default variant both on Accuracy and F1" | Outer CIs: Optuna **[0.8841, 0.9004]** vs default [0.8827, 0.8981] (acc); **[0.8800, 0.8978]** vs [0.8789, 0.8964] (F1): it is now slightly **better** on both. |
| 58 | "we expect to see an Accuracy between 0.8826 and 0.8974" | Table CI is **[0.8841, 0.9004]** |
| 58 | "study its performance on the competition dataset" | The competition set has **no `Canceled` column** (I checked: 3,631 rows × 25 columns), so performance cannot be measured on it. Say "make predictions on the competition dataset". |

### §6 Calibration and costs (cell 63 vs cell 62)
| Text | Output |
|---|---|
| "achieving ECE = 0.017 < 0.2" | Output is **0.0017**, and the threshold quoted earlier is **0.02**. *(Both values must be recomputed anyway after fixing A1.)* |
| "the curve gets closer to the diagonal" | True at the extremes, but in the middle bins the calibrated curve deviates more (predicted ≈0.45 → observed ≈0.55, vs ≈0.42 uncalibrated). Say "closer overall, especially at the extremes". |

The numbers in cells 65 and 67 (2590 / 2099 / 2125, 176 / 389, 0.167 / 0.122, accuracies) are all **consistent** with the outputs. ✔

---

## C. Language errors

### Spelling
| Cell | Wrong → Correct |
|---|---|
| 0 (comments) | accesing → accessing; optunas → Optuna's |
| 6 | strategie → strategy |
| 15 | imputated → imputed |
| 18 | influentiate → influence |
| 19 (comment) | nuumerical → numerical |
| 20 | ther → there; costumers (×3) → customers |
| 22 | ditribution → distribution; Consediring → Considering |
| 23 | performanece → performance; substract → subtract; appropiate → appropriate |
| 28 | idetically → identically; accurracy → accuracy |
| 34 | simliar → similar; Succesive (×2) → Successive |
| 35 (comment) | pipelinest → pipelines |
| 37 (comment) | ouputs → outputs |
| 38 (comment) | Sucessive → Successive |
| 42 | imporve → improve |
| 46 | performanced → performance |
| 49 | carreid → carried; commbination → combination |
| 57 | appropiate → appropriate; choses → chosen; whiled → while |
| 61 | whehter → whether; caibration → calibration |

### Grammar and wording
| Cell | Current | Suggested |
|---|---|---|
| 8 | "so they are well suitable" | "so they are well suited for one-hot encoding" |
| 8 | "In opposition, *Country* and *City*…" | "In contrast, …" |
| 8 | "we are dealing with **Binary Classification Problem**" | "…with a **binary classification problem**" |
| 8 | "if target variable is imbalanced … and compare them" | "if the target variable is imbalanced … and comparing them" |
| 15 | "exceed 100%, being them percentages" | "exceed 100%, even though they are percentages" |
| 15 | "so competition dataset can also be filtered" | "so that the competition dataset can be cleaned in the same way" |
| 20 | "we notice the less activity on the platform is associated with" | "we notice that lower platform activity is associated with" |
| 25 | "an idea of precise the estimation … would be" | "an idea of how precise the estimation … would be" |
| 28 | "crossvalidation" | "cross-validation" (consistently) |
| 28 | "The recommendation of the slides is" | "The course recommendation is" |
| 32 | "wasted the time the spent select items" | "wasted the time they spent selecting items" |
| 34 | "budgets (n_iter) to Trees that to KNN because, in order to dedicate…" | "budgets (n_iter) to Trees than to KNN in order to dedicate…" |
| 34 | "one can chose" | "one can choose" |
| 34 | "Optuna as number of trials half of what…" | "Optuna half as many trials as the iterations given to Random Search" |
| 42 | "improve the previous models performance" | "improve on the performance of the previous models" |
| 43 | "uses all training set … selects less number of features" | "uses the whole training set … considers fewer features" |
| 46 | "which consists building" | "which consists of building" |
| 46 | "a method that obtain models" | "a method that obtains models" |
| 46 | "less likely to overfitting" | "less likely to overfit" |
| 49 | "the computational cost it would suppose" | "the computational cost it would entail" |
| 52 | "to 168 seconds for LightGBM,." | remove the stray comma |
| 63 | "Now we are going on with the cost - sensitive classification" | "We now move on to cost-sensitive classification" |
| 65 | "trying many candidate" | "trying many candidates" |

### Consistency and formatting
- **Duplicated paragraph (cell 61):** the first paragraph is repeated, almost word for word, by the second one. Delete the first paragraph and its formula.
- **Heading levels:** "### Univariate analysis" (H3) vs "## Bivariate analysis" (H2); "### 4.1 Bagging" vs "## 4.2 Boosting" / "## 4.3 Stacking". Use `###` for all subsections.
- **Section numbering:** "## 5. Results…" vs "## 6 Probability…" (missing period); "### 5.1." vs "### 5.2" (trailing period).
- **Hyphen spacing:** "meta - model", "log - loss", "cost - sensitive" → "meta-model", "log-loss", "cost-sensitive".
- **Variable name casing:** *canceled* (cell 18, boxplot titles in cell 19) → *Canceled*; *Days_without_purchase* (cell 20) → *Days_without_Purchase*; "Random forest" / "lightGBM" (cell 49) → "Random Forest" / "LightGBM".
- **Spelling variant:** "Canceled"/"canceled" (US) and "Not cancelled"/"Cancelled" (UK, tree class names in cell 31) are both used. Pick one.
- **Wrong code comments:** cell 33, `KNeighborsClassifier()  # Tree with default parameters` → "KNN with default parameters". Cells 19 and 21, `# Number of subplots by columns` on the `rows` line → "Number of rows of subplots".
- **Cell 21 titles:** they say "Histogram", but these are bar charts of category frequencies. "Distribution of … by Canceled" is more accurate.
