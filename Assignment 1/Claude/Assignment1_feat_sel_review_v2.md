# Review of `Assignment 1 with feat_sel.ipynb`, version 2 (after the rerun)

Reviewed on 2026-12-22 against the notebook as saved after the full rerun, and against the brief (`P1_assignment_BDI_2026_vfinal5.pdf`). The notebook was not modified.

**Locating findings:** each item gives the section and the cell index. Cell indices count from 0 and include markdown cells; the notebook still has 68 cells, so the numbering is the same as in the first review.

**State of the run:** clean. Every code cell ran exactly once and in order (execution counts 47–80), with no errors and no leftover outputs from earlier versions.

**Checks on the output files:**
- `final_model_lightgbm.joblib` loads and predicts in a new Python session that only imports `joblib` and `pandas`.
- Its 3,631 predictions match `predictions_competition.csv` exactly.
- The CSV has one 0/1 value per line, with no header and no index.

---

## Status of the first review (`Assignment1_feat_sel_review.md`)

| # | Finding | Status |
|---|---|---|
| A1 | ECE function broken | ✔ Fixed. ECE is now 0.0390 / 0.0141. |
| A2 | `subsample` had no effect | ✔ Fixed (`subsample_freq=1`). |
| A3 | Best basic method hard-coded | ✔ Fixed. The hard-coded block was removed. |
| A4 | Optuna not reproducible | ✔ Fixed. This has a side effect on the timings: see **N1**. |
| A5 | Saved model needs `clean_invalid` | ✔ Fixed and checked: the model loads standalone. |
| A6 | No learning-curve analysis (brief §5c) | ✘ **Open** → A6 below |
| A7 | CSV format | ✔ Fixed and checked. |
| A8 | Group names missing | ✘ **Open** → A8 below |
| A9 | Final model re-runs HPO; fit time not printed | ✘ **Open** → A9 below |
| A10 | Random Forest description | ✔ Fixed |
| A11 | LightGBM hyper-parameters in the text | ✔ Fixed |
| A12 | City kept although the text says it adds nothing | ✔ Fixed. The rerun mostly supports the new text: see **N3**. |
| A13 | Bootstrap resamples / point estimates | ◐ Resamples are now 1000; point estimates still missing → A13 below |
| A14 | "13000 instances" per fold | ✘ **Open** → A14 below |
| A15 | Margin-of-error claims | ✔ Fixed |
| A16 | Circular Optuna claim | ✔ Fixed. The bullet around it now needs new numbers: see B, §3.4. |
| A17 | Calibrated model is also an ensemble | ✘ **Open** → A17 below |
| A18 | `fp * C_TP` bug | ✔ Fixed |
| A19 | Cost difference over-interpreted | ✘ **Open**. Cell 67 also has to be rewritten for the new results: see B, §6. |
| B1 | Outputs from different runs | ✔ Fixed by the clean rerun |
| B (rest) | Text numbers vs outputs | ✘ **Still wrong**, and most numbers changed again in the rerun. Updated list in **B** below. |
| C | Spelling and grammar | ✔ Fixed. A few new issues found: see **C** below. |
| C | Heading levels, numbering, hyphens, casing, wrong comments, plot titles | ✔ Fixed |
| C | Duplicated paragraph (cell 61), "Cancelled"/"Canceled" spelling, lower-case method names (cell 43) | ✘ **Open** → C below |

---

## A. Methodological errors

Ordered from most to least serious. **N** marks findings that are new in this review.

### N1. Optuna's times are no longer comparable, and the evidence no longer supports choosing it (§3.3–3.4, cells 37–40)
Since the A4 fix, Optuna runs its trials one after another, while Random Search and Successive Halving still evaluate candidates in parallel (`n_jobs=-1`). The decision tree cannot run in parallel internally. In the new output:

| | Tree acc | Tree time | KNN acc | KNN time |
|---|---|---|---|---|
| Random Search | **0.8498** | 22.3 s | **0.8484** | 28.1 s |
| Optuna | 0.8484 | **109.2 s** | 0.8478 | **105.9 s** |
| Successive Halving | 0.8406 | 13.8 s | 0.8430 | 15.5 s |

Optuna is now about 4–5 times slower and slightly less accurate, but most of that slowdown comes from running trials sequentially, not from Optuna itself. The text in cell 40 still argues that Optuna is "similar or shorter" in time and "slightly higher" in accuracy, and neither holds any more (details in B). The brief asks you to choose the HPO method "based on your findings", so the justification has to match these numbers.

**Fix (no rerun needed):** keep Optuna, but justify it honestly:
1. State that its wall-clock time isn't comparable, because it runs sequentially for reproducibility.
2. Compare by number of evaluations instead: Optuna got within 0.002 of Random Search with half the evaluations.
3. Keep the existing argument about larger, continuous search spaces in Section 4.

A suggested rewrite is in B, §3.4.
**Alternative (needs a rerun):** run Random Search and Successive Halving with `n_jobs=1` too, so all three methods are timed under the same conditions.

Cell 34, point 2 also says Optuna gets half the trials so that it has "more or less the same time allocation as Random Search". In this run it took about 4–5 times longer. Reword it, for example: "…half as many trials, because each Optuna trial is more expensive".

### A6. Missing requirement: post-hoc "more data" analysis (brief §5c), still open
There is still no analysis of whether the best model would benefit from more data.
**Fix:** add a learning curve for the final pipeline (`learning_curve(lightgbm_optuna.best_estimator_, X_train, y_train, cv=inner, train_sizes=np.linspace(0.1, 1, 8), scoring="accuracy")`), plot the training and validation curves, and comment on whether the validation curve has flattened.

### A8. Missing requirement: group members' names, still open
The notebook still starts directly with the imports cell. Add a title cell with the group members' names.

### A9. Final model: HPO re-run on the full data, fit time not printed (cell 59), still open
`final_model` runs a new Optuna search on `X, y`, so its hyper-parameters differ from those evaluated in §5.1. For example, the saved model uses 32 selected features, `n_estimators=900` and `learning_rate≈0.021`. `elapsed` is computed but never shown, and the brief asks for the training time of every fit.
**Fix:** print `elapsed`, and either say explicitly in cell 58 that the whole tuning procedure is re-applied to the full dataset, or refit the selected model with `clone(lightgbm_optuna.best_estimator_).fit(X, y)`.

### A14. Wrong number of instances per fold (§2b, cell 28), still open
"Each fold will therefore have around 13000 instances". With 14,168 training rows and 5 folds, each model is trained on about **11,334** rows and validated on about **2,834**.

### A13. Outer evaluation: only intervals, no point estimates (§5.1, cells 55–56), partly open
The resamples are fixed (1000). The table still shows only the 95% intervals.
**Fix:** add `accuracy_score(y_test, y_pred)` and `f1_score(y_test, y_pred)` as two extra columns ("Outer Acc", "Outer F1"). It makes comparisons such as the one in cell 57 easier to read.

### A17. Calibrated model is also an ensemble (§6, cell 62), still open, minor
`CalibratedClassifierCV(cv=inner)` averages 5 models, each trained on 80% of the training data. Add one sentence saying so, because part of the differences between the calibrated and uncalibrated models may come from that, not only from calibration.

### A19 / N2. Cost comparison over-interpreted (§6, cell 67), still open
In the new run, the Bayes threshold costs 2085 and the empirical threshold 2106: a difference of 21 units (about 1%), which is within sampling noise on 6,072 test instances. The sentence explaining the gap ("may be due to the calibrator being fitted on out-of-fold predictions…") is speculative.
The rerun also gives a good, evidence-based explanation for the thresholds. The empirical threshold (0.267) is **higher** than the Bayes one (0.167), because the uncalibrated model **overestimates** risk between 0.2 and 0.45 in the reliability diagram. A raw score of about 0.27 corresponds to an observed cancellation rate of about 0.16, close to 1/6. A suggested rewrite is in B, §6.

### N3. Evidence for the A12 claim, and a quirk of the feature selection step (minor)
I inspected the saved final model. It keeps **32 of 76** features:
- all 20 numeric features;
- the 4 Gender and 4 Signup_Quarter columns;
- **4 of 40 City** columns (Houston, Leeds, Ottawa, Sydney), with tiny importances (≤0.0008);
- **none** of the 8 Country columns.

This supports the new sentence in cell 22. You could add one line in §5 or §3.4 as evidence, for example: "the final model discards all Country columns and 36 of the 40 City columns".
Quirk: only **26** features have non-zero importance in the depth-8 selector tree. When `max_features` (32 here) is larger than that, `SelectFromModel` fills the remaining slots with zero-importance features in column order. That's why Gender_Female/Male and all four Signup_Quarter columns are "selected" although they have zero importance. It's harmless, but worth knowing if you comment on which features were kept.

### N4. Reproducibility not yet confirmed (minor)
The A4 changes should make the whole notebook reproducible, but that can only be confirmed by running it twice. If you have time, run it once more (Restart → Run All) and check that the §5.1 table is identical. The default models already match the previous run exactly (for example, Default Tree 0.7981 and Default RF 0.8727).

---

## B. Inconsistencies between code output and written text

### §1 EDA
| Cell | Text says | Output / code shows |
|---|---|---|
| 6 | "20240 instances and 26 features" | 26 **columns**, which include `Customer_ID` (ID) and `Canceled` (target): **24 features**. |
| 15 | "Only Membership_Years, … Lifetime_Value are complete" | Also complete: `Signup_Quarter`, `Country`, `City`. Say "only these *numerical* variables". |
| 15 | "We are going to create a function which does it, so that the competition dataset can be cleaned in the same way." | Since the pipeline change, `clean_invalid` is only used for the EDA plots. The models clean the data with the `invalid_to_nan` step inside each pipeline, which is also applied to the competition data. Suggested: "…converting them into NaN, which will later be imputed. For the EDA we do this with the function below; for the models, the same rules are applied inside each pipeline (Section 3), so the competition data is cleaned in exactly the same way." |
| 20 | Age and Lifetime_Value are "weak predictors" | The shallow tree (cell 31) splits on **Age** and **Lifetime_Value** at depth 2. Soften the claim or mention the interaction. |
| 20 | "now making an histogram instead of a boxplot" | The plots are bar charts titled "Distribution of …". Suggested: "now comparing the distribution of each category with a bar chart instead of a boxplot". |

### §3.1 Shallow tree (cell 32 vs tree plot in cell 31; the tree is identical to the previous run)
- **Conclusion 3 is wrong.** Customers with ≤5 calls and **Age ≤ 24.5** cancel **64%** of the time ("Cancelled" node), so younger customers are *more* likely to cancel. That branch splits on `Discount_Usage_Rate`, not on `Cart_Drop_Rate`.
- **Conclusion 2 leaves out a condition.** The "few calls + low Cart_Drop_Rate → not cancelled" path also requires **Age > 24.5**.
- **Missing finding.** On the >5-calls side, `Lifetime_Value > 1872.8` leads to an almost pure "Cancelled" leaf (14.3% of samples, value [0.0, 1.0]).

### §3.2 Default models (cell 34 vs cell 33)
| Text | Output |
|---|---|
| KNN vs Tree accuracy "0.7363 vs 0.7920" | **0.7304 vs 0.7981** |

### §3.3–3.4 HPO (cells 34 and 40 vs cell 39)
| Text | Output |
|---|---|
| Cell 34: Optuna given half the trials for "more or less the same time allocation as Random Search" | Optuna took **~4–5× longer** (see N1) |
| Tree goes from 0.7981 "to ~0.8509 (Optuna)" | Best tree is **Random Search, 0.8498** (+5.2 points). Optuna Tree is 0.8484. |
| KNN from 0.7304 to 0.8484 (Random Search), "almost 12 points" | ✔ correct |
| "All tuned models keep only a few features (7 to 14 out of 76)" | Tree: 14, **69**, 9; KNN: 8, 8, 7. The Optuna Tree keeps **69**, so "all" is false. Suggested: "Most tuned models keep only 7 to 14 of the 76 features; the exception is the Optuna Tree (69 features), which reaches a similar accuracy." |
| Trees "need 23 to 31 instances to split" | min_samples_split = 23, 15, 28 → **15 to 28** |
| Tree depth "6 to 10" | ✔ (10, 10, 6) |
| KNN "many neighbours (53 to 75)" | n_neighbors = 75, 74, 67 → **67 to 75** |
| "The best alternative is the Decision Tree tuned with Optuna (~0.8509), closely followed by the Decision Tree with Random Search (0.8498) and KNN with Random Search (0.8484)" | Best is **Random Search Tree (0.8498)**, then **Random Search KNN and Optuna Tree (both 0.8484)**. The conclusion (keep the tuned tree) still holds. |
| Successive Halving "about one point lower (0.8406 and 0.8430)" | ✔ correct |
| Random Search "21.3 s (Tree) and 18.6 s (KNN)" | **22.3 s and 28.1 s** |
| Optuna "slightly higher accuracy for the Tree (0.8509 vs 0.8498) and a very similar one for KNN (0.8460 vs 0.8484) … in a similar or shorter time (20.7 s and 17.3 s)" | Tree **0.8484 vs 0.8498 (lower)**; KNN **0.8478** vs 0.8484; time **109.2 s and 105.9 s** (much longer) |
| Successive Halving "fastest (10.9 s and 7.2 s)" | Still fastest: **13.8 s and 15.5 s** |

**Suggested rewrite of the Optuna bullet in cell 40:**
> - **Optuna** obtained practically the same accuracy as Random Search (0.8484 vs 0.8498 for the Tree and 0.8478 vs 0.8484 for KNN) with half the evaluations (125 and 62). Its execution time (109.2 s and 105.9 s) is not directly comparable with the other two methods: to make the search reproducible, Optuna evaluates its trials one after another, while Random Search and Successive Halving evaluate their candidates in parallel on all CPU cores. Each Optuna trial is slower than a Random Search evaluation, but with half the budget Optuna reached the same accuracy, because it uses the results of previous trials to focus on the most promising regions of the search space instead of sampling at random.

The final paragraph of cell 40 (why Optuna for Section 4) can stay. Also change its lead-in, "Since accuracy hardly separates the HPO methods, we base our choice on execution time…", to "…we base our choice on the number of evaluations needed and on the needs of the next section", because execution time no longer favours Optuna.

### §4 Advanced methods (cells 46, 52 vs cells 45, 48, 51)
| Cell | Text | Output |
|---|---|---|
| 46 | "the Random Forest search alone already took around 318 seconds" | **158.4 s** |
| 52 | RF "0.8727 to 0.8821 (+0.9 points)" | 0.8727 → **0.8834 (+1.1)** |
| 52 | LightGBM "0.8866 to 0.8886 (+0.2)" | 0.8866 → **0.8908 (+0.4)** |
| 52 | Stacking "0.8848 to 0.8876 (+0.3)" | 0.8848 → **0.8882** (+0.3 ✔) |
| 52 | "from 0.3 seconds to 123 seconds for Random Forest and to 168 seconds for LightGBM" | RF **0.2 s → 158.4 s**; LightGBM **0.14 s → 204.5 s** |
| 52 | "The tuned LightGBM obtains the best accuracy (0.8886), while the tuned Stacking achieves a slightly higher F1 (0.8836 vs 0.8831). This difference is negligible, and…" | LightGBM **0.8908 / 0.8864**, Stacking **0.8882 / 0.8846**: LightGBM is best on **both** metrics. Suggested: "The tuned LightGBM obtains both the best accuracy (0.8908) and the best F1 (0.8864), slightly ahead of the tuned Stacking (0.8882 and 0.8846), whose evaluation is also somewhat optimistic, since…" |
| 52 | "F1 is slightly lower than accuracy in all models" | ✔ correct |

### §5 Results (cells 57–58 vs table in cell 56)
| Cell | Text | Output |
|---|---|---|
| 57 | Optuna LightGBM "Inner Accuracy of 0.8886 and an Inner F1 of 0.8831" | **0.8908 and 0.8864** |
| 57 | "Optuna LightGBM performs slightly worse than its default variant both on Accuracy and F1" | Optuna **[0.8867, 0.9020]** vs default [0.8826, 0.8982] (acc); **[0.8836, 0.9002]** vs [0.8790, 0.8961] (F1): it is slightly **better** on both. |
| 57 | "Tuned Stacking performs better than the default" | ✔ ([0.8854, 0.9005] vs [0.8816, 0.8976]) |
| 58 | "we expect to see an Accuracy between 0.8826 and 0.8974" | Table CI is **[0.8867, 0.9020]** |
| 58 | "study its performance on the competition dataset" | The competition set has **no `Canceled` column**, so performance cannot be measured on it. Say "make predictions on the competition dataset". |

### §6 Calibration and costs: nearly every number and two conclusions changed (cells 63, 65, 67)
| Cell | Text | Output |
|---|---|---|
| 63 | Uncalibrated "$ECE = 0.0234$, just above the $0.02$ threshold" | **0.0390**, about twice the threshold |
| 63 | "Main deviations appear on the extremes, meaning that the model pushes its probabilities slightly more towards 0 and 1" | New diagram: the largest deviations are between **0.2 and 0.45**, where predictions are **too high** (≈0.35 predicted → ≈0.22 observed). Between 0.55 and 0.86 they are slightly **too low** (≈0.86 → ≈0.94). The model is somewhat *under*-confident, not pushed towards 0 and 1. |
| 63 | "achieving $ECE = 0.017 < 0.2$" | **0.0141 < 0.02** |
| 63 | "Brier and log-loss metrics also decrease" | Brier decreases (0.0877 → 0.0854); log-loss **does not** (0.3006 → 0.3008) |
| 63 | "the original metrics improve a little with the calibrated model" | They get **very slightly worse**: accuracy 0.8946 → 0.8943, F1 0.8921 → 0.8900. The brief asks you to check exactly this, so state it. |
| 65 | Cost "from 2590 … to 2099" | **2530 → 2085** |
| 65 | FN "from 483 to 307", FP "from 175 to 564" | FN **472 → 303**, FP **170 → 570** |
| 65 | "detecting 176 more cancellations … 389 extra unnecessary offers" | **169** more detected, **400** extra offers (169 × 5 = 845 > 400 ✔) |
| 65 | Accuracy "from 0.8916 to 0.8566" | **0.8943 → 0.8562** |
| 67 | "The empirical threshold … is 0.122, lower than the theoretical Bayes threshold of 0.167" | **0.267, higher** |
| 67 | Costs "(2099)", "(2125)", "(2590)" | **2085**, **2106**, **2530** |

**Suggested rewrite of the first two paragraphs of cell 63:**
> The reliability diagram shows that the uncalibrated LightGBM is reasonably, but not perfectly, calibrated, with $ECE = 0.0390$, about twice the $0.02$ usually considered well calibrated. The largest deviations appear between 0.2 and 0.45, where the predicted probabilities are too high (for example, a mean prediction of 0.35 corresponds to only 22% of cancellations), while between 0.55 and 0.9 they are slightly too low. In other words, the model is somewhat under-confident: its probabilities are pulled towards the middle instead of towards 0 and 1.
>
> After isotonic calibration, the curve gets closer to the diagonal in most bins (the main exception is the bin around 0.55), and the ECE drops to $0.0141 < 0.02$. The Brier score also decreases slightly (0.0877 → 0.0854), while the log-loss stays practically the same (0.3006 → 0.3008). The original metrics change very little: accuracy goes from 0.8946 to 0.8943 and F1 from 0.8921 to 0.8900. These differences are negligible, so the calibrated model provides more reliable probabilities without a meaningful loss of predictive performance.

**Suggested rewrite of the first paragraph of cell 65:**
> Using the Bayes optimal threshold reduces the total cost from 2530 (obtained with the default threshold of 0.5) to 2085. Lowering the threshold makes the model classify more customers as at risk: the number of false negatives drops from 472 to 303, while the number of false positives rises from 170 to 570. Since each missed cancellation costs five times more than an unnecessary retention offer, detecting 169 more cancellations (saving 845) is worth more than the 400 extra unnecessary offers. On the other hand, accuracy decreases from 0.8943 to 0.8562. This shows that…

**Suggested rewrite of the start of cell 67 (up to "Each approach has its own advantages"):**
> The empirical threshold found on the uncalibrated model is 0.267, higher than the theoretical Bayes threshold of 0.167. This is consistent with the reliability diagram: between 0.2 and 0.45 the uncalibrated model overestimates the probability of cancellation, so a raw score of about 0.27 corresponds to a real cancellation rate close to 1/6. Both approaches lead to very similar results: the calibrated model with the Bayes threshold obtains the lowest total cost (2085), only slightly better than the uncalibrated model with the empirical threshold (2106), and both clearly improve on the default threshold of 0.5 (2530). The difference between the two approaches (21 cost units, about 1%) is small enough to be explained by sampling variability in the test set.

---

## C. Language errors

The first round of spelling and grammar fixes is done. These are new issues found in this pass, or still open from the first review.

### Grammar and wording
| Cell | Current | Suggested |
|---|---|---|
| 0 (comments ×2) | "For accessing to …" | "For accessing …" |
| 4 | "…and whether there are constant columns" (no final period) | add "." |
| 6 | "there are several features with some of them" | "several features have some missing values" |
| 6 | "The one with most is" | "The one with the most is" |
| 6 | "each type of variables" | "each type of variable" |
| 6, 8, 15, 49, 52 | "Talking about …" (×5) | "Regarding …" ("Talking about" is a literal translation and sounds informal in English) |
| 8 | "*Customer_ID* represents an identification" | "*Customer_ID* is an identifier" |
| 8 | "so we would remove it for the model" | "so we remove it before modelling" |
| 10 | "the same amount of instances" | "the same number of instances" |
| 12 | "Right now, let's study" | "Now, let's study" |
| 12, 43 | "For doing so" (×2) | "To do so" |
| 15 | "most variables have missing values (dataset has 20240 rows)" | "most variables have missing values (out of 20240 rows)" |
| 15 | "what we propose to do is converting them into NaN" | "we propose converting them into NaN" |
| 20 | "we can appreciate that" / "no difference can be appreciated" | "we can see that" / "no difference can be seen" |
| 20 | "It is also detected that" | "We also observe that" |
| 20 | "making an histogram" | "making a histogram" (or the bar-chart rewording in B, §1) |
| 23 | "whose purpose is the **Estimation of future performance** will be conducted" | add a comma: "…performance**, will be conducted" |
| 23 | "Note our dataset is balanced" | "Note that our dataset is balanced" |
| 31 (comment) | "Missing categorical values imputes as the constant value" | "…imputed as the constant value" |
| 32 | "This makes sense, many calls imply…" | "This makes sense: many calls imply…" |
| 32 | "a bad buying experience, if the customer drops the cart…" | "…a bad buying experience: if the customer drops the cart…" |
| 34 | "a max number of trials, it will stop when either limit is reached" | "…a max number of trials; it will stop when either limit is reached" |
| 42 | "The ones selected are those called ensembles" | "The ones selected are ensembles" |
| 42 | "because of its efficiency finding best hyper-parameter configuration" | "because of its efficiency in finding the best hyper-parameter configuration" |
| 43 | "we simulate having some training sets" | "we simulate having several training sets" |
| 46 | "add new models to the ensembles so the performance is boosted" | "add new models to the ensemble so that the performance is boosted" |
| 49 | "What this additional model does is learning how much each base model should be trusted, and it learns using as inputs the outputs of the base models." | "This additional model learns how much each base model should be trusted, using the outputs of the base models as its inputs." |
| 49 | "the computational cost it would entail, being extremely large" | "the computational cost, which would be extremely large" |
| 61 | "brier score" | "Brier score" |
| 63 | "usually considered as well calibrated" | "usually considered well calibrated" (already in the suggested rewrite above) |
| 63 | "Main deviations appear" | "The main deviations appear" (already in the suggested rewrite above) |
| 67 | "a well calibrated model" | "a well-calibrated model" |

### Consistency and formatting, still open
- **Duplicated paragraph (cell 61):** the first paragraph and its formula are repeated almost word for word by the second. Delete the first.
- **"Cancelled" vs "Canceled":** the tree's class names (cell 31) use British "Cancelled"/"Not cancelled", while the rest of the notebook uses American "Canceled". Pick one.
- **British vs American spelling:** "neighbours" (cell 40) and "analysed" (cell 12), but "analyzing", "generalize" and "regularization" elsewhere. Pick one.
- **Lower-case method names (cell 43):** "random forests and extra trees. Random forests train…" while the rest of the notebook writes "Random Forest" and "Extra Trees".
- **Capitalisation:** "Confidence intervals" (cell 58) → "confidence intervals"; "Bootstrap" (cell 53) → "bootstrap".
