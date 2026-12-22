# Review of `Assignment 1 with feat_sel.ipynb`, version 3: problems still standing

Reviewed on 2026-12-22 against the notebook as currently saved, and against the brief. The notebook was not modified. This file lists **only problems that are still open**; everything fixed since the earlier reviews has been left out.

**Cell numbers have changed.** The title cell (now cell 0) and the new §5.3 cells moved everything down. All cell numbers below refer to the current notebook, counting from 0 and including markdown cells:

| Section | Cells |
|---|---|
| Title, imports | 0, 1 |
| §1 EDA | 2–23 |
| §2 | 24–30 |
| §3 | 31–41 |
| §4 | 42–53 |
| §5 | 54–63 (§5.3 = cells 62–63) |
| §6 | 64–70 |

Part 1 covers everything outside Section 6. Part 2 covers Section 6.

---

# Part 1: Sections 0–5

## 1.1 Methodological and process issues

### P1. The notebook is in a mixed state again: rerun everything
The Optuna Random Forests cell (46) was changed (`RF__max_features` now goes up to 0.8) and re-run on its own, after the stacking cells and most of §5 (execution count 81, while cells 47–55 have 69–73). Consequences:
- **Tuned Stacking (cell 52) was built with the old Random Forests.** Its score in the results table doesn't correspond to the current `rf_optuna`.
- **Cell 46 prints a stale table.** It includes the stacking rows and the outer CIs from the earlier run, and shows the new Optuna RF row with empty outer CIs.
- **The §4 text quotes the old Random Forests results** (see 1.2).
- **The final training time (cell 60) hasn't been printed yet.** The `print` added for A9 only appears after the cell runs again.

**Fix:** Restart Kernel → Run All, then re-check every number quoted from §4 onwards. The stacking and §5 numbers may shift slightly with the new Random Forests.

### P2. §5.3 has no commentary yet (deliberately postponed)
The learning-curve plots (cell 63) are in place, but there's no text interpreting them, and the brief asks for a conclusion: "determine whether it would have benefitted from having more data". What the current plots show, for when you write it:
- **Validation accuracy** rises from about 0.867 (≈1,100 instances) to about 0.890 (≈11,300) and is still increasing slightly at the end. Validation F1 behaves the same way.
- **Training accuracy** falls from about 1.00 to about 0.92, so a gap of about 0.03 remains between the two curves.

Together these suggest a modest gain from more data. The curve is flattening, so the expected gain is small, likely below one point.

### P3. Optional: confirm reproducibility
Nothing in the current notebook shows that two full runs give identical results. After the rerun in P1, a second Restart → Run All that reproduces the §5.1 table exactly would confirm that the A4 fix worked.

---

## 1.2 Inconsistencies between output and text

These are based on the current outputs. After the rerun in P1, check them again, as some may shift slightly.

| Cell | Text says | Output shows |
|---|---|---|
| 47 | "the Random Forests search alone already took around 158 seconds" | **180.1 s** (cell 46, with the new grid) |
| 53 | Random Forests "from 0.8727 to 0.8834 in accuracy (+1.1 points)" | 0.8727 → **0.8844 (+1.2)** |
| 53 | Random Forests training time "from 0.2 seconds to 158.4 seconds" | 0.2 s → **180.1 s** |
| 53 | Tuned Stacking 0.8882 / 0.8846 | Built with the old Random Forests (P1). Re-check after the rerun. |
| 58, 59 | Outer and inner numbers of Optuna LightGBM | Correct for the current run. Re-check after the rerun. |

---

## 1.3 Language and consistency

| Cell | Current | Suggested |
|---|---|---|
| 0 | "Customer **Cancelation** Prediction" | "Customer **Cancellation** Prediction". The brief spells it this way, and American English also uses "cancellation" (only "canceled" drops the second *l*). |
| 0 | "Alfedo Vázquez Estrada" | Please double-check: possibly a typo for "Alfredo". |
| 7 | "…24 features, the identifier *Customer_ID* and the target variable *Canceled*. The target variable, *Canceled*, appears to be numerical…" | The target is named twice in a row: "…*Canceled*. **It** appears to be numerical…" |
| 21 | "For example, Canceled customers abandon more carts" | "For example, **canceled** customers abandon more carts" |
| 58 | "have significant overlap in their CIs" | "have a large overlap in their CIs". "Significant" suggests a statistical test. |
| 54 (and code comment in 55) | "we will use Bootstrap on the test set" | "bootstrap" (lower case) |

**British vs American spelling.** The notebook is mostly American (analyzing, generalize, regularization, canceled), but a few British forms remain:
- "analysed" (cell 13) → "analyzed"
- "modelling" (cell 9, and the comment in cell 17) → "modeling"
- "neighbours" (cell 41) → "neighbors"

---

# Part 2: Section 6 (cells 64–70)

The Section 6 outputs (cells 65, 67, 69) come from the current LightGBM and are up to date: Section 6 doesn't depend on Random Forests, so P1 doesn't affect them. **The text, however, was written for an older run**: almost every number in cells 66, 68 and 70 is wrong, and three of the conclusions are reversed.

## 6.1 Inconsistencies between output and text

### Cell 66: calibration (vs output of cell 65 and its reliability diagram)
| Text | Output |
|---|---|
| Uncalibrated "$ECE = 0.0234$, just above the $0.02$ threshold" | **0.0390**, about **twice** the threshold |
| "already quite well calibrated" | Reasonably, but not "quite well", calibrated given ECE = 0.039 |
| "The main deviations appear on the extremes, meaning that the model pushes its probabilities slightly more towards 0 and 1" | **Reversed.** The largest deviations are between **0.2 and 0.45**, where predictions are **too high** (≈0.35 predicted → ≈0.22 observed). Between 0.55 and 0.86 they are slightly **too low**. The model is somewhat *under*-confident. |
| "the curve gets closer to the diagonal, especially in the extremes" | Closer in most bins, but **further away around 0.55** (≈0.55 → ≈0.69) |
| "achieving $ECE = 0.017 < 0.2$" | **0.0141 < 0.02** |
| "Brier and log-loss metrics also decrease" | Brier decreases (0.0877 → 0.0854); log-loss **does not** (0.3006 → 0.3008) |
| "the original metrics improve a little with the calibrated model" | **Reversed.** They get very slightly worse: accuracy 0.8946 → 0.8943, F1 0.8921 → 0.8900. The brief asks you to check exactly this, so state it. |

**Suggested replacement for the first two paragraphs of cell 66:**
> The reliability diagram shows that the uncalibrated LightGBM is reasonably, but not perfectly, calibrated, with $ECE = 0.0390$, about twice the $0.02$ usually considered well calibrated. The largest deviations appear between 0.2 and 0.45, where the predicted probabilities are too high (for example, a mean prediction of 0.35 corresponds to only 22% of cancellations), while between 0.55 and 0.9 they are slightly too low. In other words, the model is somewhat under-confident: its probabilities are pulled towards the middle instead of towards 0 and 1.
>
> After isotonic calibration, the curve gets closer to the diagonal in most bins (the main exception is the bin around 0.55), and the ECE drops to $0.0141 < 0.02$. The Brier score also decreases slightly (0.0877 → 0.0854), while the log-loss stays practically the same (0.3006 → 0.3008). The original metrics change very little: accuracy goes from 0.8946 to 0.8943 and F1 from 0.8921 to 0.8900. These differences are negligible, so the calibrated model provides more reliable probabilities without a meaningful loss of predictive performance.

### Cell 68: Bayes threshold (vs output of cell 67)
| Text | Output |
|---|---|
| Total cost "from 2590 … to 2099" | **2530 → 2085** |
| False negatives "from 483 to 307" | **472 → 303** |
| False positives "from 175 to 564" | **170 → 570** |
| "detecting 176 more cancellations … the 389 extra unnecessary offers" | **169** more detected (saving 845), **400** extra offers |
| Accuracy "from 0.8916 to 0.8566" | **0.8943 → 0.8562** |

**Suggested replacement for the first paragraph of cell 68:**
> Using the Bayes optimal threshold reduces the total cost from 2530 (obtained with the default threshold of 0.5) to 2085. Lowering the threshold makes the model classify more customers as at risk: the number of false negatives drops from 472 to 303, while the number of false positives rises from 170 to 570. Since each missed cancellation costs five times more than an unnecessary retention offer, detecting 169 more cancellations (saving 845) is worth more than the 400 extra unnecessary offers. On the other hand, accuracy decreases from 0.8943 to 0.8562. This shows that, when errors have different costs, the model with the highest accuracy is not necessarily the best one for the business: the decision threshold must be chosen according to the costs, not to the number of correct predictions.

### Cell 70: comparison of the two thresholds (vs output of cell 69)
| Text | Output |
|---|---|
| "The empirical threshold … is 0.122, **lower** than the theoretical Bayes threshold of 0.167" | **0.267, higher** |
| Calibrated with Bayes threshold "(2099)" | **2085** |
| Uncalibrated with empirical threshold "(2125)" | **2106** |
| Default threshold 0.5 "(2590)" | **2530** |

## 6.2 Methodological issues

### S1. The cost difference is over-interpreted (cell 70; finding A19 in the first review)
The Bayes and empirical approaches differ by 21 cost units (2085 vs 2106, about 1%), which is within sampling noise on 6,072 test instances. The sentence explaining the gap ("may be due to the fact that the calibrator is fitted on out-of-fold predictions…") is speculative. The reliability diagram gives a better, evidence-based explanation of why the two thresholds differ (see the rewrite below).

**Suggested replacement for the start of cell 70, up to "Each approach has its own advantages", which can stay:**
> The empirical threshold found on the uncalibrated model is 0.267, higher than the theoretical Bayes threshold of 0.167. This is consistent with the reliability diagram: between 0.2 and 0.45 the uncalibrated model overestimates the probability of cancellation, so a raw score of about 0.27 corresponds to a real cancellation rate close to 1/6. Both approaches lead to very similar results: the calibrated model with the Bayes threshold obtains the lowest total cost (2085), only slightly better than the uncalibrated model with the empirical threshold (2106), and both clearly improve on the default threshold of 0.5 (2530). The difference between the two approaches (21 cost units, about 1%) is small enough to be explained by sampling variability in the test set.

### S2. The calibrated model is also an ensemble (cells 64 / 66; finding A17 in the first review)
`CalibratedClassifierCV(cv=inner)` trains 5 copies of LightGBM, each on 80% of the training set, and averages their calibrated probabilities. Part of the difference between the calibrated and uncalibrated models may come from this averaging, not only from calibration. Add one sentence, for example at the end of the `CalibratedClassifierCV` paragraph in cell 64:
> Note that, with this approach, the calibrated model is actually an average of five calibrated LightGBM models, each trained on 80% of the training set, so part of the differences with the uncalibrated model may also come from this averaging.

### S3. Optional: tie the cost matrix to the data (cell 66)
The brief asks you to "define and justify a reasonable cost matrix". The current qualitative justification (a lost customer costs more than an incentive, and offers don't always work) is acceptable. It would be stronger with one number from the dataset, for example the mean *Lifetime_Value* (≈1,437) compared with a typical retention incentive. That would show why 5:1 is a conservative ratio.

### S4. Cosmetic: cost tables show counts as decimals (cells 67 and 69)
FP, FN and Total cost are printed as `170.0`, `472.0` and so on, because the table also contains the Accuracy column (a float). To show them as whole numbers:
```python
print(pd.DataFrame(cost_results).T.astype({"FP": int, "FN": int, "Total cost": int}))
```

## 6.3 Language and formatting

| Cell | Current | Suggested |
|---|---|---|
| 64 | The first paragraph and its formula are repeated almost word for word by the second paragraph | Delete the first paragraph ("Once the best model was selected (in our case, LightGBM)…") and its formula, and keep the second. |
| 66 | "So far every error had the same value, but in our problem not all of them should have it." | "So far all errors have been treated as equally costly, but in our problem they are not." |
| 66 | "With all of this, we now use the calibrated model…" | "We now use the calibrated model…" |
| 66 | "usually considered well calibrated" / "already quite well calibrated" | Covered by the suggested rewrite above. |
