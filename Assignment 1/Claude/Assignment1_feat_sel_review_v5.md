# Review of `Assignment 1 with feat_sel.ipynb`, version 5: problems still standing

Reviewed on 2026-12-22 against the notebook as currently saved, and against the brief. The notebook was not modified. Only problems that are still open are listed.

**Cell numbers** count from 0 and include markdown cells: title 0, imports 1, §1 2–23, §2 24–30, §3 31–41, §4 42–53, §5 54–64, §6 65–71.

**State of the run:** the notebook has been fully rerun. Execution counts go from 88 to 122 in order, with no gaps, and `final_model_lightgbm.joblib` and `predictions_competition.csv` were regenerated (17:21). This resolves the following points from v4:
- **P1 (full rerun): done.** Tuned Stacking is now built with the current Random Forests. The final model's training time is printed (410.1 s), and the cost tables show integers.
- **P3 (reproducibility): confirmed.** Every inner score is identical to the previous run, including the Random Forests search that had been run on its own (0.8844), so the A4 fix works. Only the times change (see section 2).
- **P2 (§5.3 commentary): written.** The remaining problems with it are listed below.
- **Section 6:** every number quoted in the text matches the new outputs.

---

## 1. Methodological issues

### M1. §5.3: the reason given for the optimistic right end is not quite right (cell 62)
Cell 62 now says the right end of the curve "is slightly overestimating [the performance] given the parameters where optimized for models that size". Being tuned for that size only means the hyper-parameters suit that size. On its own, that doesn't make the estimate optimistic. The optimism comes from **selection bias**: Optuna chose the hyper-parameters on the same `inner` folds that `learning_curve` uses, so the last validation point (≈0.890) reproduces the inner accuracy of Optuna LightGBM (0.8908), which has the same bias.

**Suggested fix**, replacing the second half of that sentence:
> …while the right end slightly overestimates it, because the hyper-parameters were selected using these same cross-validation folds.

The last sentence ("conducting HPO at this stage would only make the curves look flatter") then follows naturally and can stay.

### M2. Optional: make the conclusion in cell 64 more precise
- **"Both the training and the CV metrics are slowly reaching a plateau".** This is true of the training curve. The validation curve is still rising slightly at the end, from about 0.887 to 0.890 over the last ~3,000 instances, so "are approaching a plateau" is more accurate. Quoting that figure would also support "only small increases in performance".
- **"Training the final model on the complete dataset should help reduce this gap as much as possible".** "As much as possible" overstates it. The final model is trained on 20,240 instances instead of ~11,300, which should narrow the gap of about 0.03 somewhat, but not close it. Suggested wording: "should help reduce this gap a little".

---

## 2. Inconsistencies between output and text

All the **scores** quoted from §3 onwards match the new outputs, except the three marked with † below. The **times** in §3 and §4 are a different matter: they change from run to run, and the text still quotes those of earlier runs. Two ways to fix this:
- (a) Update them to the values below.
- (b) Round them, e.g. "about 3 minutes" for the Random Forests search, or "around 20–30 s" for Random Search. This way, a future rerun won't make them stale again. (b) is safer if you plan to run the notebook again before handing it in.

| Cell | Text says | Output shows |
|---|---|---|
| 35 | Default Tree training time "0.22 s" | **0.20 s** (0.2006) |
| 41 | Random Search "22.3 s for the Tree … 28.1 s for KNN" | **21.7 s** and **28.6 s** |
| 41 | Optuna "(109.2 s and 105.9 s)" | **109.6 s** and **107.8 s** |
| 41 | Successive Halving "(13.8 s and 15.5 s)" | **14.5 s** and **17.1 s** |
| 47 | "the Random Forests search alone already took around 158 seconds" | **180 s** |
| 53 | † Random Forests "from 0.8727 to 0.8834 in accuracy (+1.1 points)" | 0.8727 → **0.8844 (+1.2)** |
| 53 | Random Forests training time "from 0.2 seconds to 158.4 seconds" | 0.2 s → **180.0 s** |
| 53 | LightGBM training time "from 0.14 seconds to 204.5 seconds" | **0.19 s** → **209.8 s** |
| 53 | † Tuned Stacking F1 "0.8846" | **0.8847** |
| 58 | † Tuned Stacking outer accuracy "0.8930 vs 0.8893" | **0.8931** vs 0.8893 |

Checked and correct: the §3.1 tree conclusions, all inner scores and best hyper-parameters in §3.4, the §4 accuracy gains of LightGBM and Stacking, the §5.1 LightGBM comparison (0.8946 vs 0.8905; 0.8921 vs 0.8878), the §5.2 interval (0.8867–0.9020, point estimate 0.8946), and all of §6.

---

## 3. Language and consistency

| Cell | Current | Suggested |
|---|---|---|
| 0 | "Customer **Cancelation** Prediction" | "Customer **Cancellation** Prediction". The brief spells it this way, and American English also uses "cancellation" (only "canceled" drops the second *l*). |
| 21 | "For example, Canceled customers abandon more carts" | "For example, **canceled** customers abandon more carts" |
| 54 | "we will use Bootstrap on the test set" | "bootstrap" (lower case; also in the comment "Bootstrap CIs" in cell 55) |
| 58 | "have significant overlap in their CIs" | "have a large overlap in their CIs". "Significant" suggests a statistical test. |
| 59 | "This dataset has no labels, so its performance cannot be measured on it." | "…so **the model's** performance cannot be measured on it." ("its" reads as the dataset's performance) |
| 62 | "Note the model used here is the one trained only on the training set" | "Note **that** the model used here is the one **tuned** only on the training set". `learning_curve` refits the model at every size, so what is reused is its configuration, not the trained model. |
| 62 | "built using cross-validation the training set" | "built using cross-validation **on** the training set" |
| 62 | "hyperameters" | "hyper-parameters" (the spelling used in the rest of the notebook) |
| 62 | "the performance a model trained on a set of that size could achieve" | "the performance **that** a model trained on a set of that size could achieve" |
| 62 | "the parameters **where** optimized for models that size" | "**were** optimized for models **of** that size" (or use the rewording in M1) |
| 62 | "the right end of the curve" | "the right end of the **curves**", matching "the left end of the curves" earlier in the sentence |
| 64 | "performace" (×2) | "performance" |
