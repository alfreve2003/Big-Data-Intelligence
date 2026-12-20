# AI Usage Statement – Assignment 1: Customer Cancellation Prediction

## Tool used

**Claude Opus 5.5 (Anthropic)**, through the Claude app. We used it as a tutor to understand the course material, as a coding and debugging assistant, as a reviewer of our notebook and as an English editor.

All the code was run by us, and every number in the report comes from our own outputs.

## Where and for what purpose

| Part of the assignment | Use of AI | Purpose |
|---|---|---|
| Theory | Explanations of lecture slides: inner/outer evaluation, `GridSearchCV` and `refit`, Bayesian optimization and Optuna, bagging, boosting and stacking, calibration metrics (ECE) | Understanding concepts |
| 1. EDA and preprocessing | Help with the code of plots; help with how to treat invalid values (before the split) and where to impute (inside the pipelines, to avoid leakage) | Code and understanding concepts |
| 3. Basic methods | Initial suggestion for the HPO search ranges; a written review of the whole section against the assignment | Review, justification |
| 4. Advanced methods | Meaning of the hyper-parameters; initial suggestion for the HPO search ranges; debugging | Understanding concepts, debugging |
| 6. Calibration and costs | Help with code for the ECE, `CalibratedClassifierCV` and `TunedThresholdClassifierCV`; review about concepts like the cost matrix and the Bayes threshold | Code, understanding concepts |
| Whole report | Grammar and wording corrections of our English texts | Editing |

## How we checked the AI's output

We checked every suggestion against the course slides, the assignment statement and our own results before using it. The review of Section 3 is a good illustration. Claude produced a list of issues, each with the exact cell to change and a proposed replacement: text that contradicted the shallow tree plot, numbers in the text left over from earlier runs, a best model that was hard-coded instead of chosen by the inner evaluation, and Optuna runs in parallel (`n_jobs=-1`), which are not fully reproducible. Some of these comments were about our use of AI itself: the review pointed out that "we asked Claude for an appropriate search space" is not a justification of the search ranges. For this reason, the notebook justifies each range on its own terms, and the AI's role is reported only in this statement.

## Representative examples

Prompts are quoted exactly as written.

### 1. Checking the Stacking code against the slides

- **Prompts:** *"When doing stacking, why do you use cv = inner for the default case? The slides don't use it."*
- **Output:** Claude's code passed `cv=inner` to `StackingClassifier`, which the example on slide 91 does not do. We had assumed that this parameter meant hyper-parameter tuning, which should not happen in the default case. Claude explained that it is the internal cross-validation used to generate the out-of-fold predictions that train the meta-model (slide 89), and that scikit-learn applies 5 folds by default when it is omitted.
- **What we did:** we checked this against slides 89–93 and kept `cv=inner`, so that the whole notebook uses the same partition and seed.


### 2. Choosing the gradient boosting method
We asked Claude to choose a gradient boosting library for our problem, questioned why XGBoost would not perform better, and asked for a justification based on our own results rather than general arguments.
- **Prompts:** *"Between LightGBM and XGBoost, why wouldn't XGBoost work better? Base your answer on my result and not in general facts*
- **Output:** Claude recommended LightGBM. When questioned, it admitted that both libraries usually reach similar accuracies, so the choice could not be based on expected accuracy.
- **What we did:** we did not claim that LightGBM is more accurate. Instead, we based the choice on our own evidence: our categorical features are weak predictors, so CatBoost's main advantage (its handling of categorical variables) is not relevant here; we train on CPU, where LightGBM is faster than XGBoost; and our Optuna searches were already slow. For these reasons, LightGBM was a reasonable choice.


