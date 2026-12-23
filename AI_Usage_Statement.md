# AI Usage Statement – Assignment 1: Customer Cancellation Prediction

## Tool used

**Claude Opus 5.5 (Anthropic)**, through the Claude app. We used it as a tutor to understand the course material, as a coding and debugging assistant, as a reviewer of our notebook and as an English editor.

All the code was reviewed and run by us, and every number in the report comes from our own outputs.

## Where and for what purpose

| Part of the assignment | Use of AI | Purpose |
|---|---|---|
| Theory | Explanations of lecture slides: inner/outer evaluation, `GridSearchCV` and `refit`, Bayesian optimization and Optuna, bagging, boosting and stacking, calibration metrics (ECE) | Understanding concepts |
| 1. EDA and preprocessing | Help with the code of plots; help with how to treat invalid values (before the split) and where to impute (inside the pipelines, to avoid leakage) | Code and understanding concepts |
| 3. Basic methods | Initial suggestion for the HPO search ranges; advice on which parts of the code to parallelize to ensure reproducibility | Adequate search space, understanding the code |
| 4. Advanced methods | Meaning of the hyperparameters; initial suggestion for the HPO search ranges; suggestions on how to increase model performance | Adequate search space, understanding concepts and increasing model performance |
| 6. Calibration and costs | Help with code for the ECE, `CalibratedClassifierCV` and `TunedThresholdClassifierCV`; review of concepts like the cost matrix and the Bayes threshold | Code, understanding concepts |
| Whole report | Grammar and wording corrections of our English texts; debugging; general review | Editing, debugging and reviewing |

## How we checked the AI's output

The AI's output can generally be organized into three categories: methodological suggestions, code, and language corrections. Here's what we mean by each of these and how we checked their correctness:

- **Methodological**: Suggestions like the initial search space to utilize and which hyperparameters could be relevant for each model and our given dataset. We checked these in two ways. First, we compared the suggestions against the course slides and our knowledge of the subject to see if they were sensible. The second step was empirically testing if the suggestions were actually helping improve the model compared with the default model or the other models we had trained.

- **Code**: This front is where we leaned more on the AI, for purposes like understanding how a function or a method worked, or for debugging the code we had written. In this case the checks were mostly empirical: if we had asked it to solve a bug and the bug was solved and gave our expected output, we trusted the AI's output to be correct. Similarly, if the explanation of how a function worked matched what it was actually doing and what the documentation said, we trusted the explanation was correct. Our approach to bugfixing was not to ask the AI to *"Solve this bug"* but rather *"Explain to me what is the bug and how it could be solved"*. This way we ensured the changes we made to the code were only there for fixing the bug and were not altering the purpose of the code we had written.

- **Language**: When initially writing the report and the comments we generally made several language mistakes. We would have noticed these on a second reading, but asking the AI to find them for us seemed like a better use of our time. Before accepting any change, we manually checked that the AI's corrections actually made sense and were fixing a mistake in our writing.

## Representative examples

Prompts are quoted exactly as written.

### 1. Checking the Stacking code against the slides

- **Prompts:** *"When doing stacking, why do you use cv = inner for the default case? The slides don't use it."*
- **Output:** Claude's code passed `cv=inner` to `StackingClassifier`, which the example on slide 91 does not do. We had assumed that this parameter meant hyperparameter tuning, which should not happen in the default case. Claude explained that it is the internal cross-validation used to generate the out-of-fold predictions that train the meta-model (slide 89), and that scikit-learn applies 5 folds by default when it is omitted.
- **What we did:** we checked this against slides 89–93 and the documentation, and kept `cv=inner` so that the whole notebook uses the same partition and seed.

### 2. Choosing the gradient boosting method
We asked Claude to choose a gradient boosting library for our problem, questioned why XGBoost would not perform better, and asked for a justification based on our own results rather than general arguments.
- **Prompts:** *"Between LightGBM and XGBoost, why wouldn't XGBoost work better? Base your answer on my result and not in general facts"*
- **Output:** Claude recommended LightGBM. When questioned, it admitted that both libraries usually reach similar accuracies, so the choice could not be based on expected accuracy.
- **What we did:** we did not claim that LightGBM is more accurate. Instead, we based the choice on our own evidence: our categorical features are weak predictors, so CatBoost's main advantage (its handling of categorical variables) is not relevant here; we train on CPU, where LightGBM is faster than XGBoost; and our Optuna searches were already slow. For these reasons, LightGBM was a reasonable choice.

### 3. General review of the notebook
When we finished writing the notebook, we asked Claude to review the notebook and provide us with an .md file containing its findings.

- **Prompts:** *"Read the whole notebook and check for errors and inconsistencies. Write your findings in an .md in the Claude folder. Categorize them in 3 sets, language errors, methodological errors and inconsistencies between code output and written text. Ask any questions you may have before you begin"*
- **Output:** Claude created the review in a document as we asked. It found several language mistakes and inconsistencies between, for example, the output of the code and the numbers we quoted in the text, as a result of changes we had made in the code without reviewing the text.
- **What we did:** We manually checked the review Claude had produced and, for each suggested change, we either accepted it and implemented it ourselves, accepted it and told Claude to implement it (this was the case with the language corrections, for example), or rejected the suggestion.

### 4. Improving the advanced methods by adding feature selection
When we initially implemented the advanced methods (Bagging, Gradient Boosting and Stacking) we had chosen not to implement feature selection to cut down on optimization time. Seeing that the models were not taking too long to train and there could be room for performance improvement, we asked Claude if implementing feature selection like we had done with the basic methods could improve the models' performance.

- **Prompts:** *"Would adding feature selection significantly improve any of the advanced methods?"*
- **Output:** Claude answered that we probably wouldn't find many gains. Random Forest and LightGBM are already able to ignore weak features so they wouldn't gain much from outright removing them. Tuned Stacking depends on the performance of the other methods, and the only one which significantly benefits from feature selection is KNN, which already had feature selection implemented.
- **What we did:** We ended up implementing feature selection, contrary to Claude's advice. We did this for two reasons: consistency and empirical evidence. We had already implemented feature selection with the basic methods so we found it most fair to also implement it with the advanced ones. Once we implemented it, we found that the performance increased slightly in the best performing method, so we decided to keep it based on that empirical gain. 
