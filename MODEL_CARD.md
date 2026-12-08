# Model Card

**Model:** Student Pass/Fail classifier (Random Forest inside a scikit-learn Pipeline)
**Author:** Muhammad Sarmad Usman (TRN-2026-000296)
**Saved as:** `student_pass_pipeline.joblib`

## Purpose
A teaching demo for Module 03. It predicts whether a student passes (1) or fails (0).
It is not meant for real decisions about students.

## Data
- `student_learning.csv`, 280 synthetic students, no missing values
- 44% passed, 56% failed
- Inputs: `hours_studied`, `attendance`, `practice_tests`, `sleep_hours`, `study_method` (self / group / video)
- Left out: `final_score`, because the rule `final_score >= 62` reproduces `passed` exactly (leakage)

## How it was built
- 80/20 stratified split, `random_state=42`
- Preprocessing: SimpleImputer, StandardScaler, OneHotEncoder in a ColumnTransformer
- Compared a DummyClassifier baseline, Logistic Regression and Random Forest
- Tuned with GridSearchCV (cv=3) on the training set only; final model chosen by CV F1

## Performance (56 test students)

| Model | Accuracy | F1 |
|---|---|---|
| Dummy baseline | 0.554 | 0.00 |
| Logistic Regression | 0.750 | 0.72 |
| Random Forest (final) | 0.786 | 0.75 |

Confusion matrix of the final model: TN=26, FP=5, FN=7, TP=18.

## Limitations
- Synthetic data, so results may be very different on real students.
- Small dataset and a small test set, so the scores are only a rough estimate.
- Many mistakes are students near the pass mark.
- Only 5 inputs; things like teaching quality, health or access to resources are not included.
- Fairness could not be checked because there are no group columns.

## Should not be used for
- Grading, ranking or labelling real students
- Any decision that affects a student without a person reviewing it

## Responsible use
Predictions should only support students, never punish them. Do not add names or private personal data to this kind of model. A human should always review a prediction.
