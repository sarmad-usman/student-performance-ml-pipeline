# Student Pass/Fail Prediction

Name: Muhammad Sarmad Usman 

Trainee ID: TRN-2026-000296

Module 03 - Machine Learning project

This project predicts if a student passes (`passed` = 1) or fails (0) from study habits. I used pandas, scikit-learn pipelines, joblib and Streamlit, the same tools we learned in the Module 03 slides.

The data is synthetic classroom data. The predictions are only a demo and must not be used to judge or penalize real students.

## Files

- `Student_PassFail_Prediction.ipynb` - the full notebook (run it top to bottom)
- `student_learning.csv` - the dataset (280 rows)
- `new_student_records.csv` - new records to predict (see the note below)
- `new_student_predictions.csv` - predictions from the loaded pipeline
- `student_pass_pipeline.joblib` - saved pipeline (preprocessing + model)
- `evaluation_summary.txt` - results and error analysis in short form
- `app.py` - Streamlit app
- `requirements.txt` - libraries
- `MODEL_CARD.md` - short model card

## How to run

1. `pip install -r requirements.txt`
2. Open the notebook in Jupyter or Colab and run all cells. It saves the pipeline and the other output files in its own folder. Nothing is downloaded.
3. Start the app from a terminal in the same folder: `streamlit run app.py`

Note: I did not have the official `new_student_records.csv`, so the notebook makes a small example file with the same 5 feature columns if the file is missing. If you have the official file, put it in the folder before running the prediction cell.

If the app gives an error while loading the model, run the notebook again. joblib files can break when the scikit-learn version is different.

## What I did

1. **Inspect:** looked at rows, dtypes, missing values (none) and the target (56% fail, 44% pass).
2. **Features:** `hours_studied`, `attendance`, `practice_tests`, `sleep_hours`, `study_method`. I removed `final_score` because the rule `final_score >= 62` gives every pass/fail correctly, so it leaks the answer.
3. **Split:** 80/20 with `stratify=y` and `random_state=42` (224 train, 56 test).
4. **Preprocessing:** `ColumnTransformer` with imputer + scaler for the numbers and imputer + OneHotEncoder for `study_method`, inside a `Pipeline`.
5. **Models:** `DummyClassifier` as baseline, then `LogisticRegression` and `RandomForestClassifier`, each tuned with `GridSearchCV` (cv=3) on the training data only.
6. **Evaluation:** same test set for all three models. I kept the model with the best cross-validation F1 from training, not the best test score.
7. **Save and reload:** `joblib.dump` / `joblib.load` on the whole pipeline, then predicted the new records without retraining.
8. **App:** Streamlit form with sliders and a method selector, a Predict button and the predicted class.

## Results (test set, 56 students)

| Model | Accuracy | F1 |
|---|---|---|
| Dummy baseline | 0.554 | 0.00 |
| Logistic Regression | 0.750 | 0.72 |
| Random Forest (final) | 0.786 | 0.75 |

Final model confusion matrix: 26 true fail, 5 false pass, 7 false fail, 18 true pass.

Most of the wrong predictions are students close to the pass mark. `hours_studied` is the most important feature.

## Limitations

- Only 280 synthetic students and 5 features.
- The test set is small, so the scores can change a lot with a different split.
- The model can be wrong for any single student, so a person should review its output.
- I could not check fairness between groups because the data has no group columns.

## Responsible use

Use it only for learning. It should never be used to grade, label or punish a real student.
