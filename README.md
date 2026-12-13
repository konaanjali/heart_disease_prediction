Live demo: https://heartdiseaseprediction-yytsk5keac4qq5pczp3fof.streamlit.app/
                            
              ❤️ Heart Disease Prediction

An end-to-end machine learning project that predicts the likelihood of heart disease from patient clinical data, with a web app built in Streamlit.
-
⚠️ Disclaimer: This is a learning project. It is not a medical device and must not be used for diagnosis or treatment decisions. Always consult a qualified doctor.

Overview

The project covers the full machine learning workflow:

Exploratory data analysis (EDA)
Data cleaning and a leakage-free preprocessing pipeline
Comparison of several classification models with cross-validation
Hyperparameter tuning
Final evaluation on a held-out test set
Decision threshold selection (prioritizing recall)
Model explanation with permutation importance
Deployment as an interactive Streamlit app

Dataset

Heart Failure Prediction dataset from Kaggle: 918 patient records with 11 features and one target. Please check the dataset page for its license and citation requirements.

Feature	Description
Age	Age in years
Sex	M / F
ChestPainType	TA (typical angina), ATA (atypical angina), NAP (non-anginal pain), ASY (asymptomatic)
RestingBP	Resting blood pressure (mm Hg)
Cholesterol	Serum cholesterol (mg/dl)
FastingBS	Fasting blood sugar > 120 mg/dl (1 = yes, 0 = no)
RestingECG	Normal, ST (ST-T wave abnormality), LVH (left ventricular hypertrophy)
MaxHR	Maximum heart rate achieved
ExerciseAngina	Exercise-induced angina (Y / N)
Oldpeak	ST depression induced by exercise
ST_Slope	Slope of the peak exercise ST segment: Up, Flat, Down
HeartDisease	Target: 1 = heart disease, 0 = normal

Methodology

Data cleaning

Impossible values (Cholesterol = 0, RestingBP = 0) are treated as missing.
Duplicate rows are removed.

Preprocessing (inside a scikit-learn Pipeline to prevent data leakage)

The data is split into train and test sets before any learning step, using a stratified split.
Numeric features: standard scaling, then KNN imputation of missing values.
Categorical features: one-hot encoding.

Modeling

Models compared with 5-fold stratified cross-validation: Logistic Regression, KNN, SVM, Decision Tree, Random Forest and Gradient Boosting.
Metrics: accuracy, precision, recall, F1 and ROC-AUC.
Hyperparameters tuned with RandomizedSearchCV.
The best model is chosen on cross-validated ROC-AUC. The test set is used only once, for final evaluation.

Threshold selection

In medical screening, missing a sick patient is worse than a false alarm. The decision threshold is chosen using cross-validated predictions on the training data to reach about 90% recall.

Explainability

Permutation importance is used to show which features the model relies on most.

Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · joblib · Streamlit

Limitations
The dataset is small (918 patients), so results can vary and may not generalize.
The data comes from a limited set of hospitals and may not represent all populations.
The model finds statistical patterns and does not establish causes.
It has not been validated on external data or in a clinical setting.
Future improvements
Compare XGBoost, LightGBM and CatBoost.
Add SHAP explanations for individual predictions in the app.
Validate on an independent heart disease dataset.
Check probability calibration.
Author

Anjali Konaa GitHub · [www.linkedin.com/in/anjalikona99]
