RBI Interest Rate Prediction System

Using Python and Machine Learning

1. Project Overview

The RBI Interest Rate Prediction System is a machine learning-based project developed using Python to analyze historical Reserve Bank of India (RBI) interest rate data and predict the next Marginal Cost of Funds Based Lending Rate (MCLR) value.

The project uses historical financial data, data preprocessing, feature engineering, and machine learning algorithms to identify patterns and generate predictions.

An interactive dashboard developed using Streamlit presents the historical trends, model performance, and predicted MCLR value.

2. Problem Statement

Historical RBI interest rate data contains valuable information about changes in lending rates and other financial indicators. Analyzing this data manually can make it difficult to identify patterns and estimate future MCLR values.

This project addresses the problem by using data analysis and machine learning techniques to study historical interest rate trends and generate an estimated MCLR prediction.

3. Project Objectives

- Analyze historical RBI interest rate data.
- Perform data cleaning and preprocessing.
- Explore patterns and trends in financial data.
- Create relevant features for machine learning.
- Train and evaluate machine learning models.
- Predict the next MCLR value.
- Visualize results through an interactive dashboard.

4. Technologies Used

Technology| Purpose
Python| Main programming language
Pandas| Data manipulation and analysis
NumPy| Numerical operations
Scikit-learn| Machine learning and model evaluation
Streamlit| Interactive web dashboard
Joblib| Saving and loading trained models

5. Dataset Description

The project uses historical RBI ratios and interest rate data.

The dataset contains financial indicators such as:

- Cash Reserve Ratio (CRR)
- Statutory Liquidity Ratio (SLR)
- Policy Repo Rate
- Reverse Repo Rate
- Bank Rate
- Base Rate
- Term Deposit Rate
- Savings Deposit Rate
- Call Money Rate
- Treasury Bill Yield
- MCLR Average

The dataset is used to analyze historical trends and prepare input features for machine learning.

6. Data Preprocessing and Feature Engineering

The following steps were performed:

1. Loaded the historical dataset using Pandas.
2. Inspected the dataset structure and columns.
3. Converted date values into the appropriate date format.
4. Sorted records chronologically.
5. Created lag features to use previous observations as model inputs.
6. Created the target variable using the next MCLR observation.
7. Removed rows containing missing values created during feature engineering.
8. Prepared the dataset for model training and evaluation.

Important Features

- MCLR Lag 1
- Repo Rate Lag 1
- Term Deposit Lag 1

These features help the model use previous financial observations when predicting the next MCLR value.

7. Machine Learning Models

The project evaluates the following approaches:

Linear Regression

A supervised machine learning algorithm used to identify the relationship between input financial indicators and the target MCLR value.

Random Forest Regression

An ensemble learning algorithm that combines multiple decision trees to generate predictions.

Persistence Baseline

A simple reference approach that uses the latest available MCLR value as the prediction for the next observation.

8. Model Evaluation

The models are evaluated using the following performance metrics:

Metric| Description
MAE| Mean Absolute Error
RMSE| Root Mean Squared Error
R² Score| Coefficient of Determination

The project also uses chronological train-test splitting and TimeSeriesSplit cross-validation to evaluate model performance while respecting the time order of observations.

9. Streamlit Dashboard

The project includes an interactive dashboard developed using Streamlit.

Dashboard Features

- Dataset overview
- Total number of records
- Average MCLR value
- Latest MCLR value
- Historical MCLR trend visualization
- Machine learning model comparison
- Model evaluation metrics
- Predicted next MCLR value

10. Prediction Result

The developed Linear Regression model generated the following prediction:

Predicted Next MCLR: 7.669%

The prediction is based on historical data and the trained machine learning model.

Disclaimer: This is an experimental machine learning estimate for academic purposes. It is not an official RBI announcement or an actual forecast issued by the Reserve Bank of India.

11. Installation and Execution

Prerequisites

- Python installed on your system.
- Basic knowledge of Python.
- Required project files downloaded from this repository.

Step 1: Clone the Repository

git clone https://github.com/Rohini23-R/RBI-Interest-Rate-Prediction.git

Step 2: Navigate to the Project Folder

cd RBI-Interest-Rate-Prediction

Step 3: Install Required Libraries

pip install pandas numpy scikit-learn streamlit joblib

Step 4: Run the Streamlit Application

streamlit run app.py

The application will open in your web browser.

12. Project Structure

RBI-Interest-Rate-Prediction/
│
├── app.py
├── main.py
├── eda.py
├── feature_engineering.py
├── date_check.py
│
├── cleaned_rbi_data.csv
├── Ratios_and_Rates.csv
│
├── final_rbi_model.pkl
├── model_features.pkl
├── model_evaluation.pkl
│
└── README.md

13. Conclusion

The RBI Interest Rate Prediction System demonstrates how Python, data analysis, and machine learning can be used to analyze historical financial data and estimate the next MCLR observation.

The project provides practical experience in data preprocessing, exploratory data analysis, feature engineering, machine learning model evaluation, and interactive dashboard development.

14. Author

Rohini R

B.Tech – Information Technology

GitHub: "Rohini23-R" (https://github.com/Rohini23-R)

---

Developed as a Python and Machine Learning project for academic and learning purposes.
