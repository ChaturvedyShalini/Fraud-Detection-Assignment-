# Fraud Detection Project

## Project Description
This project aims to develop a machine learning model to predict fraudulent transactions for a financial company. The solution involves comprehensive data analysis, including data cleaning, exploratory data analysis (EDA), feature engineering, model selection and training, and model evaluation. The ultimate goal is to provide actionable insights for proactive fraud detection and prevention.

## Files in the Repository
- `Fraud.csv`: The primary dataset containing transaction records.
- `Data Dictionary.txt`: Provides a description of each column in the `Fraud.csv` dataset.
- `test.txt`: Outlines the business case, submission requirements, eligibility criteria, and candidate expectations for the project.
- `fraud_detection_solution.py`: A Python script containing the complete solution, from data loading and preprocessing to model training, evaluation, and an actionable plan.
- `fraud_detection_solution.ipynb`: An empty Jupyter Notebook file created during development. The final solution code is in `fraud_detection_solution.py` due to issues with automated `.ipynb` generation.

## Solution Overview
The `fraud_detection_solution.py` script covers the following steps:
1.  **Data Loading**: Loading the `Fraud.csv` dataset.
2.  **Data Cleaning & Preprocessing**: Checking for duplicates, handling categorical variables, and basic descriptive statistics.
3.  **Exploratory Data Analysis (EDA)**: Analyzing the distribution of fraudulent transactions, the relationship between transaction types and fraud, and the amount feature.
4.  **Feature Engineering**: Creating new features (`errorBalanceOrig`, `errorBalanceDest`) to enhance model performance.
5.  **Model Selection & Training**: Utilizing LightGBM, a gradient-boosting framework, and SMOTE (Synthetic Minority Over-sampling Technique) to address class imbalance.
6.  **Model Evaluation**: Assessing model performance using metrics such as classification report, confusion matrix, and ROC AUC score.
7.  **Variable Selection & Interpretation**: Identifying key features that contribute most to fraud prediction.
8.  **Actionable Plan**: Providing strategic recommendations for fraud prevention and methods to evaluate their effectiveness.

## How to Run the Solution

### Prerequisites
Ensure you have Python installed (preferably Python 3.9+).
You will need the following Python libraries. You can install them using pip:
```bash
pip install pandas numpy scikit-learn lightgbm imbalanced-learn seaborn matplotlib
```

### Execution Steps
1.  **Navigate to the project directory**:
    ```bash
    cd D:\fraud_detection
    ```
2.  **Run the Python script**:
    ```bash
    python fraud_detection_solution.py
    ```
    The script will print the analysis, model training progress, evaluation results, feature importances, and the actionable plan to the console.

### Viewing Visualizations (Optional - Jupyter Notebook)
The `fraud_detection_solution.py` script includes code for generating plots (e.g., distribution of fraud, fraud by type, amount boxplot, correlation heatmap). While the script will execute this code, the plots will only be displayed if run in an interactive environment like a Jupyter Notebook.

To view the visualizations:
1.  Open a Jupyter Notebook or JupyterLab instance in your project directory.
2.  Create a new notebook or open `fraud_detection_solution.ipynb`.
3.  Copy and paste the code sections from `fraud_detection_solution.py` into cells in the Jupyter Notebook and execute them.

## Key Findings and Recommendations (from `fraud_detection_solution.py`)
(These are printed by the script and are summarized here for quick reference)

**Key Findings:**
*   **Severe Class Imbalance**: The dataset has a significantly higher number of non-fraudulent transactions compared to fraudulent ones.
*   **Transaction Type and Fraud**: Fraudulent transactions are exclusively observed in `CASH_OUT` and `TRANSFER` types.
*   **Amount and Fraud**: Fraudulent transactions generally involve larger amounts.
*   **Balance Discrepancies**: Features like `errorBalanceOrig` and `errorBalanceDest` are crucial indicators of suspicious activity.

**Actionable Plan:**
1.  **Targeted Monitoring**: Focus monitoring efforts on `CASH_OUT` and `TRANSFER` transactions.
2.  **Anomaly Detection on Amounts**: Implement real-time flagging for transactions with unusually high `amount`, `errorBalanceOrig`, and `errorBalanceDest`.
3.  **Balance Integrity Checks**: Flag transactions where `oldbalanceOrg` becomes 0 and `newbalanceOrig` also becomes 0 after a high `amount` transfer/cash-out, especially if `errorBalanceOrig` is significant.
4.  **Threshold-based Blocking**: Consider blocking or holding `CASH_OUT` and `TRANSFER` transactions exceeding certain risk-based thresholds, particularly those involving new accounts or unusual patterns.
5.  **Continuous Monitoring & Feedback Loop**:
    *   Monitor flagged transactions and false positive rates.
    *   Track the actual fraud detection rate (recall).
    *   Measure the financial impact of prevented fraud.
    *   Collect customer feedback on false positives to refine rules and thresholds.
