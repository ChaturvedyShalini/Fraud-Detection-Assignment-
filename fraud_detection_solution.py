import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
import warnings

warnings.filterwarnings('ignore')

# --- 1. Data Loading ---
print("--- Data Loading ---")
df = pd.read_csv('Fraud.csv')
print("Dataset loaded successfully. Shape:", df.shape)
print("Head of the dataset:\n", df.head())
print("\nInfo of the dataset:")
df.info()

# --- 2. Data Cleaning & Preprocessing ---
print("\n--- Data Cleaning & Preprocessing ---")

# Check for duplicate rows
print("\nNumber of duplicate rows:", df.duplicated().sum())

# Descriptive statistics for outlier detection
print("\nDescriptive statistics of numerical features:\n", df.describe())

# Feature Engineering
df['errorBalanceOrig'] = df['newbalanceOrig'] + df['amount'] - df['oldbalanceOrg']
df['errorBalanceDest'] = df['oldbalanceDest'] + df['amount'] - df['newbalanceDest']
print("\nNew features 'errorBalanceOrig' and 'errorBalanceDest' created.")
print("Head of the dataset with new features:\n", df.head())

# --- 3. Exploratory Data Analysis (EDA) Insights ---
# (Visualizations and detailed analysis would typically be done in a notebook environment)
print("\n--- Exploratory Data Analysis (EDA) Insights ---")
print("Distribution of 'isFraud':\n", df['isFraud'].value_counts())
print("Fraudulent transactions by type:\n", df.groupby('type')['isFraud'].sum())
print("Observations: Highly imbalanced dataset. Fraud occurs only in CASH_OUT and TRANSFER types.")

# --- 4. Model Selection & Training ---
print("\n--- Model Selection & Training (LightGBM with SMOTE) ---")

# Drop non-essential columns for modeling
X = df.drop(columns=['isFraud', 'nameOrig', 'nameDest', 'isFlaggedFraud'])
y = df['isFraud']

# One-hot encode the 'type' column
X = pd.get_dummies(X, columns=['type'], drop_first=True)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print(f"Original training set size: {X_train.shape[0]} samples (Fraud: {y_train.sum()})")

# Handle class imbalance using SMOTE on training data
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print(f"Resampled training set size: {X_train_res.shape[0]} samples (Fraud: {y_train_res.sum()})")

# Scale numerical features (optional but good practice for tree-based models sometimes helps stability)
scaler = StandardScaler()
numerical_cols = ['step', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'errorBalanceOrig', 'errorBalanceDest']
X_train_res[numerical_cols] = scaler.fit_transform(X_train_res[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
print("Numerical features scaled.")

# Train the LightGBM model
lgbm = lgb.LGBMClassifier(random_state=42, n_estimators=1000, learning_rate=0.05, num_leaves=31, n_jobs=-1)
lgbm.fit(X_train_res, y_train_res)
print("LightGBM model trained successfully.")

# --- 5. Model Evaluation ---
print("\n--- Model Evaluation ---")
y_pred = lgbm.predict(X_test)
y_pred_proba = lgbm.predict_proba(X_test)[:, 1]

print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nROC AUC Score:", roc_auc_score(y_test, y_pred_proba))

# --- 6. Variable Selection & Interpretation ---
print("\n--- Variable Selection & Interpretation ---")
feature_importances = pd.DataFrame({'feature': X.columns, 'importance': lgbm.feature_importances_}).sort_values('importance', ascending=False)
print("\nTop 10 Feature Importances:\n", feature_importances.head(10))

# --- 7. Actionable Plan ---
print("\n--- Actionable Plan ---")
print("Based on the model and EDA:")
print("1. Focus on 'CASH_OUT' and 'TRANSFER' transaction types, as these are the only types where fraud was observed.")
print("2. Implement real-time monitoring for transactions with unusually high 'amount', 'errorBalanceOrig', and 'errorBalanceDest' as these features are highly indicative of fraud.")
print("3. Flag transactions where 'oldbalanceOrg' becomes 0 and 'newbalanceOrig' also becomes 0 after a high 'amount' transfer/cash-out, particularly if 'errorBalanceOrig' is significant.")
print("4. Further investigate transactions where the 'errorBalanceOrig' or 'errorBalanceDest' are significantly non-zero, as these indicate inconsistencies in balance updates.")
print("5. Consider blocking or holding 'CASH_OUT' and 'TRANSFER' transactions that exceed a certain threshold (derived from risk analysis and business rules) and involve new accounts or unusual patterns.")
print("\nTo determine if these actions work:")
print("1. Monitor the number of flagged transactions and the false positive rate. The goal is to flag true fraud without inconveniencing too many legitimate users.")
print("2. Track the actual fraud detection rate (recall) over time. If new fraud patterns emerge, the model may need retraining or rule adjustments.")
print("3. Measure the financial impact of prevented fraud. This is the ultimate metric for the effectiveness of the fraud detection system.")
print("4. Regularly collect feedback from customers regarding false positives to fine-tune thresholds and rules, improving user experience.")
