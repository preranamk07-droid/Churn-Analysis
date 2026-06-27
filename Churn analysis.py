#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# Customer Churn Analysis
# problem Statement ==> 
# Objective :-Analyzing the telecme data to understand about customer churn and to generate business insights
#     1)Understand customer behaviour
#     2)Understanding the pattern of churn
#     3)Presentating data in understandable format
#     4)Providing solution to it 


# In[2]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_style("whitegrid")


# In[4]:


df = pd.read_csv(r"C:\Users\LENOVO\Desktop\Churn analysis\churndata.csv")


# In[4]:


df.head #gives first five numbered entities


# In[6]:


df.tail #last five entities 


# In[8]:


df.shape #rows and columns numbers


# In[11]:


df.columns


# In[12]:


df.info() #gives column names with null values and data type


# In[13]:


df.describe() #gives all the numerical values 


# In[14]:


df["Churn"].value_counts() #churn values 


# In[15]:


df.isnull().sum() #checking for null values 


# In[16]:


df.duplicated().sum() #checking for duplicate values 


# In[18]:


df.dtypes


# In[7]:


df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce") #changing data type of specific entity to float


# In[20]:


df.info()


# In[21]:


df["gender"].unique()
df["Contract"].unique()
df["PaymentMethod"].unique()


# In[5]:


df.to_csv("cleaned_churn_data.csv", index=False)


# In[23]:


df["Churn"].value_counts(normalize=True) * 100


# In[24]:


import seaborn as sns
sns.countplot(x="Churn", data=df) #counts the data of churn


# In[25]:


sns.histplot(df["tenure"], kde=True) #histplot to get the curve shape for uderstanding the patterns 


# In[26]:


sns.histplot(df["MonthlyCharges"], kde=True)


# In[27]:


sns.histplot(df["TotalCharges"], kde=True)


# In[28]:


sns.boxplot(x=df["MonthlyCharges"]) # to check the outliers


# In[29]:


sns.countplot(x="Contract", data=df)


# In[30]:


sns.countplot(x="Contract", hue="Churn", data=df)


# In[31]:


plt.savefig("contract_vs_churn.png")


# In[6]:


sns.boxplot(x="Churn", y="tenure", data=df)


# In[7]:


# if there is more tenure less chances of churn and vice a versa


# In[8]:


sns.boxplot(x="Churn", y="MonthlyCharges", data=df)


# In[9]:


# less the monthly charges less will be churn and if the monthly charges aree more the churn will be more 
# so company should range their charges between 30-90


# In[10]:


sns.countplot(x="Contract", hue="Churn", data=df)


# In[11]:


# here month - month has highest churn so company mostly should encourage customerfor long term contract 


# In[13]:


sns.countplot(x="InternetService", hue="Churn", data=df)


# In[14]:


sns.countplot(x="PaymentMethod", hue="Churn", data=df)


# In[16]:


numeric_df = df.select_dtypes(include=['int64', 'float64'])

corr = numeric_df.corr()

sns.heatmap(corr, annot=True, cmap="coolwarm") #to identify pattern


# In[6]:


df.groupby("Churn")["MonthlyCharges"].mean()


# In[9]:


# After your EDA, use THIS instead:

df_model = df.copy()

# FIRST: Separate features and target (BEFORE get_dummies)
y = df_model['Churn']
X = df_model.drop('Churn', axis=1)

# THEN: Encode target variable
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(y)  # Converts 'Yes'/'No' to 1/0

# THEN: Handle categorical variables in X only
X = pd.get_dummies(X, drop_first=True)

# Print info (NO .head() for numpy arrays)
print("First 5 features:")
print(X.head())  # This works - X is still a DataFrame

print("\nFirst 5 target values:")
print(y[:5])  # Use [:5] instead of .head() for numpy arrays

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nTarget classes: {np.unique(y)}")  # Shows [0, 1]

# NOW do the train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"\nTraining set: {X_train.shape}")
print(f"Test set: {X_test.shape}")


# In[12]:


get_ipython().system('pip install xgboost')


# In[13]:


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Model 1: Logistic Regression
print("=" * 50)
print("LOGISTIC REGRESSION")
print("=" * 50)
lr = LogisticRegression(random_state=42)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_lr):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_lr):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_lr):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_lr):.4f}")

# Model 2: Random Forest
print("\n" + "=" * 50)
print("RANDOM FOREST")
print("=" * 50)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_rf):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_rf):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_rf):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_rf):.4f}")

# Model 3: XGBoost
print("\n" + "=" * 50)
print("XGBOOST")
print("=" * 50)
xgb = XGBClassifier(random_state=42, verbosity=0)
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_xgb):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_xgb):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_xgb):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_xgb):.4f}")


# In[14]:


from sklearn.metrics import confusion_matrix, classification_report

# Confusion Matrix for best model (let's say Random Forest)
cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Random Forest')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# Classification Report
print(classification_report(y_test, y_pred_rf))

# Feature Importance (Random Forest)
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance, x='Importance', y='Feature')
plt.title('Top 10 Most Important Features')
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()


# In[17]:


from sklearn.model_selection import GridSearchCV

# Tune Random Forest
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5)
grid_search.fit(X_train, y_train)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_:.4f}")

# Best model predictions
best_rf = grid_search.best_estimator_
y_pred_best = best_rf.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_best):.4f}")


# In[21]:


os.getcwd()


# In[20]:


import os


# In[22]:


from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle

# Assuming you already have X_train, X_test, y_train, y_test from before

# Train Random Forest (best model)
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf.fit(X_train, y_train)

# Check accuracy
from sklearn.metrics import accuracy_score
y_pred = rf.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# SAVE the model
pickle.dump(rf, open('churn_model.pkl', 'wb'))
print("✅ Model saved as 'churn_model.pkl'")

# ALSO save the scaler (important!)
pickle.dump(scaler, open('scaler.pkl', 'wb'))
print("✅ Scaler saved as 'scaler.pkl'")


# In[ ]:




