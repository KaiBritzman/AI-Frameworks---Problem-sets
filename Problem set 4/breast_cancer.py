import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, classification_report,confusion_matrix)

#loading dataset
breast_cancer = load_breast_cancer(as_frame=True)

df = breast_cancer.frame
print(df)

#applying EDA anlaysis

#display first 5 rows
print(df.head())

#check dataset dimensions
print(df.shape)

#check data types and missing values
print(df.info())

#check for missing values
print(df.isnull().sum())

#statistical summary
print(df.describe())

#check target distribution
print(df['target'].value_counts())

#correlation matrix
plt.figure(figsize=(15, 12))

sns.heatmap(df.corr(), cmap='coolwarm', annot=False)

plt.title('Breast Cancer Correlation Matrix')
plt.show()

#identifiying x and y variables
#independent variables
X = df.drop('target', axis=1)

#dependent variable
y = df['target']

print(X.head())
print(y.head())

#x variable contains 30 measurements used to precict the diagnosis, and y variable contains the actual diagnosis that this model is trying to predict

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#feature scaling as measurements have different numerical ranges
#using fit_transform for training and transform for testing data is needed to prevent test data leaking into training data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

#creating model

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

#using predict function for predictions on whehter each test is malignant or benign

y_pred = model.predict(X_test)

#display predictions
print("Predictions:", y_pred)

#compare predictions with actual results
comparison = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})

print(comparison.head(10))

#evaluating model


# Calculate performance metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

# Display results
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Detailed classification report
print(classification_report(
    y_test,
    y_pred,
    target_names=['Malignant', 'Benign']
))

# Confusion matrix
print(confusion_matrix(y_test, y_pred))

#Scikit-learn labels malignant as 0 and benign as 1 therefore the default precision and recall calculations above treat benign as the positive class