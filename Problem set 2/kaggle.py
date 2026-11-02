# THIS FIRST PART COVERS DATA PREPROCESSING FOR THE PREDICTIVE MODEL

# TASK 1: importing the correct libraries and data set
import sklearn
from sklearn import preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

df = pd.read_csv("Problem set 2/train.csv")
df2 = pd.read_csv("Problem set 2/test.csv")

# TASK 2: identifing dependenet and idependent variables. We need to drop "ID" as its just an identifier and "SalePrice" as thats what we need to work out
# the independent variable is "X", which is all the variables excluding "ID" and "SalesPrice"
# the dependent variable is "SalePrice" as thats the variable we want to predict
X = df.drop(columns=["Id", "SalePrice"])
y = df["SalePrice"]

# TASK 3: 
# separate numerical and categorical columns
numerical_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(include="object").columns

# replace missing numerical values with the median
X[numerical_cols] = X[numerical_cols].fillna(
    X[numerical_cols].median()
)

# replace missing categorical values with the most frequent category
for col in categorical_cols:
    X[col] = X[col].fillna(X[col].mode()[0])

#TASK 4:
#converting categorical values to numerical for the model
X = pd.get_dummies(X, drop_first=False, dtype=int)

print(X.head())

#TASK 5:
#using feature scaling make sure all features contribute equally to the model
#using the "StandardScaler" method

# Select numerical columns
numerical_cols = X.select_dtypes(include=np.number).columns

# Create the scaler
scaler = StandardScaler()

# Scale the numerical columns
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

#TASK 6:

#looking at the datasets structure
print(df.head())

print(df.info())

print(df.describe())

print(df["SalePrice"].describe())

#TASK 7:

#identifiying training and test datasets

# Independent variables from the training dataset
X_train = df.drop(columns=["Id", "SalePrice"])

# Dependent variable from the training dataset
y_train = df["SalePrice"]

# Independent variables from the test dataset
X_test = df2.drop(columns=["Id"])

# Display the shape of each dataset
print("Training features:", X_train.shape)
print("Training target:", y_train.shape)
print("Testing features:", X_test.shape)

#Predictive model


