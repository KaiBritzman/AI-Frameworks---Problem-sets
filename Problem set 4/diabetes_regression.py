import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

#loading dataset
diabetes = load_diabetes(as_frame=True)

df = diabetes.frame
print(df)
#applying EDA analysis on the dataset

#getting dataset information
print(df.info())

#statistical summary
print(df.describe())

#check for missing values
print(df.isnull().sum())

#check dataset shape
print(df.shape)


# helps me understand the data more, know the data types, distribution etc

#using a correlation matrix to identify independent variables and put in X array

#calculate correlation matrix
correlation_matrix = df.corr()

#display correlation with target
print(correlation_matrix['target'].sort_values(ascending=False))

# Plot correlation matrix
plt.figure(figsize=(12, 8))

plt.imshow(correlation_matrix, cmap='coolwarm', interpolation='nearest')
plt.colorbar()

plt.xticks(range(len(correlation_matrix.columns)),
           correlation_matrix.columns, rotation=45)

plt.yticks(range(len(correlation_matrix.columns)),
           correlation_matrix.columns)

plt.title('diabetes dataset correlation matrix')
plt.tight_layout()
plt.show()

#separating independent variables from dependent variable

#independent variables
X = df.drop('target', axis=1)

#dependent variable
y = df['target']

print("Independent variables:")
print(X.head())

print("\nDependent variable:")
print(y.head())

#fitting linear regression model to fit the data with sklearn

#split dataset into 80% training 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

#create linear regression model
model = LinearRegression()

#train the model
model.fit(X_train, y_train)

#generate predictions
y_pred = model.predict(X_test)

print("Model training complete")

#plotting the results with matplotlib

#creating a separate model using BMI only because there isnt one simple 2d regression line representing all 10 variables
bmi_model = LinearRegression()

X_bmi = X[['bmi']]

# Train BMI regression model
bmi_model.fit(X_bmi, y)

# Generate predictions
bmi_predictions = bmi_model.predict(X_bmi)

# Sort BMI values for plotting
sorted_indices = np.argsort(X_bmi['bmi'])

# Plot scatter points and regression line
plt.figure(figsize=(10, 6))

plt.scatter(X_bmi['bmi'], y, alpha=0.6, label='Actual data')

plt.plot(
    X_bmi['bmi'].iloc[sorted_indices],
    bmi_predictions[sorted_indices],
    color='red',
    linewidth=2,
    label='Regression line'
)

plt.xlabel('BMI')
plt.ylabel('Disease Progression')
plt.title('Linear Regression: BMI vs Diabetes Progression')

plt.legend()
plt.grid(True)
plt.show()
#evaluating model performance

#calculate evaluation metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)


print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)


