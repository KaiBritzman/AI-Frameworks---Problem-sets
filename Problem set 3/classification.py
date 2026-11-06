#use this code in the terminal to run: python3 clustering.py

from ucimlrepo import fetch_ucirepo 
import pandas as pd
# fetch dataset 
car_evaluation = fetch_ucirepo(id=19) 
  
# data (as pandas dataframes) 
X = car_evaluation.data.features 
y = car_evaluation.data.targets 
  
# metadata 
print(car_evaluation.metadata) 
  
# variable information 
print(car_evaluation.variables) 

#importing libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

#converting categorical values to numerical values so they can be processes

X = X.copy()
y = y.copy()

le = LabelEncoder()

for column in X.columns:
    X[column] = le.fit_transform(X[column])

# convert the target into numerical values
y = y.iloc[:, 0]

y = le.fit_transform(y)

#splitting data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#using a decision tree and random forest to for the classification problem on car evaluation

#decision tree algroithim:

dt = DecisionTreeClassifier(random_state=42)

# training the model
dt.fit(X_train, y_train)

# making predictions
dt_predictions = dt.predict(X_test)

# calculate models accuracy
print("Decision Tree Accuracy:",
      accuracy_score(y_test, dt_predictions))


#random forest algroithm

rf = RandomForestClassifier(random_state=42)

# training the model
rf.fit(X_train, y_train)

# making predictions
rf_predictions = rf.predict(X_test)

# calculate models accuracy
print("Random Forest Accuracy:",
      accuracy_score(y_test, rf_predictions))


#compares the algorithms to see which one was the best

results = pd.DataFrame({
    'Algorithm': ['Decision Tree', 'Random Forest'],
    'Accuracy': [
        accuracy_score(y_test, dt_predictions),
        accuracy_score(y_test, rf_predictions),
    ]
})

print(results)

# Decision tree is ultimately more accurate but its a very small difference. Also both are very accurate overall, each being over 0.95 in accuracy