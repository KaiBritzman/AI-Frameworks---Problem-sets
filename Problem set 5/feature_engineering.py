#task 1: Give three examples of features you could engineer from a 'date_of_birth'column.

#answer: year of birth, time of birth and place of birth

#task 2: Why do we use sin/cos cyclical encoding for features like hour of the day?

#answer: because it makes a machine learning model understand time like we do. for example, for hour of the day,
#a machine learning model will see 12am at night to 1 am as a difference of 11. however, 12am and 1am are consecutive, meaning the difference between them is actually 1.
#so therefore, sine and cosine will produce a cirlce, just like a clock. therefore, the machine learning model will know the difference between numbers more accurately.

#task 3: Shreya is building a credit scoring model. She has features: monthly_income, monthly_expenses, credit_limit, and current_balance. What features should she engineer and why?

#answer: she should engineer all of them in some way. this is because you can use monthly income and monthly spending to see how much dispoable income is left. then, you can current balance and credit limit to see how much of the credits the person uses and how much they may rely on it.
#this way, the model knows more on how much of the persons monthly income is used for expenses, then how much they use the card for purchases. the disposable income may also show they spend more than they earn, meaning credit score may be low due to not having enough to pay for it.

#task 4: Write code to apply RFECV (RFE with cross-validation) using a Random Forest on the Wine dataset to find the optimal number of features

#answer:
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import StratifiedKFold
wine = load_wine()
X, y = wine.data, wine.target

#create random forest model

rf = RandomForestClassifier(random_state=42)

#set up stratifield k-fold cross-validation - splits data into five folds - 5 was chosen for a balance between speed and reliability
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

#apply RFECV - "estimator" uses random forest, "step=1" removes one feature at a time, "cv-cv" uses five fold cross validation, "scoring=accuracy" evaluates the model via accuracy
rfecv = RFECV( estimator=rf, step =1, cv=cv, scoring="accuracy")

#fit model
rfecv.fit(X, y)

#show results - feature_name shows optimal number of features, support_ shows which features were selected
print("optimal number of features:", rfecv.n_features_)
print("selected features:", wine.feature_names[rfecv.support_])

# display feature rankings - "ranking_" shows rank of each feature. rank of 1 means the feature was selected
print("\nfeature rankings:")
for feature, ranking in zip(wine.feature_names, rfecv.ranking_):
    print(feature, ":", ranking)