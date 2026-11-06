#when running, use this code in the terminal: "python3 clustering.py"

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn import tree
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

print(X.head())


#function to calculate accuracy
# k-means assigns cluster numbers 0,1 and 2. we need to match this clusters to the flower species in iris for calculating accuracy. 

def calculate_accuracy(y_true, clusters):

    matrix = confusion_matrix(y_true, clusters)

    row_ind, col_ind = linear_sum_assignment(-matrix)

    accuracy = matrix[row_ind, col_ind].sum() / len(y_true)

    return accuracy

#applying data standardisation so data-points are on the same scale

# Standardise the data
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Apply K-Means
kmeans_scaled = KMeans(n_clusters=3, random_state=42, n_init=10)

clusters_scaled = kmeans_scaled.fit_predict(X_scaled)

# Calculate accuracy
accuracy_scaled = calculate_accuracy(y, clusters_scaled)

print("Standardised Data Accuracy:", accuracy_scaled)

# creating k-menas model with all four attributes

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# training the model and predicting clusters
clusters_original = kmeans.fit_predict(X)

# calculate accuracy and print it
accuracy_original = calculate_accuracy(y, clusters_original)
print("Original Data Accuracy:", accuracy_original)

#for accuracy, i'll compare using all 4 attributes with using only 2. 
#this uses feature selection to use only two features (petal length and petal width)

X_selected = X[['petal length (cm)', 'petal width (cm)']]

# apply k-means
kmeans_selected = KMeans(n_clusters=3, random_state=42, n_init=10)

clusters_selected = kmeans_selected.fit_predict(X_selected)

# calculate accuracy
accuracy_selected = calculate_accuracy(y, clusters_selected)

print("Feature Selection Accuracy:", accuracy_selected)

#get results and print them
results = pd.DataFrame({
    'Method': [
        'Original Data',
        'Feature Selection',

    ],

    'Accuracy': [
        accuracy_original,
        accuracy_selected
        
    ]
})

print(results)

#visualise clustering results
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# original data
axes[0, 0].scatter(X.iloc[:, 2], X.iloc[:, 3],  c=clusters_original)
axes[0, 0].set_title('Original Data')
axes[0, 0].set_xlabel('Petal Length')
axes[0, 0].set_ylabel('Petal Width')



# feature selection
axes[1, 0].scatter(X_selected.iloc[:, 0], X_selected.iloc[:, 1],  c=clusters_selected)
axes[1, 0].set_title('Feature Selection')
axes[1, 0].set_xlabel('Petal Length')
axes[1, 0].set_ylabel('Petal Width')


plt.tight_layout()
plt.show()


#K-MEAN is an unsupervised machine learning algorithm, while KNN is a supervised machine learning algorithm.
# K-MEAN will group data into groups without knowing their labels. KNN uses the labelled data to classify new data into the existing labels.
# In this IRIS example, K-MEAN would look at the data features, and try and put each flower into a group, which is species, which it creates on it's own. KNN would use data features and which species they are, to classify new data into a specie.
# Overall, K-MEAN is mostly used for clustering problems, KNN is used for classification problems