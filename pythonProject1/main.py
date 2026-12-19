import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score
from sklearn.ensemble import RandomForestClassifier
from sympy.parsing.maxima import var_name

# Step 1: Import necessary libraries
# Import numpy, pandas, seaborn, matplotlib.pyplot, load_iris,
# train_test_split, SVC, accuracy_score, recall_score,
# #RandomForestClassifier,and Bar plot.

iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = np.array([iris.target_names[i] for i in iris.target])

#Step 2: Load the Iris dataset and create a DataFrame
#Load the Iris dataset using load_iris() and create a pandas DataFrame,
# adding the 'species' column for visualization.

sns.pairplot(df, hue="species")
plt.show()

#Step 3: Generate a pair plot to visualize relationships
#Use sns.pairplot() to create a grid of scatter plots and histograms to visualize
# the relationships between features,
# with colors separated by species.


plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()


#Step 4: Create a heatmap for feature correlations


X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.3, random_state=42)
svm_model = SVC(kernel="linear")
svm_model.fit(X_train, y_train)

#Step 5: Train an SVM model


svm_pred = svm_model.predict(X_test)
svm_accuracy = accuracy_score(y_test, svm_pred)
svm_recall = recall_score(y_test, svm_pred, average='weighted')


# step 6


rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

#step 7


rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred, average='weighted')


#step 8


scores = pd.DataFrame({
    'Model': ['SVM', 'Random Forest'],
    'Accuracy': [svm_accuracy, rf_accuracy],
    'Recall': [svm_recall, rf_recall]
})

scores_melted = scores.melt(id_vars='Model''Accuracy''Recall')


# Step 9