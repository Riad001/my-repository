# Import all necessary libraries
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

# Load the Iris dataset and create a DataFrame
iris = datasets.load_iris()
df = pd.DataFrame(data=np.c_[iris['data'], iris['target']], columns=iris['feature_names'] + ['species'])
df['species'] = df['species'].astype(int).map(dict(enumerate(iris['target_names'])))

# Generate a pair plot to visualise relationships
plt.figure(figsize=(10, 8))
sns.pairplot(df, hue="species", markers=["o", "s", "D"])
plt.suptitle('Pair Plot of Iris Dataset Features, Colored by Species', y=1.02)
plt.show()

# Create a heatmap for feature correlations
plt.figure(figsize=(8, 6))
correlation_matrix = df.drop('species', axis=1).corr() # Drop non-numeric 'species' column for correlation calculation
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Feature Correlation Heatmap of Iris Dataset')
plt.show()

# Prepare data for model training
X = iris.data
y = iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train an SVM model
svm_model = SVC(kernel="linear", random_state=42)
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)

# Evaluate the SVM model
svm_accuracy = accuracy_score(y_test, y_pred_svm)
svm_recall = recall_score(y_test, y_pred_svm, average='weighted')

# Train a Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# Evaluate the Random Forest model
rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_recall = recall_score(y_test, y_pred_rf, average='weighted')

# Compare both models using a bar chart
results_df = pd.DataFrame({
    'Model': ['SVM', 'Random Forest'],
    'Accuracy': [svm_accuracy, rf_accuracy],
    'Recall': [svm_recall, rf_recall]
})

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='Accuracy', data=results_df, palette='viridis')
plt.title('Model Comparison: Accuracy Score')
plt.ylabel('Accuracy Score')
plt.ylim(0, 1) # Accuracy is between 0 and 1
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='Recall', data=results_df, palette='plasma')
plt.title('Model Comparison: Recall Score (Weighted)')
plt.ylabel('Recall Score')
plt.ylim(0, 1) # Recall is between 0 and 1
plt.show()

print(f"SVM Model Accuracy: {svm_accuracy:.4f}, Recall: {svm_recall:.4f}")
print(f"Random Forest Model Accuracy: {rf_accuracy:.4f}, Recall: {rf_recall:.4f}")
