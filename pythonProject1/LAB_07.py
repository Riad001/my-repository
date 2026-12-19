# To-Do: Import all necessary libraries
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score

# To-Do: Load the Iris dataset and create a DataFrame
iris = datasets.load_iris()
df = pd.DataFrame(data=np.c_[iris['data'], iris['target']],
                  columns=iris['feature_names'] + ['species'])

# Convert species column to string type for better visualization labels
df['species'] = df['species'].astype(int).astype('category').cat.rename_categories(iris['target_names'])

# Display the first few rows of the DataFrame
print("Iris DataFrame (first 5 rows):")
print(df.head())

# To-Do: Generate a pair plot to visualise relationships
print("\nGenerating pair plot...")
sns.pairplot(df, hue="species")
plt.suptitle("Pair Plot of Iris Dataset Features by Species", y=1.02)
plt.show()

# To-Do: Create a heatmap for feature correlations
print("\nGenerating correlation heatmap...")
corr_matrix = df.drop('species', axis=1).corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()

# Prepare data for model training
X = df.drop(['species'], axis=1)
y = df['species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# To-Do: Train an SVM model
print("\nTraining SVM model...")
svm_model = SVC(kernel="linear", random_state=42)
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)

# To-Do: Evaluate the SVM model
accuracy_svm = accuracy_score(y_test, y_pred_svm)

# Use average='weighted' for multi-class recall
recall_svm = recall_score(y_test, y_pred_svm, average='weighted')
print(f"SVM Accuracy: {accuracy_svm:.4f}")
print(f"SVM Recall: {recall_svm:.4f}")

# To-Do: Train a Random Forest model
print("\nTraining Random Forest model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# To-Do: Evaluate the Random Forest model
accuracy_rf = accuracy_score(y_test, y_pred_rf)
recall_rf = recall_score(y_test, y_pred_rf, average='weighted')
print(f"Random Forest Accuracy: {accuracy_rf:.4f}")
print(f"Random Forest Recall: {recall_rf:.4f}")

# To-Do: Compare both models using a bar chart
print("\nGenerating model comparison bar chart...")
model_comparison = pd.DataFrame({
    'Model': ['SVM', 'Random Forest'],
    'Accuracy': [accuracy_svm, accuracy_rf],
    'Recall': [recall_svm, recall_rf]
})

plt.figure(figsize=(10, 6))
sns.barplot(x='Model', y='value', hue='variable', data=pd.melt(model_comparison, ['Model']))
plt.title("Model Comparison: Accuracy vs Recall")
plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.show()
