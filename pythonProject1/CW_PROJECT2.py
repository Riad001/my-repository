# Fix for OpenMP conflict error
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Suppress all warnings for cleaner output
import warnings

warnings.filterwarnings('ignore')

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, silhouette_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

import pickle

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# -------------------------
# FILE PATH CHECKING
# -------------------------
print("Current working directory:", os.getcwd())
print("\nFiles in current directory:")
print(os.listdir())

# -------------------------
# 1. LOAD DATA
# -------------------------
train_path = "KDDTrain.csv"
test_path = "KDDTest.csv"

# Check if files exist
if not os.path.exists(train_path):
    print(f"\nERROR: {train_path} not found!")
    print("Please place KDDTrain.csv in:", os.getcwd())
    exit()

if not os.path.exists(test_path):
    print(f"\nERROR: {test_path} not found!")
    print("Please place KDDTest.csv in:", os.getcwd())
    exit()

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

print("\n" + "=" * 50)
print("DATA LOADED SUCCESSFULLY")
print("=" * 50)
print("Train Shape:", train.shape)
print("Test Shape:", test.shape)
print("\nColumn names:", train.columns.tolist())
print("\nFirst few rows:")
print(train.head())

print("\nSummary Statistics:\n", train.describe())

# -------------------------
# 2. PERCENTAGE DISTRIBUTION
# -------------------------
train_dist = train['label'].value_counts(normalize=True) * 100
print("\n" + "=" * 50)
print("LABEL DISTRIBUTION")
print("=" * 50)
print("Train Label Distribution (%):\n", train_dist)

test_dist = test['label'].value_counts(normalize=True) * 100
print("\nTest Label Distribution (%):\n", test_dist)

# -------------------------
# 3. BAR CHART NORMAL vs ATTACK
# -------------------------
print("\nGenerating visualizations...")

plt.figure(figsize=(8, 5))
sns.countplot(data=train, x='label')
plt.title("Training Dataset: Normal vs Attack")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("train_bar.png")
print("Saved: train_bar.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.countplot(data=test, x='label')
plt.title("Testing Dataset: Normal vs Attack")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("test_bar.png")
print("Saved: test_bar.png")
plt.close()

# -------------------------
# 4. CORRELATION HEATMAP
# -------------------------
print("\nGenerating correlation heatmap...")

plt.figure(figsize=(14, 12))
numeric_columns = train.select_dtypes(include=[np.number])
print(f"Found {len(numeric_columns.columns)} numeric columns")

correlation_matrix = numeric_columns.corr()

# For large matrices, don't show annotations
if len(numeric_columns.columns) > 20:
    sns.heatmap(correlation_matrix,
                cmap="coolwarm",
                center=0,
                square=True,
                linewidths=0.1)
else:
    sns.heatmap(correlation_matrix,
                cmap="coolwarm",
                annot=True,
                fmt='.2f',
                center=0,
                square=True,
                linewidths=0.5)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
print("Saved: correlation_heatmap.png")
plt.close()

# -------------------------
# 5. ATTACK TYPE DISTRIBUTION
# -------------------------
attack_data = train[train['label'] != 'normal']
if len(attack_data) > 0:
    attack_dist = attack_data['label'].value_counts(normalize=True) * 100

    plt.figure(figsize=(12, 6))
    attack_dist.plot(kind='bar')
    plt.title("Attack Type Percentage Distribution")
    plt.ylabel("Percentage (%)")
    plt.xlabel("Attack Type")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("attack_dist.png")
    print("Saved: attack_dist.png")
    plt.close()

# -------------------------
# 6. PREPARE DATA FOR ML
# -------------------------
print("\n" + "=" * 50)
print("PREPARING DATA FOR MACHINE LEARNING")
print("=" * 50)

# Create a copy for ML models
train_ml = train.copy()
test_ml = test.copy()

# Check for non-numeric columns BEFORE encoding
print("\nChecking data types...")
print(train_ml.dtypes)
print("\nNon-numeric columns:", train_ml.select_dtypes(exclude=[np.number]).columns.tolist())

# Encode ALL categorical columns with unseen category handling
label_encoders = {}

# First, check if 'label' column needs encoding
if train_ml['label'].dtype == 'object':
    print(f"\nEncoding label column...")
    le = LabelEncoder()
    train_ml['label'] = le.fit_transform(train_ml['label'].astype(str))

    # Handle unseen categories in test labels
    test_values = test_ml['label'].astype(str)
    unseen_mask = ~test_values.isin(le.classes_)

    if unseen_mask.any():
        unseen_categories = test_values[unseen_mask].unique()
        print(f"  ⚠ Warning: Test has unseen labels: {unseen_categories}")
        test_values[unseen_mask] = le.classes_[0]
        print(f"  ✓ Replaced with: '{le.classes_[0]}'")

    test_ml['label'] = le.transform(test_values)
    label_encoders['label'] = le
    print(f"  ✓ Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
else:
    print(f"\nLabel column is already numeric, creating mapping...")
    le = LabelEncoder()
    le.classes_ = np.array(sorted(train_ml['label'].unique()))
    le.fit(le.classes_)
    label_encoders['label'] = le
    print(f"  ✓ Numeric labels found: {le.classes_}")

# Now encode other categorical columns
for col in train_ml.columns:
    if col != 'label' and train_ml[col].dtype == 'object':
        print(f"\nEncoding column: {col}")
        le_col = LabelEncoder()

        train_ml[col] = le_col.fit_transform(train_ml[col].astype(str))

        test_values = test_ml[col].astype(str)
        unseen_mask = ~test_values.isin(le_col.classes_)

        if unseen_mask.any():
            unseen_categories = test_values[unseen_mask].unique()
            print(f"  ⚠ Warning: Column '{col}' has unseen categories in test: {unseen_categories}")

            most_common = train[col].mode()[0]
            test_values[unseen_mask] = most_common
            print(f"  ✓ Replaced with most common training value: '{most_common}'")
        else:
            print(f"  ✓ All test values seen in training")

        test_ml[col] = le_col.transform(test_values)
        label_encoders[col] = le_col

le = label_encoders['label']

# Split features and labels
X_train = train_ml.drop("label", axis=1)
y_train = train_ml['label']
X_test = test_ml.drop("label", axis=1)
y_test = test_ml['label']

print(f"\nFeature matrix shape: {X_train.shape}")
print(f"Number of classes: {len(le.classes_)}")
print(f"All features numeric: {X_train.select_dtypes(include=[np.number]).shape[1] == X_train.shape[1]}")

non_numeric = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
if non_numeric:
    print(f"WARNING: Non-numeric columns still present: {non_numeric}")
else:
    print("✓ All features are numeric")

# -------------------------
# 7. DECISION TREE
# -------------------------
print("\n" + "=" * 50)
print("TRAINING DECISION TREE")
print("=" * 50)

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train.values, y_train.values)
dt_pred = dt.predict(X_test.values)

# -------------------------
# 8. RANDOM FOREST
# -------------------------
print("\n" + "=" * 50)
print("TRAINING RANDOM FOREST")
print("=" * 50)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train.values, y_train.values)
rf_pred = rf.predict(X_test.values)

# -------------------------
# 9. K-MEANS CLUSTERING
# -------------------------
print("\n" + "=" * 50)
print("TRAINING K-MEANS CLUSTERING")
print("=" * 50)

# Determine optimal number of clusters (equal to number of unique labels)
# Use minimum of 2 clusters for silhouette score calculation
n_clusters = max(2, len(le.classes_))
print(f"Number of unique labels: {len(le.classes_)}")
print(f"Number of clusters for K-Means: {n_clusters}")

# Train K-Means on training data
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
print("Training K-Means...")
kmeans.fit(X_train.values)

# Predict clusters for test data
kmeans_pred = kmeans.predict(X_test.values)

# Check if we have more than 1 unique cluster prediction
unique_clusters = len(np.unique(kmeans_pred))
print(f"Number of unique clusters predicted: {unique_clusters}")

# Calculate silhouette score only if we have at least 2 clusters
if unique_clusters >= 2:
    silhouette_avg = silhouette_score(X_test.values, kmeans_pred)
    print(f"Silhouette Score: {silhouette_avg:.4f}")
else:
    print("Silhouette Score: N/A (only 1 cluster predicted)")

# Map clusters to actual labels for evaluation
# Find the most common true label in each cluster
cluster_label_mapping = {}
for cluster in range(n_clusters):
    mask = kmeans_pred == cluster
    if mask.any():
        # Get the most common label in this cluster
        most_common_label = pd.Series(y_test[mask]).mode()[0] if mask.sum() > 0 else 0
        cluster_label_mapping[cluster] = most_common_label

# Map cluster predictions to actual labels
kmeans_pred_mapped = np.array([cluster_label_mapping.get(c, 0) for c in kmeans_pred])

print("\nCluster to Label Mapping:")
for cluster, label in cluster_label_mapping.items():
    label_name = le.inverse_transform([label])[0] if hasattr(le, 'inverse_transform') else label
    print(f"  Cluster {cluster} -> Label {label} ({label_name})")

# Visualize clusters (using PCA for 2D visualization)
from sklearn.decomposition import PCA

print("\nGenerating cluster visualization...")
pca = PCA(n_components=2)
X_test_pca = pca.fit_transform(X_test.values)

plt.figure(figsize=(12, 5))

# Plot 1: Predicted clusters
plt.subplot(1, 2, 1)
scatter = plt.scatter(X_test_pca[:, 0], X_test_pca[:, 1],
                      c=kmeans_pred, cmap='viridis', alpha=0.6, s=10)
plt.colorbar(scatter)
plt.title('K-Means Clustering (Predicted Clusters)')
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')

# Plot 2: True labels
plt.subplot(1, 2, 2)
scatter = plt.scatter(X_test_pca[:, 0], X_test_pca[:, 1],
                      c=y_test, cmap='viridis', alpha=0.6, s=10)
plt.colorbar(scatter)
plt.title('True Labels')
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')

plt.tight_layout()
plt.savefig("kmeans_clusters.png")
print("Saved: kmeans_clusters.png")
plt.close()

# Elbow method visualization
print("\nGenerating elbow curve...")
inertias = []
silhouette_scores = []
K_range: range = range(2, min(11, max(3, len(le.classes_) + 3)))

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_train.values)
    inertias.append(km.inertia_)

    # Calculate silhouette score
    pred = km.predict(X_test.values)
    unique_pred = len(np.unique(pred))
    if unique_pred >= 2:
        silhouette_scores.append(silhouette_score(X_test.values, pred))
    else:
        silhouette_scores.append(0)  # Use 0 if only 1 cluster

plt.figure(figsize=(12, 5))

# Plot 1: Elbow curve
plt.subplot(1, 2, 1)
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method For Optimal k')
plt.axvline(x=n_clusters, color='r', linestyle='--', label=f'Used k={n_clusters}')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Silhouette scores
plt.subplot(1, 2, 2)
plt.plot(K_range, silhouette_scores, 'go-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score vs Number of Clusters')
plt.axvline(x=n_clusters, color='r', linestyle='--', label=f'Used k={n_clusters}')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("kmeans_optimization.png")
print("Saved: kmeans_optimization.png")
plt.close()

print("K-Means clustering completed!")


# -------------------------
# 10. EVALUATION FUNCTION
# -------------------------
def evaluate(name, y_true, y_pred):
    print(f"\n{'=' * 50}")
    print(f"{name} PERFORMANCE")
    print('=' * 50)
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"F1 Score : {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")


evaluate("Decision Tree", y_test, dt_pred)
evaluate("Random Forest", y_test, rf_pred)
evaluate("K-Means (Mapped)", y_test, kmeans_pred_mapped)

# Save models and encoders
pickle.dump(rf, open("rf_model.pkl", "wb"))
pickle.dump(dt, open("dt_model.pkl", "wb"))
pickle.dump(kmeans, open("kmeans_model.pkl", "wb"))
pickle.dump(label_encoders, open("label_encoders.pkl", "wb"))
print("\nModels saved: rf_model.pkl, dt_model.pkl, kmeans_model.pkl, label_encoders.pkl")

# -------------------------
# 11. NEURAL NETWORK
# -------------------------
print("\n" + "=" * 50)
print("TRAINING NEURAL NETWORK")
print("=" * 50)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.long)
X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor),
                          batch_size=32, shuffle=True)


# Neural Network Architecture
class IDSNN(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(IDSNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)


model = IDSNN(input_dim=X_train.shape[1], num_classes=len(le.classes_))
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training Loop
epochs = 10
print("\nTraining Neural Network...")
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = loss_fn(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")

# Testing
print("\nEvaluating Neural Network...")
model.eval()
with torch.no_grad():
    outputs = model(X_test_tensor)
    _, predicted = torch.max(outputs, 1)

pred_np = predicted.numpy()
y_np = y_test_tensor.numpy()

evaluate("Neural Network", y_np, pred_np)

# Save model
torch.save(model.state_dict(), "nn_model.pth")
print("\nNeural network saved: nn_model.pth")

# -------------------------
# 12. MODEL COMPARISON VISUALIZATION
# -------------------------
print("\n" + "=" * 50)
print("GENERATING MODEL COMPARISON")
print("=" * 50)

# Collect all metrics
models = ['Decision Tree', 'Random Forest', 'K-Means', 'Neural Network']
predictions = [dt_pred, rf_pred, kmeans_pred_mapped, pred_np]

metrics_data = {
    'Model': [],
    'Accuracy': [],
    'Precision': [],
    'Recall': [],
    'F1 Score': []
}

for model_name, pred in zip(models, predictions):
    metrics_data['Model'].append(model_name)
    metrics_data['Accuracy'].append(accuracy_score(y_test, pred))
    metrics_data['Precision'].append(precision_score(y_test, pred, average='weighted', zero_division=0))
    metrics_data['Recall'].append(recall_score(y_test, pred, average='weighted', zero_division=0))
    metrics_data['F1 Score'].append(f1_score(y_test, pred, average='weighted', zero_division=0))

metrics_df = pd.DataFrame(metrics_data)
print("\nModel Comparison:")
print(metrics_df)

# Plot comparison
plt.figure(figsize=(12, 6))
x = np.arange(len(models))
width = 0.2

plt.bar(x - 1.5 * width, metrics_df['Accuracy'], width, label='Accuracy')
plt.bar(x - 0.5 * width, metrics_df['Precision'], width, label='Precision')
plt.bar(x + 0.5 * width, metrics_df['Recall'], width, label='Recall')
plt.bar(x + 1.5 * width, metrics_df['F1 Score'], width, label='F1 Score')

plt.xlabel('Models')
plt.ylabel('Score')
plt.title('Model Performance Comparison')
plt.xticks(x, models, rotation=45, ha='right')
plt.legend()
plt.ylim(0, 1.1)
plt.tight_layout()
plt.savefig("model_comparison.png")
print("\nSaved: model_comparison.png")
plt.close()

print("\n" + "=" * 50)
print("ALL TASKS COMPLETED SUCCESSFULLY!")
print("=" * 50)
print("\nGenerated files:")
print("- train_bar.png")
print("- test_bar.png")
print("- correlation_heatmap.png")
print("- attack_dist.png")
print("- kmeans_clusters.png")
print("- kmeans_optimization.png")
print("- model_comparison.png")
print("- rf_model.pkl")
print("- dt_model.pkl")
print("- kmeans_model.pkl")
print("- label_encoders.pkl")
print("- nn_model.pth")