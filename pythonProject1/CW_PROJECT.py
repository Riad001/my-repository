# Fix for OpenMP conflict error
import os
from builtins import _NotImplementedType
from typing import Any

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import pandas as pd
from matplotlib.pyplot import figure, tight_layout, ylabel, xticks, savefig, xlabel, title, close
import seaborn as sns
from numpy import number, array

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import pickle

import torch
import torch.nn as nn # type: ignore
from torch.utils.data import DataLoader, TensorDataset # type: ignore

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

figure(figsize=(8, 5))
sns.countplot(data=train, x='label')
title("Training Dataset: Normal vs Attack")
xticks(rotation=45)
tight_layout()
savefig("train_bar.png")
print("Saved: train_bar.png")
close()

figure(figsize=(8, 5))
sns.countplot(data=test, x='label')
title("Testing Dataset: Normal vs Attack")
xticks(rotation=45)
tight_layout()
savefig("test_bar.png")
print("Saved: test_bar.png")
close()

# -------------------------
# 4. CORRELATION HEATMAP
# -------------------------
print("\nGenerating correlation heatmap...")

figure(figsize=(14, 12))
numeric_columns = train.select_dtypes(include=[number])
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

title("Correlation Heatmap")
tight_layout()
savefig("correlation_heatmap.png")
print("Saved: correlation_heatmap.png")
close()

# -------------------------
# 5. ATTACK TYPE DISTRIBUTION
# -------------------------
attack_data = train[train['label'] != 'normal']
if len(attack_data) <= 0:
    pass
else:
    attack_dist: _NotImplementedType | Any = attack_data['label'].value_counts(normalize=True) * 100

    figure(figsize=(12, 6))
    attack_dist.plot(kind='bar')
    title("Attack Type Percentage Distribution")
    ylabel("Percentage (%)")
    xlabel("Attack Type")
    xticks(rotation=45, ha='right')
    tight_layout()
    savefig("attack_dist.png")
    print("Saved: attack_dist.png")
    close()

# -------------------------
# 6. PREPARE DATA FOR ML (FIXED)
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
print("\nNon-numeric columns:", train_ml.select_dtypes(exclude=[number]).columns.tolist())

# FIXED: Encode ALL categorical columns with unseen category handling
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
        # For labels, we'll keep track but still transform what we can
        test_values[unseen_mask] = le.classes_[0]  # Replace with first class
        print(f"  ✓ Replaced with: '{le.classes_[0]}'")

    test_ml['label'] = le.transform(test_values)
    label_encoders['label'] = le
    print(f"  ✓ Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
else:
    # Label is already numeric, create a dummy encoder for consistency
    print(f"\nLabel column is already numeric, creating mapping...")
    le = LabelEncoder()
    le.classes_ = array(sorted(train_ml['label'].unique()))
    le.fit(le.classes_)
    label_encoders['label'] = le
    print(f"  ✓ Numeric labels found: {le.classes_}")

# Now encode other categorical columns
for col in train_ml.columns:
    if col != 'label' and train_ml[col].dtype == 'object':
        print(f"\nEncoding column: {col}")
        le_col = LabelEncoder()

        # Fit on training data
        train_ml[col] = le_col.fit_transform(train_ml[col].astype(str))

        # Handle unseen categories in test data
        test_values = test_ml[col].astype(str)

        # Check for unseen categories
        unseen_mask = ~test_values.isin(le_col.classes_)

        if unseen_mask.any():
            unseen_categories = test_values[unseen_mask].unique()
            print(f"  ⚠ Warning: Column '{col}' has unseen categories in test: {unseen_categories}")

            # Replace unseen categories with the most common training value
            most_common = train[col].mode()[0]
            test_values[unseen_mask] = most_common
            print(f"  ✓ Replaced with most common training value: '{most_common}'")
        else:
            print(f"  ✓ All test values seen in training")

        # Now transform test data safely
        test_ml[col] = le_col.transform(test_values)
        label_encoders[col] = le_col

# Get the label encoder (it's now guaranteed to exist)
le = label_encoders['label']

# Split features and labels
X_train = train_ml.drop("label", axis=1)
y_train = train_ml['label']
X_test = test_ml.drop("label", axis=1)
y_test = test_ml['label']

# Verify all columns are numeric
print(f"\nFeature matrix shape: {X_train.shape}")
print(f"Number of classes: {len(le.classes_)}")
print(f"All features numeric: {X_train.select_dtypes(include=[number]).shape[1] == X_train.shape[1]}")

# Show any remaining non-numeric columns (should be none)
non_numeric = X_train.select_dtypes(exclude=[number]).columns.tolist()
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
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

# -------------------------
# 8. RANDOM FOREST
# -------------------------
print("\n" + "=" * 50)
print("TRAINING RANDOM FOREST")
print("=" * 50)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)


# -------------------------
# 9. EVALUATION FUNCTION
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

# Save models and encoders
pickle.dump(rf, open("rf_model.pkl", "wb"))
pickle.dump(dt, open("dt_model.pkl", "wb"))
pickle.dump(label_encoders, open("label_encoders.pkl", "wb"))
print("\nModels saved: rf_model.pkl, dt_model.pkl, label_encoders.pkl")

# -------------------------
# 10. NEURAL NETWORK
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

print("\n" + "=" * 50)
print("ALL TASKS COMPLETED SUCCESSFULLY!")
print("=" * 50)
print("\nGenerated files:")
print("- train_bar.png")
print("- test_bar.png")
print("- correlation_heatmap.png")
print("- attack_dist.png")
print("- rf_model.pkl")
print("- dt_model.pkl")
print("- label_encoders.pkl")
print("- nn_model.pth")
