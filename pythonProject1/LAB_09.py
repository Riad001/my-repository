# BLOCK by BLOCK EACH MODULE

#1 Import libraries

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np

# 2 Device setting GPU/CPU

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 3 Load and Transform the MNIST dataset

transform = transforms.Compose([
  transforms.ToTensor(),
  transforms.Normalize((0.5,), (0.5,))
])
train_dataset = datasets.MNIST(
    root="data",
    train=True,
    transform=transform,
    download=True
)
test_dataset = datasets.MNIST(
    root="data",
    train=False,
    transform=transform,
    download=True
)
# 4 Creat Dataloaders for Training and Test

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=64,
    shuffle=True
)
test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=64,
    shuffle=False
)

# 5  Define the Neural Network Model

class MNISTModel(nn.Module):
    def __init__(self):
        super(MNISTModel, self).__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

# Dfine Neural Nework NN model - Control

    def forward(self, x):
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# Initialize the model
model = MNISTModel().to(device)

# 6 # Set Loss Function and Optimizer

# Loss function: CrossEntropyLoss for multi-class classification
criterion = nn.CrossEntropyLoss()
# Optimizer: Adam optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)

#7. Train the Model

num_epochs = 10
for epoch in range(num_epochs):
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

#8. Evaluate the Model on the Test Set

model.eval() # Set model to evaluation mode
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Test Accuracy: {100 * correct / total:.2f}%')

#9. Save the Trained Model

# Save the model
torch.save(model.state_dict(), "fashion_mnist_model.pth")







