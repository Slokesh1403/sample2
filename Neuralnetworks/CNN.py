import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# 1. Setup Hyperparameters & Hardware
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Synthetic Data Setup (Simulating 1,000 real 128x128 color images)
# PyTorch Dimensions: [Batch, Channels, Height, Width] -> [1000, 3, 128, 128]
x_train = torch.randn(1000, 3, 128, 128)
y_train = torch.randint(0, 2, (1000, 1)).float() # Binary labels: 0.0 (Cat) or 1.0 (Dog)

x_val = torch.randn(200, 3, 128, 128)
y_val = torch.randint(0, 2, (200, 1)).float()

# Create standard PyTorch DataLoaders
train_dataset = TensorDataset(x_train, y_train)
val_dataset = TensorDataset(x_val, y_val)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 3. Define the Binary CNN Architecture
class CatsVsDogsCNN(nn.Module):
    def __init__(self):
        super(CatsVsDogsCNN, self).__init__()
        # Block 1: 128x128 -> 64x64 after pooling
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        # Block 2: 64x64 -> 32x32 after pooling
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        # Block 3: 32x32 -> 16x16 after pooling
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(0.5)
        
        # Classifier Head: 128 channels * 16 * 16 spatial grid = 32,768 features
        self.fc1 = nn.Linear(128 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 1) # Single output node for binary classification

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        
        # Flatten the spatial dimension into a 1D vector
        x = x.view(x.size(0), -1) 
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x) # Output raw values (logits). Sigmoid is handled by the loss function.
        return x

model = CatsVsDogsCNN().to(device)

# 4. Loss Function and Optimizer
# BCEWithLogitsLoss combines Sigmoid + Binary Cross Entropy for numerical stability
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 5. Training Loop
print("\n--- Training the PyTorch CNN ---")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
        # Convert logits to binary predictions (>= 0.0 logit means probability >= 50%)
        predictions = (outputs >= 0.0).float()
        total += labels.size(0)
        correct += (predictions == labels).sum().item()
        
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = (correct / total) * 100
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")

# 6. Quick Validation Check
model.eval()
val_loss = 0.0
with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        val_loss += loss.item() * images.size(0)

print(f"\nFinal Validation Loss: {val_loss / len(val_loader.dataset):.4f}")
