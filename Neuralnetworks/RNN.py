import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# 1. Setup Hyperparameters & Hardware
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
LOOKBACK_WINDOW = 30  # Number of historical days/timesteps the model looks at
INPUT_FEATURES = 1    # Using 1 value per day (e.g., just the closing price)
HIDDEN_DIM = 64       # Internal memory units in the LSTM
OUTPUT_DIM = 1        # Predicting 1 continuous number (tomorrow's value)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Synthetic Time-Series Setup (Simulating 1,200 sequence windows)
# Input Layout: [Batch, Timesteps, Features]
x_train = torch.randn(1000, LOOKBACK_WINDOW, INPUT_FEATURES)
y_train = torch.randn(1000, OUTPUT_DIM) # Continuous target values (Regression)

x_val = torch.randn(200, LOOKBACK_WINDOW, INPUT_FEATURES)
y_val = torch.randn(200, OUTPUT_DIM)

# Create DataLoaders
train_dataset = TensorDataset(x_train, y_train)
val_dataset = TensorDataset(x_val, y_val)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 3. Define the Time-Series LSTM Architecture
class TimeSeriesLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(TimeSeriesLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        
        # LSTM processes continuous sequential features over time
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        
        # Linear Head for continuous numerical value prediction (Regression)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, seq):
        # 1. Pass the sequence through LSTM
        # out shape: [Batch, Timesteps, Hidden_Dim]
        out, (hidden, cell) = self.lstm(seq)
        
        # 2. Extract the hidden state summary from the absolute last timestep
        last_timestep = out[:, -1, :]
        
        # 3. Predict the single continuous number
        predictions = self.fc(last_timestep)
        return predictions

model = TimeSeriesLSTM(INPUT_FEATURES, HIDDEN_DIM, OUTPUT_DIM).to(device)

# 4. Loss Function and Optimizer
# MSELoss (Mean Squared Error) evaluates how close continuous predictions are to actual values
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 5. Training Loop
print("\n--- Training the Time-Series LSTM ---")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    
    for sequences, targets in train_loader:
        sequences, targets = sequences.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(sequences)
        loss = criterion(outputs, targets) # Calculates continuous squared error variance
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * sequences.size(0)
        
    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Mean Squared Error Loss: {epoch_loss:.4f}")

# 6. Evaluation Validation Step
model.eval()
val_loss = 0.0
with torch.no_grad():
    for sequences, targets in val_loader:
        sequences, targets = sequences.to(device), targets.to(device)
        outputs = model(sequences)
        loss = criterion(outputs, targets)
        val_loss += loss.item() * sequences.size(0)

print(f"\nFinal Validation MSE Loss: {val_loss / len(val_loader.dataset):.4f}")
