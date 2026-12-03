# DL- Developing a Recurrent Neural Network Model for Stock Prediction

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.

## Problem Statement and Dataset
<img width="772" height="196" alt="image" src="https://github.com/user-attachments/assets/fb19f9dd-f480-461a-bd3e-4811f6c41f38" />



## DESIGN STEPS

## STEP 1:
Load and normalize data; create sequences.

## STEP 2:
Convert data to tensors and set up DataLoader.

## STEP 3:
Define the RNN model architecture.

## STEP 4:
Summarize and compile with loss and optimizer.

## STEP 5:
Train the model with loss tracking.

## STEP 6:
Predict on test data; plot actual vs. predicted prices.







## PROGRAM

### Name: AJAYRAJA RATHINAM T

### Register Number: 212224240006

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
df_train = pd.read_csv('trainset.csv')
df_test = pd.read_csv('testset.csv')
train_prices = df_train['Close'].values.reshape(-1, 1)
test_prices = df_test['Close'].values.reshape(-1, 1)
scaler = MinMaxScaler()
scaled_train = scaler.fit_transform(train_prices)
scaled_test = scaler.transform(test_prices)
def create_sequences(data, seq_length):
    x = []
    y = []
    for i in range(len(data) - seq_length):
        x.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(x), np.array(y)

seq_length = 60
x_train, y_train = create_sequences(scaled_train, seq_length)
x_test, y_test = create_sequences(scaled_test, seq_length)
x_train.shape, y_train.shape, x_test.shape, y_test.shape
x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
class RNNModel(nn.Module):

    def __init__(self, input_size=1, hidden_size=64,
                 num_layers=2, output_size=1):
        super(RNNModel, self).__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, hidden = self.rnn(x)

        out = out[:, -1, :]

        out = self.fc(out)

        return out

model = RNNModel()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
!pip install torchinfo
from torchinfo import summary

# input_size = (batch_size, seq_len, input_size)
summary(model, input_size=(64, 60, 1))

criterion =nn.MSELoss()
optimizer =torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 50
train_losses = []

for epoch in range(epochs):

    model.train()
    running_loss = 0.0

    for inputs, targets in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Forward propagation
        outputs = model(inputs)

        # Calculate loss
        loss = criterion(outputs, targets)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)
    train_losses.append(epoch_loss)

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.6f}"
print('Name: AJAYRAJA RATHINAM T                 ')
print('Register Number: 212224240006    ')
plt.plot(train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.show()
model.eval()
with torch.no_grad():
    predicted = model(x_test_tensor.to(device)).cpu().numpy()
    actual = y_test_tensor.cpu().numpy()

# Inverse transform the predictions and actual values
predicted_prices = scaler.inverse_transform(predicted)
actual_prices = scaler.inverse_transform(actual)

# Plot the predictions vs actual prices
print('Name: AJAYRAJA RATHINAM T')
print('Register Number: 212224240006     ')
plt.figure(figsize=(10, 6))
plt.plot(actual_prices, label='Actual Price')
plt.plot(predicted_prices, label='Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.title('Stock Price Prediction using RNN')
plt.legend()
plt.show()
print(f'Predicted Price: {predicted_prices[-1]}')
print(f'Actual Price: {actual_prices[-1]}')



```

### OUTPUT

## Training Loss Over Epochs Plot

<img width="233" height="740" alt="image" src="https://github.com/user-attachments/assets/a24f486b-6b50-4967-a376-d70fbc9a5fbe" />





<img width="477" height="377" alt="image" src="https://github.com/user-attachments/assets/b7afff74-58ca-4f8e-b9c7-f05592787770" />


## True Stock Price, Predicted Stock Price vs time

<img width="717" height="482" alt="image" src="https://github.com/user-attachments/assets/c4ac1dfa-8748-457c-ab5e-dfe278d6a686" />


### Predictions
<img width="205" height="30" alt="image" src="https://github.com/user-attachments/assets/328d2454-57aa-4105-8e9d-ec59f6987952" />


## RESULT
Thus, the Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data has been developed successfully.
