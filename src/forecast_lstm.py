import json, math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
torch.set_num_threads(2)
WINDOW = 48

def make_series(n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n, dtype=torch.float32)
    return (torch.sin(2*math.pi*t/50)
            + 0.5*torch.sin(2*math.pi*t/23)
            + 0.1*torch.randn(n, generator=g))

def make_windows(s, window=WINDOW):
    X = s.unfold(0, window, 1)[:-1]
    y = s[window:]
    return X.unsqueeze(-1), y.unsqueeze(-1)

class LSTMForecaster(nn.Module):
    def __init__(self, hidden=32, layers=1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])

series = make_series()
X, y = make_windows(series)
n = len(X)
a, b = int(n*.70), int(n*.85)

train_loader = DataLoader(
    TensorDataset(X[:a], y[:a]), batch_size=64, shuffle=True
)
Xv, yv = X[a:b], y[a:b]
Xt, yt = X[b:], y[b:]

model = LSTMForecaster()
optimizer = torch.optim.Adam(model.parameters(), lr=.005)
criterion = nn.MSELoss()
best_val = float("inf")
best_state = None
max_grad = 0.0

for epoch in range(1, 31):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        max_grad = max(max_grad, float(norm))
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(Xv), yv).item()
    if val_loss < best_val:
        best_val = val_loss
        best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
    if epoch == 1 or epoch % 5 == 0:
        print(f"epoch {epoch:2d} | val MSE {val_loss:.6f}")

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_mse = criterion(model(Xt), yt).item()
    naive_mse = criterion(Xt[:, -1, :], yt).item()

result = {
    "test_mse": test_mse,
    "naive_mse": naive_mse,
    "best_val_mse": best_val,
    "max_grad_norm": max_grad
}
torch.save(model.state_dict(), "models/lstm_best.pt")
with open("runs/lstm_result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))
assert test_mse < .6 * naive_mse and test_mse < .02, "LSTM did not beat baseline"
print("TASK 7 PASSED")
