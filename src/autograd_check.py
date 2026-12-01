import json
import os
import torch

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

n, d = 200, 3
X = torch.randn(n, d)
w_true = torch.tensor([2.0, -3.0, 0.5])
y = X @ w_true + 1.0 + 0.01 * torch.randn(n)

def mse_loss(w, b):
    return ((X @ w + b - y) ** 2).mean()

def analytic_grad(w, b):
    r = X @ w + b - y
    return (2.0 / n) * X.T @ r, (2.0 / n) * r.sum()

w = torch.randn(d, requires_grad=True)
b = torch.zeros((), requires_grad=True)
mse_loss(w, b).backward()
gw, gb = analytic_grad(w.detach(), b.detach())
max_diff = max((w.grad-gw).abs().max().item(), (b.grad-gb).abs().item())
print("Gradient difference:", max_diff)

w = torch.zeros(d, requires_grad=True)
b = torch.zeros((), requires_grad=True)
for step in range(300):
    loss = mse_loss(w, b)
    loss.backward()
    with torch.no_grad():
        w -= 0.1 * w.grad
        b -= 0.1 * b.grad
    w.grad.zero_()
    b.grad.zero_()

os.makedirs("runs", exist_ok=True)
result = {"max_grad_diff": max_diff, "w": w.tolist(),
          "b": b.item(), "final_loss": mse_loss(w,b).item()}
json.dump(result, open("runs/task1_autograd.json","w"), indent=2)
print("Learned weights:", w.tolist(), "bias:", b.item())
assert max_diff < 1e-8
assert all(abs(a-b)<0.05 for a,b in zip(w.tolist(),[2,-3,0.5]))
print("TASK 1 PASSED")
