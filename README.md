# Deep Learning Deep Dive — PyTorch and MLOps

A CPU-based deep learning engineering project using PyTorch, Fashion-MNIST, CNNs, LSTMs, TorchScript, ONNX Runtime and FastAPI.

## Project Highlights
- Analytical gradient verification with autograd
- Reproducible Fashion-MNIST data pipeline
- MLP training engine with checkpointing and early stopping
- Vanishing-gradient investigation and repair
- Dropout, AdamW and regularisation experiments
- CNN with BatchNorm and confusion-matrix analysis
- LSTM forecasting against a naive baseline
- TorchScript and ONNX model export
- FastAPI inference service using ONNX Runtime

## Verified Results

| Experiment | Result |
|---|---:|
| MLP test accuracy | 87.98% |
| CNN test accuracy | 92.46% |
| CNN parameters | 218,682 |
| LSTM test MSE | 0.0130 |
| Naive forecast MSE | 0.0357 |
| ONNX parity difference | 6.68e-06 |
| PyTorch latency | 0.939 ms |
| ONNX Runtime latency | 0.154 ms |
| Final validation | 9/9 passed |

## Technology
Python, PyTorch, Torchvision, NumPy, Matplotlib, ONNX, ONNX Runtime, FastAPI, Pydantic, Uvicorn, Linux and Git.

## Structure
- `src/` — source code and experiments
- `models/` — trained and exported models
- `runs/` — metrics, histories, plots and API samples
- `validate.py` — final validation

## Run
```bash
source .venv/bin/activate
python validate.py
