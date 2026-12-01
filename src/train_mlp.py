import json,os,torch
import torch.nn as nn
from data import get_loaders
from engine import evaluate,fit
from models import MLP,count_params

torch.manual_seed(42)
torch.set_num_threads(2)
subset=int(os.environ["TRAIN_SUBSET"]) if os.environ.get("TRAIN_SUBSET") else None
train_loader,val_loader,test_loader=get_loaders(batch_size=128,train_subset=subset)
model=MLP()
n_params=count_params(model)
print(model)
print("Trainable parameters:",n_params)
optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
fit(model,train_loader,val_loader,optimizer,epochs=8,
    ckpt_path="models/mlp_best.pt",history_path="runs/mlp_history.json")
test_loss,test_acc=evaluate(model,test_loader,nn.CrossEntropyLoss())
print(f"TEST loss {test_loss:.4f} accuracy {test_acc:.4f}")
json.dump({"params":n_params,"test_loss":test_loss,"test_acc":test_acc},
          open("runs/mlp_result.json","w"),indent=2)
