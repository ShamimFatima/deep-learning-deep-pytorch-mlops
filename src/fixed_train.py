import json,torch
import torch.nn as nn
from torch.utils.data import DataLoader
from data import get_datasets

torch.manual_seed(0)
torch.set_num_threads(2)
train_ds,val_ds,_=get_datasets(train_subset=20000)
train_loader=DataLoader(train_ds,batch_size=128,shuffle=True,
                        generator=torch.Generator().manual_seed(0))
val_loader=DataLoader(val_ds,batch_size=500)

model=nn.Sequential(nn.Flatten(),
    nn.Linear(784,256),nn.ReLU(),nn.Dropout(0.3),
    nn.Linear(256,10))
loss_fn=nn.CrossEntropyLoss()
optimizer=torch.optim.SGD(model.parameters(),lr=0.05,momentum=0.9)

def evaluate():
    model.eval()
    correct,all_preds=0,[]
    with torch.no_grad():
        for xb,yb in val_loader:
            preds=model(xb).argmax(dim=1)
            correct+=(preds==yb).sum().item()
            all_preds.append(preds)
    return correct/len(val_ds),torch.cat(all_preds)

for epoch in range(1,4):
    model.train()
    running,batches=0.0,0
    for xb,yb in train_loader:
        optimizer.zero_grad()
        logits=model(xb)
        loss=loss_fn(logits,yb)
        loss.backward()
        optimizer.step()
        running+=loss.item()
        batches+=1
    print(f"epoch {epoch} | train loss {running/batches:.4f}")
    val_acc,_=evaluate()
    print(f"epoch {epoch} | val acc {val_acc:.4f}")

_,p1=evaluate()
_,p2=evaluate()
deterministic=torch.equal(p1,p2)
val_acc,_=evaluate()
print(f"final val acc {val_acc:.4f} | eval deterministic: {deterministic}")
json.dump({"val_acc":val_acc,"eval_deterministic":deterministic},
          open("runs/task4_fixed.json","w"),indent=2)
