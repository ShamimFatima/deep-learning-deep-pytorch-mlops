import json,torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch.nn as nn
from data import CLASSES,get_loaders
from engine import evaluate,fit
from models import SmallCNN,count_params

torch.manual_seed(42)
torch.set_num_threads(2)
train_loader,val_loader,test_loader=get_loaders(batch_size=128)
model=SmallCNN()
n_params=count_params(model)
assert n_params==218682
opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4)
scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=8)
hist=fit(model,train_loader,val_loader,opt,epochs=8,scheduler=scheduler,
         patience=3,ckpt_path="models/cnn_best.pt",
         history_path="runs/cnn_history.json")
tl,ta=evaluate(model,test_loader,nn.CrossEntropyLoss())
print("CNN test loss:",tl,"accuracy:",ta)

cm=torch.zeros(10,10,dtype=torch.long)
model.eval()
with torch.no_grad():
    for xb,yb in test_loader:
        pred=model(xb).argmax(1)
        cm+=torch.bincount(yb*10+pred,minlength=100).view(10,10)
per_class=(cm.diag().float()/cm.sum(1)).tolist()
for name,acc in sorted(zip(CLASSES,per_class),key=lambda x:x[1]):
    print(name,round(acc,4))
off=cm.clone()
off.fill_diagonal_(0)
t,p=divmod(int(off.argmax()),10)
print("Most confused:",CLASSES[t],"->",CLASSES[p],int(off[t,p]))

mlp_hist=json.load(open("runs/mlp_history.json"))
fig,axes=plt.subplots(1,2,figsize=(11,4))
for h,label in [(mlp_hist,"MLP"),(hist,"CNN")]:
    ep=[x["epoch"] for x in h]
    axes[0].plot(ep,[x["train_loss"] for x in h],"--",label=label+" train")
    axes[0].plot(ep,[x["val_loss"] for x in h],label=label+" val")
    axes[1].plot(ep,[x["val_acc"] for x in h],label=label)
for ax in axes:
    ax.legend()
    ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig("runs/curves.png",dpi=100)
json.dump({"params":n_params,"test_loss":tl,"test_acc":ta,
           "epochs_run":len(hist),"per_class_acc":dict(zip(CLASSES,per_class)),
           "most_confused":[CLASSES[t],CLASSES[p],int(off[t,p])]},
          open("runs/cnn_result.json","w"),indent=2)
print("CNN results and learning curves saved")
