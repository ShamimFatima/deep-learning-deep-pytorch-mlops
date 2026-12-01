import json,torch
from torch.utils.data import DataLoader
from data import get_datasets
from engine import evaluate,fit
from models import MLP

torch.set_num_threads(2)
train_ds,val_ds,_=get_datasets(train_subset=2000)
val_loader=DataLoader(val_ds,batch_size=1000)
train_eval_loader=DataLoader(train_ds,batch_size=1000)

def train_loader(seed=0):
    return DataLoader(train_ds,batch_size=64,shuffle=True,
                      generator=torch.Generator().manual_seed(seed))

EPOCHS=40
configs={"no_reg":{"dropout":0.0,"weight_decay":0.0},
         "dropout_wd":{"dropout":0.5,"weight_decay":0.05}}
results={}
for name,cfg in configs.items():
    print("\n===",name,"===")
    torch.manual_seed(0)
    model=MLP(dropout=cfg["dropout"])
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,
                          weight_decay=cfg["weight_decay"])
    hist=fit(model,train_loader(),val_loader,opt,epochs=EPOCHS,
             restore_best=False,history_path=f"runs/reg_{name}.json",
             log_every=10)
    _,train_acc=evaluate(model,train_eval_loader)
    val_loss,val_acc=evaluate(model,val_loader)
    best=min(hist,key=lambda h:h["val_loss"])
    results[name]={"train_acc":train_acc,"val_acc":val_acc,
                   "gap":train_acc-val_acc,"final_val_loss":val_loss,
                   "best_val_loss":best["val_loss"],"best_epoch":best["epoch"]}

print("\n=== EARLY STOPPING ===")
torch.manual_seed(0)
model=MLP(dropout=0.0)
opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=0.0)
hist=fit(model,train_loader(),val_loader,opt,epochs=EPOCHS,
         patience=5,restore_best=True,log_every=10)
vl,va=evaluate(model,val_loader)
results["early_stopping"]={"stopped_epoch":len(hist),
                           "restored_val_loss":vl,"val_acc":va}
json.dump(results,open("runs/regularization.json","w"),indent=2)
print(json.dumps(results,indent=2))
