import json, torch
from data import CLASSES, get_loaders, load_raw, split_indices

x,y=load_raw(True)
tr,va=split_indices(len(x))
xtr,ytr=x[tr],y[tr]
mean=xtr.mean().item()
std=xtr.std().item()
counts=torch.bincount(ytr,minlength=10)

print("Training mean:",mean,"std:",std)
for name,c in zip(CLASSES,counts.tolist()):
    print(name,c)

train,val,test=get_loaders()
xb,yb=next(iter(train))
sizes={"train":len(train.dataset),"val":len(val.dataset),"test":len(test.dataset)}
print("Batch:",xb.shape,yb.shape)
print("Split sizes:",sizes)

json.dump({"sizes":sizes,"mean":mean,"std":std,
           "class_counts":counts.tolist()},
          open("runs/task2_data.json","w"),indent=2)

assert sizes=={"train":55000,"val":5000,"test":10000}
assert abs(mean-.2860)<.002 and abs(std-.3530)<.002
print("TASK 2 PASSED")
