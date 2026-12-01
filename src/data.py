import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

DATA_DIR = os.path.expanduser("~/dl-lab/data")
MEAN, STD = 0.2860, 0.3530
CLASSES = ["T-shirt/top","Trouser","Pullover","Dress","Coat",
           "Sandal","Shirt","Sneaker","Bag","Ankle boot"]

def load_raw(train=True):
    ds = datasets.FashionMNIST(DATA_DIR, train=train, download=True)
    return ds.data.float().div(255).unsqueeze(1), ds.targets.clone().long()

def split_indices(n, val_size=5000, seed=42):
    g = torch.Generator().manual_seed(seed)
    p = torch.randperm(n, generator=g)
    return p[val_size:], p[:val_size]

def normalize(x):
    return (x-MEAN)/STD

def get_datasets(val_size=5000, seed=42, train_subset=None):
    x,y = load_raw(True)
    xt,yt = load_raw(False)
    tr,va = split_indices(len(x),val_size,seed)
    if train_subset:
        tr=tr[:train_subset]
    return (TensorDataset(normalize(x[tr]),y[tr]),
            TensorDataset(normalize(x[va]),y[va]),
            TensorDataset(normalize(xt),yt))

def get_loaders(batch_size=128,val_size=5000,seed=42,train_subset=None):
    a,b,c=get_datasets(val_size,seed,train_subset)
    g=torch.Generator().manual_seed(seed)
    return (DataLoader(a,batch_size=batch_size,shuffle=True,generator=g),
            DataLoader(b,batch_size=512),
            DataLoader(c,batch_size=512))
