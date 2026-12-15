# -*- coding: utf-8 -*-
"""训练价值网络: 局面特征 -> 当前行棋方胜率(tanh)。供 server.py 导入 ValueNet。"""
import os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as FN
from torch.utils.data import Dataset, DataLoader
N=19
BASE=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.join(BASE,'data'); MODEL=os.path.join(BASE,'model')
MAP=np.zeros((8,N*N),dtype=np.int64)
for y in range(N):
    for x in range(N):
        p=y*N+x
        T=[(x,y),(y,x),(N-1-x,y),(x,N-1-y),(N-1-x,N-1-y),
           (y,N-1-x),(N-1-y,x),(N-1-y,N-1-x)]
        for k,(nx,ny) in enumerate(T): MAP[k][p]=ny*N+nx
INV=np.zeros((8,N*N),dtype=np.int64)
for k in range(8):
    for p in range(N*N): INV[k][MAP[k][p]]=p

class ValueNet(nn.Module):
    def __init__(self,ch=32,blocks=2):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(6,ch,3,padding=1,bias=False),nn.BatchNorm2d(ch),nn.ReLU())
        self.blks=nn.ModuleList()
        for _ in range(blocks):
            self.blks.append(nn.Sequential(
                nn.Conv2d(ch,ch,3,padding=1,bias=False),nn.BatchNorm2d(ch),nn.ReLU(),
                nn.Conv2d(ch,ch,3,padding=1,bias=False),nn.BatchNorm2d(ch)))
        self.head=nn.Sequential(nn.Conv2d(ch,4,1),nn.ReLU(),nn.Flatten(),
                                nn.Linear(4*N*N,64),nn.ReLU(),nn.Linear(64,1),nn.Tanh())
    def forward(self,x):
        x=self.stem(x)
        for b in self.blks: x=FN.relu(b(x)+x)
        return self.head(x).view(-1)

class VDS(Dataset):
    def __init__(self,F,V,aug=True): self.F=F; self.V=V; self.aug=aug
    def __len__(self): return len(self.V)
    def __getitem__(self,i): return self.F[i],float(self.V[i]),(np.random.randint(8) if self.aug else 0)

def collate(batch):
    B=len(batch)
    out=np.zeros((B,6,N*N),dtype=np.float32)
    V=np.array([b[1] for b in batch],dtype=np.float32)
    F=np.stack([b[0] for b in batch]); K=np.array([b[2] for b in batch])
    flat=F.reshape(B,6,N*N)
    for i in range(B):
        inv=INV[K[i]]
        for j in range(6): out[i,j,inv]=flat[i,j,:]
    return torch.from_numpy(out.reshape(B,6,N,N)),torch.from_numpy(V)

def main():
    epochs=int(sys.argv[1]) if len(sys.argv)>1 else 6
    F=np.load(os.path.join(DATA,'vfeat.npy')); V=np.load(os.path.join(DATA,'vlabel.npy'))
    n=len(V); ri=np.random.default_rng(42).permutation(n)
    va=ri[:max(2000,n//10)]; tr=ri[len(va):]
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(12,os.cpu_count() or 4))
    dl=DataLoader(VDS(F[tr],V[tr],True),batch_size=256,shuffle=True,num_workers=0,collate_fn=collate,drop_last=True)
    dlv=DataLoader(VDS(F[va],V[va],False),batch_size=256,shuffle=False,num_workers=0,collate_fn=collate)
    model=ValueNet().to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=0.002,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    t0=time.time()
    for ep in range(epochs):
        model.train(); ls=0; nb=0
        for x,y in dl:
            x,y=x.to(dev),y.to(dev)
            loss=FN.mse_loss(model(x),y)
            opt.zero_grad(); loss.backward(); opt.step(); ls+=loss.item(); nb+=1
        sched.step()
        model.eval(); se=0; correct=0; tot=0
        with torch.no_grad():
            for x,y in dlv:
                x,y=x.to(dev),y.to(dev); pred=model(x)
                se+=((pred-y)**2).sum().item(); correct+=((pred>=0)==(y>=0)).sum().item(); tot+=y.size(0)
        acc=correct/tot
        print(f'ep{ep+1}/{epochs} loss={ls/nb:.4f} val_acc={acc*100:.1f}% {time.time()-t0:.0f}s',flush=True)
        torch.save({'state':model.state_dict(),'epoch':ep+1,'val_acc':acc,'val_mse':se/tot},os.path.join(MODEL,'value.pt'))
    print('DONE',flush=True)

if __name__=='__main__': main()
