# -*- coding: utf-8 -*-
"""内存友好的快速训练: int8原数据常驻, batch内在线8路增强(向量化), 轻量CNN。"""
import os,sys,time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as FN
from torch.utils.data import Dataset,DataLoader

N=19
BASE=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.join(BASE,'data'); MODEL=os.path.join(BASE,'model')

# 8 种对称变换的坐标映射, MAP[k][p]=p变换后的新位置
MAP=np.zeros((8,N*N),dtype=np.int64)
for y in range(N):
    for x in range(N):
        p=y*N+x
        T=[(x,y),(y,x),(N-1-x,y),(x,N-1-y),(N-1-x,N-1-y),
           (y,N-1-x),(N-1-y,x),(N-1-y,N-1-x)]
        for k,(nx,ny) in enumerate(T): MAP[k][p]=ny*N+nx
# 逆映射: INV[k][new]=old, 用于批量重排
INV=np.zeros((8,N*N),dtype=np.int64)
for k in range(8):
    for p in range(N*N): INV[k][MAP[k][p]]=p

class SmallNet(nn.Module):
    def __init__(self,ch=32,blocks=2):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(6,ch,3,padding=1,bias=False),nn.BatchNorm2d(ch),nn.ReLU())
        self.blks=nn.ModuleList()
        for _ in range(blocks):
            self.blks.append(nn.Sequential(
                nn.Conv2d(ch,ch,3,padding=1,bias=False),nn.BatchNorm2d(ch),nn.ReLU(),
                nn.Conv2d(ch,ch,3,padding=1,bias=False),nn.BatchNorm2d(ch)))
        self.head=nn.Conv2d(ch,1,1)
    def forward(self,x):
        x=self.stem(x)
        for b in self.blks: x=FN.relu(b(x)+x)
        return self.head(x).view(-1,N*N)

class AugDS(Dataset):
    """原数据int8常驻; __getitem__ 返回单样本+随机变换k; collate时批量重排"""
    def __init__(self,F,L,aug=True):
        self.F=F; self.L=L; self.aug=aug
    def __len__(self): return len(self.L)
    def __getitem__(self,i):
        k=np.random.randint(8) if self.aug else 0
        return self.F[i],int(self.L[i]),k

def collate(batch):
    F=np.stack([b[0] for b in batch])              # (B,6,19,19) int8
    L=np.array([b[1] for b in batch],dtype=np.int64)
    K=np.array([b[2] for b in batch])
    Bsz=len(batch)
    out=np.zeros((Bsz,6,N*N),dtype=np.float32)
    flat=F.reshape(Bsz,6,N*N)
    # INV[k][new]=old: 变换后位置 new 取源位置 old 的值
    for i in range(Bsz):
        inv=INV[K[i]]
        for j in range(6):
            out[i,j,inv]=flat[i,j,:]
    out=out.reshape(Bsz,6,N,N)
    newL=np.array([MAP[k][L[i]] for i,k in enumerate(K)],dtype=np.int64)
    return torch.from_numpy(out),torch.from_numpy(newL)

def evaluate(model,dl,dev):
    model.eval(); c1=c3=c5=tot=0
    with torch.no_grad():
        for x,y in dl:
            x,y=x.to(dev),y.to(dev)
            top=model(x).topk(5,dim=1).indices
            c1+=(top[:,0]==y).sum().item()
            c3+=(top[:,:3]==y.unsqueeze(1)).any(1).sum().item()
            c5+=(top[:,:5]==y.unsqueeze(1)).any(1).sum().item()
            tot+=y.size(0)
    model.train(); return c1/tot,c3/tot,c5/tot

def main():
    epochs=int(sys.argv[1]) if len(sys.argv)>1 else 8
    maxsamples=int(sys.argv[2]) if len(sys.argv)>2 else 0
    FEAT=np.load(os.path.join(DATA,'feat.npy'))
    LB=np.load(os.path.join(DATA,'label.npy'))
    if maxsamples and len(LB)>maxsamples:
        idx=np.random.default_rng(1).choice(len(LB),maxsamples,replace=False)
        FEAT=FEAT[idx]; LB=LB[idx]
    n=len(LB); ri=np.random.default_rng(42).permutation(n)
    va=ri[:max(2000,n//10)]; tr=ri[len(va):]
    print(f'train {len(tr)} val {len(va)} (int8常驻 {FEAT.nbytes/1e6:.0f}MB)',flush=True)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(12,os.cpu_count() or 4))
    bs=256
    dl=DataLoader(AugDS(FEAT[tr],LB[tr],aug=True),batch_size=bs,shuffle=True,
                  num_workers=0,collate_fn=collate,drop_last=True)
    dlv=DataLoader(AugDS(FEAT[va],LB[va],aug=False),batch_size=bs,shuffle=False,
                   num_workers=0,collate_fn=collate)
    model=SmallNet().to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=0.003,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    best=0; t0=time.time()
    for ep in range(epochs):
        model.train(); ls=0; nb=0
        for x,y in dl:
            x,y=x.to(dev),y.to(dev)
            loss=FN.cross_entropy(model(x),y)
            opt.zero_grad(); loss.backward(); opt.step()
            ls+=loss.item(); nb+=1
        sched.step()
        c1,c3,c5=evaluate(model,dlv,dev)
        print(f'ep{ep+1}/{epochs} loss={ls/nb:.3f} top1={c1*100:.1f}% top3={c3*100:.1f}% top5={c5*100:.1f}% {time.time()-t0:.0f}s',flush=True)
        if c1>best:
            best=c1
            torch.save({'state':model.state_dict(),'epoch':ep+1,'top1':c1,'top3':c3,'top5':c5},
                       os.path.join(MODEL,'policy.pt'))
    print(f'BEST top1={best*100:.1f}%',flush=True)

if __name__=='__main__': main()
