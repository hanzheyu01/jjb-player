# -*- coding: utf-8 -*-
"""围棋规则引擎: 提子/气/合法手/终局数目。board: numpy int8 长度361, 1=黑 -1=白 0=空"""
import numpy as np
N=19
NB=[]
for p in range(N*N):
    x,y=p%N,p//N; r=[]
    if x>0:r.append(p-1)
    if x<N-1:r.append(p+1)
    if y>0:r.append(p-N)
    if y<N-1:r.append(p+N)
    NB.append(r)

def group(b,p,color):
    seen=bytearray(N*N); seen[p]=1; st=[p]; stones=[]; libs=set()
    while st:
        q=st.pop(); stones.append(q)
        for r in NB[q]:
            if b[r]==0: libs.add(r)
            elif b[r]==color and not seen[r]: seen[r]=1; st.append(r)
    return stones,libs

def play(b,p,c):
    """返回 (新棋盘, 提子数) 或 None(非法)"""
    if b[p]!=0: return None
    b2=b.copy(); b2[p]=c; opp=-c; cap=0
    for q in NB[p]:
        if b2[q]==opp:
            st,l=group(b2,q,opp)
            if not l:
                for s in st: b2[s]=0; cap+=1
    st,l=group(b2,p,c)
    if not l: return None
    return b2,cap

def play_ko(b,p,c,ko=-1):
    """带劫规则的落子: 禁止在劫点立即回提(简单劫)。
    ko 为当前禁止落子的点(-1 表示无劫)。
    返回 (新棋盘, 提子数, 新劫点) 或 None(非法)。"""
    if p==ko: return None                 # 立即回提 → 违反劫规则
    if b[p]!=0: return None
    b2=b.copy(); b2[p]=c; opp=-c; cap=0; taken=-1
    for q in NB[p]:
        if b2[q]==opp:
            st,l=group(b2,q,opp)
            if not l:
                if len(st)==1: taken=q   # 记录被提的单子位置
                for s in st: b2[s]=0; cap+=1
    st,l=group(b2,p,c)
    if not l: return None
    # 简单劫: 只提一子、己方也只有一子、且只剩一气 → 对方下一手不能立刻回提
    new_ko = taken if (cap==1 and len(st)==1 and len(l)==1 and taken>=0) else -1
    return b2,cap,new_ko

def legal(b,c):
    """返回所有合法手 index 列表"""
    out=[]
    for p in range(N*N):
        if b[p]!=0: continue
        # 快速排除: 落子后至少一气或能吃子
        ok=False
        for q in NB[p]:
            if b[q]==0: ok=True; break
        if ok: out.append(p); continue
        r=play(b,p,c)
        if r is not None: out.append(p)
    return out

def group_visited(b,p,color,visited):
    """带外部 visited 的连通块查询, 返回 (块内子列表, 气集合)"""
    visited[p]=1; st=[p]; stones=[]; libs=set()
    while st:
        q=st.pop(); stones.append(q)
        for r in NB[q]:
            if b[r]==0: libs.add(r)
            elif b[r]==color and not visited[r]: visited[r]=1; st.append(r)
    return stones,libs

def features(b,me,last):
    """生成 6 平面特征 (用于模型推理), 与 extract_data.py 完全一致"""
    f=np.zeros((6,N,N),dtype=np.int8); opp=-me
    f[0]=(b==me).reshape(N,N); f[1]=(b==opp).reshape(N,N)
    vis=bytearray(N*N)
    for p in range(N*N):
        if b[p]==me and not vis[p]:
            st,nl=group_visited(b,p,me,vis)
            for s in st: f[2,s//N,s%N]=min(8,len(nl))
    vis=bytearray(N*N)
    for p in range(N*N):
        if b[p]==opp and not vis[p]:
            st,nl=group_visited(b,p,opp,vis)
            for s in st: f[3,s//N,s%N]=min(8,len(nl))
    if last>=0: f[4,last//N,last%N]=1
    for y in (2,3,15,16):
        for x in (2,3,15,16): f[5,y,x]=1
    return f

def score(b):
    """简单数目: 棋子数 + 领地估算(空点归属按邻接)"""
    black=int((b==1).sum()); white=int((b==-1).sum())
    # 空点归属: 邻接哪方多算哪方
    terr_b=terr_w=0
    for p in range(N*N):
        if b[p]!=0: continue
        nb=[b[q] for q in NB[p]]
        sb=nb.count(1); sw=nb.count(-1)
        if sb>sw: terr_b+=1
        elif sw>sb: terr_w+=1
    return black+terr_b, white+terr_w
