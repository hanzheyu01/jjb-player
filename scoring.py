# -*- coding: utf-8 -*-
"""中国规则数子法形势判断 + 智能数目。
- method='count' (终局): flood-fill 空域, 只邻接一方的算该方地; 识别死子后精确数子
- method='influence' (中盘): 势力图(与前端一致的 (4.5-d)/4.5 权重)估算, 平滑合理
"""
import numpy as np
from engine import N, NB, group

def _empty_regions(b):
    seen=bytearray(N*N); regions=[]
    for p in range(N*N):
        if b[p]!=0 or seen[p]: continue
        stack=[p]; seen[p]=1; pts=[]; borders=set()
        while stack:
            q=stack.pop(); pts.append(q)
            for r in NB[q]:
                if b[r]==0:
                    if not seen[r]: seen[r]=1; stack.append(r)
                else: borders.add(int(b[r]))
        regions.append((pts,borders))
    return regions

def _stones_and_libs(b,color):
    seen=bytearray(N*N); out=[]
    for p in range(N*N):
        if b[p]==color and not seen[p]:
            st,libs=group(b,p,color)
            for s in st: seen[s]=1
            out.append((st,libs))
    return out

def _has_two_eyes(b,stones,libs):
    color=b[stones[0]]; eye_pts=[]
    for lib in libs:
        enemy=sum(1 for r in NB[lib] if b[r]==-color)
        own=sum(1 for r in NB[lib] if b[r]==color)
        if enemy==0 and own>=3: eye_pts.append(lib)
    if len(eye_pts)>=2:
        for i in range(len(eye_pts)):
            for j in range(i+1,len(eye_pts)):
                if eye_pts[j] not in NB[eye_pts[i]]: return True
    return False

def influence(b):
    inf=np.zeros(N*N,dtype=np.float32)
    for i in range(N*N):
        s=b[i]
        if not s: continue
        x,y=i%N,i//N
        for dy in range(-4,5):
            for dx in range(-4,5):
                nx,ny=x+dx,y+dy
                if nx<0 or nx>=N or ny<0 or ny>=N: continue
                d=abs(dx)+abs(dy)
                if d>4: continue
                inf[ny*N+nx]+=s*(4.5-d)/4.5
    return inf

def count(board,komi=7.5,method='auto',dead_mode='auto',dead=None):
    b=np.array(board,dtype=np.int8).copy()
    if method=='auto': method='count' if dead_mode=='auto' else 'influence'
    dead_b=dead_w=0
    # 手动死子: 用户点选的死子坐标直接提掉, 不再自动判死
    if dead is not None and method=='count':
        for p in dead:
            p=int(p)
            if 0<=p<N*N:
                if b[p]==1: dead_b+=1
                elif b[p]==-1: dead_w+=1
                b[p]=0
        dead_mode='manual'
    elif method=='count' and dead_mode=='auto':
        for _ in range(4):
            changed=False
            for color in (1,-1):
                opp=-color
                for st,libs in _stones_and_libs(b,color):
                    if len(libs)>2 or _has_two_eyes(b,st,libs): continue
                    around_opp=around_self=0
                    for lib in libs:
                        for r in NB[lib]:
                            if b[r]==opp: around_opp+=1
                            elif b[r]==color: around_self+=1
                    if len(libs)<=1 or around_opp>around_self:
                        for s in st: b[s]=0
                        if color==1: dead_b+=len(st)
                        else: dead_w+=len(st)
                        changed=True; break
                if changed: break
            if not changed: break
    owner=np.zeros(N*N,dtype=np.int8)
    if method=='count':
        tb=tw=0
        for pts,borders in _empty_regions(b):
            if borders=={1}:
                for p in pts: owner[p]=1
                tb+=len(pts)
            elif borders=={-1}:
                for p in pts: owner[p]=-1
                tw+=len(pts)
        bs=int((b==1).sum()); ws=int((b==-1).sum())
        black=bs+tb; white=ws+tw
    else:
        inf=influence(b); tb=tw=0
        for p in range(N*N):
            if b[p]!=0: continue
            if inf[p]>0.6: owner[p]=1; tb+=1
            elif inf[p]<-0.6: owner[p]=-1; tw+=1
        bs=int((b==1).sum()); ws=int((b==-1).sum())
        black=bs+tb; white=ws+tw
    # 中国规则数子法: 黑贴 3¾ 子 = 7.5 目, 与棋盘一半 180.5 比较。
    # 黑胜目数 = 黑点数 - 白点数 - 贴目(目)。
    #   (黑点数-3.75-180.5)×2 = (黑点数-白点数)×2/2 - 7.5 = 点数差 - 7.5
    # 即 1 子=2 目 与 贴目 7.5 目 的换算已相互抵消, 直接相减即可, 不能再乘 2。
    # 校验: 黑185子/白176子 → 9-7.5=1.5目(黑胜3/4子); 黑184/白177 → 7-7.5=-0.5目(白胜1/4子)。
    margin=round(black-white-komi,1)
    return {'black':round(black,1),'white':round(white,1),'margin':margin,
            'black_stones':bs,'white_stones':ws,'black_territory':tb,'white_territory':tw,
            'dead_black':dead_b,'dead_white':dead_w,'owner':owner.tolist(),
            'winner':1 if margin>0 else (-1 if margin<0 else 0),'method':method}
