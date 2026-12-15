# -*- coding: utf-8 -*-
"""对杀战术阅读: 气数竞赛/征子/打吃/提子/救棋, 给策略选择确定性加分。"""
import numpy as np
from engine import N, NB, group, play
from global_sense import is_dead_group, is_alive_group

def ladder_capture(b,head,attacker,max_depth=16):
    bd=b.copy()
    for _ in range(max_depth):
        st,libs=group(bd,head,-attacker)
        if not st or len(libs)==0: return True
        if len(libs)>=3: return False
        best=None; best_libs=-1; best_bd=None
        for lib in libs:
            r=play(bd,lib,-attacker)
            if r is None: continue
            b2,cap=r
            nl=99 if cap>0 else len(group(b2,lib,-attacker)[1])
            if nl>best_libs: best_libs=nl; best=lib; best_bd=b2
        if best is None: return True
        bd=best_bd
        st2,libs2=group(bd,best,-attacker)
        atari_ok=False
        for lib in libs2:
            r=play(bd,lib,attacker)
            if r is None: continue
            b3,cap=r
            if cap>0: return True
            if len(group(b3,best,-attacker)[1])<=1: bd=b3; atari_ok=True; break
        if not atari_ok: return False
    return False

def capture_race(b,me):
    opp=-me
    my_atari=opp_atari=my_danger=opp_capture=ladder_win=0
    seen=bytearray(N*N)
    for p in range(N*N):
        color=b[p]
        if color==0 or seen[p]: continue
        st,libs=group(b,p,color)
        for s in st: seen[s]=1
        if len(libs)==1:
            if color==me: my_atari+=1; my_danger+=len(st)
            else:
                opp_atari+=1; opp_capture+=len(st)
                if ladder_capture(b,p,me): ladder_win+=len(st)
    return my_atari,opp_atari,my_danger,opp_capture,ladder_win

def move_tactics(b,me,p):
    r=play(b,p,me)
    if r is None: return -50.0
    b2,cap=r
    sc=cap*7.0
    st,libs=group(b2,p,me); nl=len(libs)
    if nl==1: sc-=10.0
    elif nl==2: sc-=2.0
    elif nl>=4: sc+=1.0
    opp=-me; touched=set()
    for q in NB[p]:
        if b2[q]==opp and q not in touched:
            st2,l2=group(b2,q,opp)
            for s in st2: touched.add(s)
            if len(l2)==1:
                sc+=min(len(st2),6)*1.2
                if ladder_capture(b2,q,me): sc+=min(len(st2),8)*1.5
            elif len(l2)==2: sc+=0.5
    for q in NB[p]:
        if b[q]==me:
            st3,l3=group(b,q,me)
            if len(l3)==1:
                # 已必死的块不救 —— 往里长气只是多送子
                if is_dead_group(b,q,me): continue
                # 关键(新): 已活透/能自活的块不用救 —— 补它是缓手, 该去抢大场。
                # 1气块一般不算活透, 但角上做活后的块可能满足, 保守判断。
                if is_alive_group(b,q,me,min_libs=2): continue
                st4,l4=group(b2,q,me)
                if len(l4)>=2: sc+=min(len(st3),8)*0.9
    return sc

def hot_moves(b,me):
    hot=set(); opp=-me; seen=bytearray(N*N)
    for p in range(N*N):
        color=b[p]
        if color==0 or seen[p]: continue
        st,libs=group(b,p,color)
        for s in st: seen[s]=1
        if len(libs)!=1: continue
        lib=next(iter(libs))
        if color==opp:
            r=play(b,lib,me)
            if r is not None and r[1]>0: hot.add(lib)   # 能提子的点, 保留
        else:
            # 关键: 己方必死块的气点不强制纳入候选, 不再往死子里填
            if not is_dead_group(b,p,color): hot.add(lib)
    return hot

def tactical_boost(b,me,cand):
    my_atari,opp_atari,my_danger,opp_capture,ladder_win=capture_race(b,me)
    if my_atari==0 and opp_atari==0: return {},0.0
    intensity=min(1.0,(my_danger+opp_capture+ladder_win)/12.0)
    return {p:move_tactics(b,me,p) for p in cand},intensity
