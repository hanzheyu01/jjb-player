# -*- coding: utf-8 -*-
"""
AI 棋手模型服务器 (Flask)
- /move       策略网络 + 价值网络一步搜索: 选预估胜率最高的着法
- /learn      接收棋局 SGF (单局或批量), 存为学习数据
- /selfplay   AI 自我对弈生成训练数据
- /train      增量微调(策略 + 价值), 自主学习核心
- /status     模型状态
- /health     健康检查
启动: python server.py [--port 8765]
"""
import os,sys,time,json,random,re,threading
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask,request,jsonify,send_file
from engine import N,play,play_ko,group,legal,features,score

BASE=os.path.join(os.path.dirname(os.path.abspath(__file__)))
DATA=os.path.join(BASE,'data'); MODEL_DIR=os.path.join(BASE,'model')
os.makedirs(DATA,exist_ok=True); os.makedirs(MODEL_DIR,exist_ok=True)
from train_fast import SmallNet
from train_value import ValueNet
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model=SmallNet().to(dev); model.eval()
vnet=ValueNet().to(dev); vnet.eval()      # 胜率网络(±1)
snet=ValueNet().to(dev); snet.eval()      # 目数网络(输出×20=目数差)
VALUE_OK=False; SCORE_OK=False

def load_model():
    global VALUE_OK, SCORE_OK
    meta={}
    # 优先加载最新训练模型(policy_v12.pt = 职业+业余五段混合训练版);
    # 找不到时回退到原 policy.pt。这样覆盖受保护文件无需删除旧文件。
    p=os.path.join(MODEL_DIR,'policy_v12.pt')
    if not os.path.exists(p):
        p=os.path.join(MODEL_DIR,'policy.pt')
    if os.path.exists(p):
        ck=torch.load(p,map_location=dev,weights_only=False)
        sd=ck['state'] if isinstance(ck,dict) and 'state' in ck else ck
        model.load_state_dict(sd); model.eval()
        if isinstance(ck,dict):
            meta={'epoch':ck.get('epoch',0),'top1':ck.get('top1',0),
                  'top3':ck.get('top3',0),'top5':ck.get('top5',0)}
    vp=os.path.join(MODEL_DIR,'value.pt')
    if os.path.exists(vp):
        try:
            ck=torch.load(vp,map_location=dev,weights_only=False)
            vnet.load_state_dict(ck['state']); vnet.eval()
            meta['value_acc']=ck.get('val_acc',0)
            VALUE_OK=True
        except Exception as e:
            print('[value] load failed:',e,flush=True); VALUE_OK=False
    sp=os.path.join(MODEL_DIR,'score.pt')
    if os.path.exists(sp):
        try:
            ck=torch.load(sp,map_location=dev,weights_only=False)
            snet.load_state_dict(ck['state']); snet.eval()
            meta['score_mae']=ck.get('mae',0)
            SCORE_OK=True
        except Exception as e:
            print('[score] load failed:',e,flush=True); SCORE_OK=False
    return meta

META=load_model() or {'epoch':0,'top1':0}
META.setdefault('train_count',0); META.setdefault('epoch',0); META.setdefault('top1',0)
SELFPLAY_FILE=os.path.join(DATA,'selfplay.jsonl')
_lock=threading.Lock()

def policy_logits(b,me,last):
    f=features(b,me,last).astype(np.float32)
    x=torch.from_numpy(f[None]).to(dev)
    with torch.no_grad():
        return model(x)[0].cpu().numpy()

def value_wr(b,me,last):
    """胜率网络评估: 当前行棋方胜率 (-1..1)。失败返回 0。"""
    if not VALUE_OK: return 0.0
    f=features(b,me,last).astype(np.float32)
    x=torch.from_numpy(f[None]).to(dev)
    with torch.no_grad():
        return float(vnet(x)[0].item())

def score_est(b,me,last):
    """目数网络评估: 当前行棋方预估终局目数差(目, 正=领先)。失败返回 0。"""
    if not SCORE_OK: return 0.0
    f=features(b,me,last).astype(np.float32)
    x=torch.from_numpy(f[None]).to(dev)
    with torch.no_grad():
        return float(snet(x)[0].item())*20.0

def predict(b,me,last,temperature=0.0,topk=1,move_num=999,ko=-1):
    """纯策略预测(低档用): 先剔除明显废着与劫规则禁手, 再返回 (p, 概率, top5列表)"""
    from quality import move_quality
    lg=policy_logits(b,me,last).copy()
    for p in range(N*N):
        if b[p]!=0: lg[p]=-1e9; continue
        r=play_ko(b,p,me,ko)
        if r is None: lg[p]=-1e9; continue
        q=move_quality(b,me,p,r[1],move_num)
        if q < -1.5: lg[p]=-1e9            # 眼/己方地/单官/自撞气直接排除
    if temperature<=0:
        order=np.argsort(-lg)
        return int(order[0]),float(lg[order[0]]),[int(i) for i in order[:5]]
    lg2=lg.copy(); lg2[lg2<=-1e8]=-1e9
    k=min(topk,int((lg2>-1e8).sum()))
    idx=np.argpartition(lg2,-k)[-k:]
    prob=np.exp((lg2[idx]-lg2[idx].max())/temperature); prob/=prob.sum()
    return int(np.random.choice(idx,p=prob)),0.0,[int(i) for i in np.argsort(-lg)[:5]]

def tactical_risk(b2,me,p):
    """确定性战术风险 0..1: 落子后我方立即送吃/自撞气的程度, 越低越好。
    不依赖任何模型, 直接由规则算出, 保证不会因为价值网络误判而送子。"""
    if b2[p]!=me: return 1.0
    risk=0.0
    # 新子所在块的气
    st,libs=group(b2,p,me)
    if len(libs)<=1: risk+=0.6           # 新子只有一气, 立刻被打吃
    # 我方所有仅剩一气的块(送吃风险), 大块更严重
    seen=bytearray(N*N)
    for q in range(N*N):
        if b2[q]==me and not seen[q]:
            s2,l2=group(b2,q,me)
            for s in s2: seen[s]=1
            if len(l2)<=1 and len(s2)>=2:
                risk+=0.12*len(s2)
    return min(1.0,risk)

def predict_value(b,me,last,K=8,prior_w=0.68,move_num=999,ko=-1):
    """六重保障选点: 职业先验 + 棋形质量 + 目数评估 + 战术安全 + 对杀阅读 + 大局观/急所。
    核心: 先用硬规则剔废着、按劫规则排除禁手, 再把全盘急所/大场纳入候选并加权,
    避免"跟着对方走"和"只盯局部"。
    返回 (p, 我方预估目数差, model标签, top5)。"""
    from tactics import tactical_boost, hot_moves
    from quality import move_quality, quality_filter
    from global_sense import global_map, urgent_candidates
    lg=policy_logits(b,me,last)
    legal_at=lambda p: b[p]==0 and play_ko(b,p,me,ko) is not None
    cand=[p for p in np.argsort(-lg)[:max(K*3,24)] if legal_at(p)][:K*2]
    # 对杀紧急点强制纳入候选(策略网络常看不到局部杀气)
    for hp in hot_moves(b,me):
        if hp not in cand and legal_at(hp):
            cand.append(hp)
    # 大局观: 全盘急所/大场强制纳入候选(避免 AI 只会在最后一手附近打转)
    gm=global_map(b,me,last,move_num)
    for gp in urgent_candidates(b,me,last,move_num,top=8):
        if gp not in cand and legal_at(gp):
            cand.append(gp)
    if not cand:
        p,prob,top5=predict(b,me,last,move_num=move_num,ko=ko)
        return p,0.0,'policy',top5
    cap_map={}
    for p in cand:
        r=play_ko(b,p,me,ko)
        cap_map[p]=r[1] if r else 0
    # 关键: 硬规则剔废着。提子/打吃/救棋点即使规则扣分也保留(由 cap_map 判断)
    # 急所点(救自己弱块/攻对方弱块)豁免, 否则"在自己地里补活"会被误杀
    exempt={p for p,v in gm.items() if v>=0.5}
    keep,_=quality_filter(b,me,[p for p in cand if p not in exempt],cap_map,move_num)
    if keep:
        cand=[p for p,q in keep]+[p for p in cand if p in exempt]
    prior=lg[cand]-lg[cand].max(); prior=np.exp(prior); prior/=prior.sum()
    # 对杀阅读: 仅在有打吃/征子热点时启用, 平静局面不干扰
    tboost,tint=tactical_boost(b,me,cand)
    best_p=cand[0]; best_score=-1e9; best_est=0.0; scored=[]
    for i,p in enumerate(cand):
        r=play_ko(b,p,me,ko); b2=r[0] if r else b
        # 目数评估: 落子后轮到对手, 网络估的是对手视角目数差, 取反=我方视角
        if SCORE_OK:
            opp_est=score_est(b2,-me,p)
            my_est=-opp_est
            est_term=max(-1.0,min(1.0,my_est/20.0))   # 归一化 ±20目
        else:
            my_est=0.0; est_term=0.0
        # 战术安全: 送吃直接重罚
        tr=tactical_risk(b2,me,p)
        # 对杀加分: 紧局时权重更高 (提子/打吃/征子/救棋)
        tac=max(-1.0,min(1.0,tboost.get(p,0.0)/8.0))
        tac_w=0.12+0.28*tint
        # 硬规则: 能直接提子的手优先(提子是实打实收益, 不该被职业先验压制)
        cap_now=cap_map.get(p,0)
        cap_bonus=min(1.0,cap_now/3.0)*0.35 if cap_now>0 else 0.0
        # 棋形质量: 正常着法≈0, 贴厚壁/单官略负。作为软分防止边缘手被选中
        q=move_quality(b,me,p,cap_now,move_num)
        q_term=max(-1.0,min(1.0,q/2.0))
        # 大局分: 急所/大场加分, 盲目跟随对方小棋降权
        g=max(-1.5,min(1.5,gm.get(p,0.0)))
        sc=(float(prior[i])*prior_w + est_term*0.07 + (1.0-tr)*0.30 +
            tac*tac_w + cap_bonus + q_term*0.18 + g*0.34)
        scored.append((sc,p,my_est))
        if sc>best_score: best_score=sc; best_p=p; best_est=my_est
    scored.sort(reverse=True)
    tag='tactics' if tint>0.15 else 'score-search'
    return int(best_p),round(best_est,1),tag,[x[1] for x in scored[:5]]

def sgf_to_moves(sgf):
    re_=re.compile(r';([BW])\[([a-s]{0,2})\]')
    out=[]
    for col,co in re_.findall(sgf):
        if len(co)!=2: continue
        p=(ord(co[1])-97)*N+(ord(co[0])-97)
        if 0<=p<N*N: out.append((p,1 if col=='B' else -1))
    return out

app=Flask(__name__)

@app.route('/')
def index():
    for p in (os.path.join(BASE,'ai-chess-player.html'),
              os.path.join(os.path.dirname(BASE),'ai-chess-player.html')):
        if os.path.exists(p): return send_file(p)
    return 'ai-chess-player.html not found',404

@app.route('/health')
def health():
    return jsonify({'ok':True})

@app.route('/status')
def status():
    try:
        from katago_bridge import available as kavail
        katago_ok=kavail()
    except Exception:
        katago_ok=False
    return jsonify({'ok':True,'model':'策略+目数网络','device':str(dev),
        'katago':katago_ok,'value':VALUE_OK,'score':SCORE_OK,
        'value_acc':round(META.get('value_acc',0),4),
        'score_mae':round(META.get('score_mae',0),2),
        'epoch':META.get('epoch',0),'top1':round(META.get('top1',0),4),
        'train_count':META.get('train_count',0),
        'selfplay_games':sum(1 for _ in open(SELFPLAY_FILE,encoding='utf-8')) if os.path.exists(SELFPLAY_FILE) else 0})

@app.route('/score',methods=['POST'])
def score_position():
    """形势判断 / 智能数目: 返回黑白目数、领先落后、地盘归属图。
    mode='final' 终局数子(中国规则, 提死子); mode='estimate'(默认) 中盘势力估算。"""
    d=request.get_json(force=True) if request.data else {}
    board=d.get('board')
    if board is None or len(board)!=361: return jsonify({'error':'board must be 361'}),400
    handicap=int(d.get('handicap',0))
    komi=0.5 if handicap>0 else 7.5
    mode=d.get('mode','estimate')
    from scoring import count
    try:
        if mode=='manual':
            # 手动数棋: 用户点选死子坐标列表, 中国规则按死子提掉后数子
            dead=d.get('dead',[])
            r=count(np.array(board,dtype=np.int8),komi=komi,method='count',dead=dead)
        elif mode=='final':
            r=count(np.array(board,dtype=np.int8),komi=komi,method='count',dead_mode='auto')
        else:
            r=count(np.array(board,dtype=np.int8),komi=komi,method='influence',dead_mode='none')
        return jsonify(r)
    except Exception as e:
        return jsonify({'error':str(e)}),500

@app.route('/move',methods=['POST'])
def move():
    d=request.get_json(force=True)
    board=d.get('board'); me=int(d.get('color',1)); last=int(d.get('last',-1))
    if board is None or len(board)!=361: return jsonify({'error':'board must be 361'}),400
    b=np.array(board,dtype=np.int8)
    move_num=int(d.get('moveNum',999)); passes=int(d.get('passes',0))
    ko=int(d.get('ko',-1))                       # 劫规则: 该点禁止立即回提
    if not legal(b,me): return jsonify({'p':-1,'pass':True,'estimate':None})
    # 终局主动停手: 只在领先且局面无争点时, 避免继续下单官/填眼
    try:
        from quality import should_pass
        if should_pass(b,me,score_est(b,me,last),move_num,passes):
            return jsonify({'p':-1,'pass':True,'estimate':None,'model':'endgame'})
    except Exception:
        pass
    level=int(d.get('level',3))
    # usekatago=0 可强制走旧的"价值搜索+深算"逻辑(A/B 对照组用), 默认 1 走 KataGo
    use_katago = str(d.get('usekatago','1')) != '0'
    # 强手档(3): KataGo 强引擎优先。genmove 受 maxVisits 约束自动停,
    # 成功即返回职业级着法; 失败/无二进制时静默回退价值搜索。
    if level==3 and use_katago and os.environ.get('KATAGO','1')=='1':
        try:
            from katago_bridge import get_engine
            r=get_engine().analyse(b,me,komi=7.5,ko=ko)
            p=int(r['p'])
            # 劫禁点/非法点: 取 KataGo 的次优候选, 再退价值搜索
            if p>=0 and (b[p]!=0 or play_ko(b,p,me,ko) is None):
                p=-1
                for cp,_,_ in r.get('candidates',[])[1:]:
                    cp=int(cp)
                    if b[cp]==0 and play_ko(b,cp,me,ko) is not None:
                        p=cp; break
            # 对杀守卫: KataGo 小网络在多气贴身对杀中可能脱先跑大场。
            # 若检测到高危对杀且 KataGo 着法脱离战场, 从对杀急所里确定性选点。
            model_tag='katago'
            use_guard = str(d.get('useguard','1')) != '0'
            if p>=0 and use_guard:
                try:
                    from fight_guard import guard_move
                    gp,ginfo=guard_move(b,me,p,ko=ko)
                    if gp>=0 and b[gp]==0 and play_ko(b,gp,me,ko) is not None:
                        p=gp; model_tag='katago+对杀守卫'
                except Exception as ge:
                    print('[fight_guard] skip:',ge,flush=True)
            if p>=0:
                # 胜率/目数 KataGo genmove 不返回, 用现有网络补; 中盘估计即落子后的领先目数
                est=None
                try:
                    r2=play_ko(b,p,me,ko)
                    if r2 is not None:
                        est=round(-score_est(r2[0],-me,p),1)
                except Exception:
                    pass
                resp={'p':p,'prob':0,'top5':[],'winrate':r.get('winrate'),
                      'estimate':est,'coord':chr(97+p%N)+chr(97+p//N),
                      'model':model_tag,'pass':False}
                if r.get('pv'):
                    resp['pv']=r['pv']
                return jsonify(resp)
        except Exception as e:
            print('[katago] fallback:',e,flush=True)  # 回退价值搜索
    if level>=2:
        K=8 if level==3 else 5
        p,est,tag,top5=predict_value(b,me,last,K=K,move_num=move_num,ko=ko)
        pv_out=None; depth_out=0
        # 强手档: 深算推演 —— 仅战斗局面(有紧气/打吃/提子点)才启动,
        # 对候选逐一模拟双方对抗到10手后用十步后形势重排序; 平静局面跳过(省9秒且防噪声)
        if level==3 and SCORE_OK:
            try:
                from search import search_move, has_tension
                if has_tension(b,me):
                    cands=[p]+[int(x) for x in top5 if x!=p]
                    sp,sv,pv,sd=search_move(b,me,last,ko=ko,move_num=move_num,
                                            cands=cands,depth=10,time_budget=9.0)
                    if sp>=0:
                        p,est,tag=sp,sv,'deep-search'
                        pv_out=pv; depth_out=sd
            except Exception as e:
                print('[search] fallback:',e,flush=True)
        resp={'p':int(p),'prob':0,'top5':[int(x) for x in top5],'winrate':None,
                        'estimate':est,'pass':False,
                        'coord':chr(97+p%N)+chr(97+p//N),'model':tag}
        if pv_out: resp['pv']=[chr(97+x%N)+chr(97+x//N) for x in pv_out]; resp['depth']=depth_out
        return jsonify(resp)
    temp=0.9
    p,prob,top5=predict(b,me,last,temperature=temp,topk=5,move_num=move_num,ko=ko)
    return jsonify({'p':int(p),'prob':round(prob,4),'top5':top5,'winrate':None,'estimate':None,
                    'pass':False,'coord':chr(97+p%N)+chr(97+p//N),'model':'policy'})

@app.route('/learn',methods=['POST'])
def learn():
    """接收棋局 SGF (单局 sgf 或批量 sgfs 列表), 存盘作为学习数据。"""
    d=request.get_json(force=True)
    sgfs=d.get('sgfs') or ([d['sgf']] if d.get('sgf') else [])
    total=0; added=0
    with open(SELFPLAY_FILE,'a',encoding='utf-8') as f:
        for sgf in sgfs:
            moves=sgf_to_moves(sgf)
            if len(moves)<4: continue
            # 解析胜负结果
            m=re.search(r'RE\[([BW])\+',sgf)
            winner=1 if (m and m.group(1)=='B') else (-1 if m else 0)
            f.write(json.dumps({'ts':time.time(),'src':d.get('src','external'),
                                'moves':moves,'winner':winner})+'\n')
            added+=1; total+=len(moves)
    return jsonify({'ok':True,'games':added,'moves':total})

@app.route('/selfplay',methods=['POST'])
def selfplay():
    d=request.get_json(force=True) if request.data else {}
    maxmove=int(d.get('maxmove',220))
    b=np.zeros(N*N,dtype=np.int8); last=-1; moves=[]; passcnt=0
    for t in range(maxmove):
        me=1 if t%2==0 else -1
        if not legal(b,me):
            passcnt+=1
            if passcnt>=2: break
            continue
        p,_,_=predict(b,me,last,temperature=0.8,topk=7)
        r=play(b,p,me)
        if r is None: passcnt+=1; continue
        b=r[0] if isinstance(r,tuple) else r; last=p; moves.append((p,me)); passcnt=0
    sb,sw=score(b)
    sgf='(;GM[1]FF[4]SZ[19]KM[7.5]RE['+('B+' if sb>sw else 'W+')+str(abs(sb-sw))+']'
    for p,c in moves:
        sgf+=';'+('B' if c==1 else 'W')+'['+chr(97+p%N)+chr(97+p//N)+']'
    sgf+=')'
    with open(SELFPLAY_FILE,'a',encoding='utf-8') as f:
        f.write(json.dumps({'ts':time.time(),'src':'selfplay','moves':moves,'sb':sb,'sw':sw})+'\n')
    return jsonify({'ok':True,'moves':len(moves),'score':[sb,sw],'sgf':sgf})

@app.route('/train',methods=['POST'])
def train_incremental():
    """增量学习: 策略只模仿胜方着法; 价值网络从每局胜负学局面->目数/胜负。
    注意: 无胜负信息的棋(用户对局未终局)只学策略, 不产生错误价值标签。
    """
    d=request.get_json(force=True) if request.data else {}
    steps=int(d.get('steps',60))
    maxhand=int(d.get('maxhand',80))     # 每局最多取前N手, 防长局构造样本过慢
    if not os.path.exists(SELFPLAY_FILE):
        return jsonify({'error':'no data, call /selfplay or /learn first'}),400
    records=[]
    for line in open(SELFPLAY_FILE,encoding='utf-8'):
        try: records.append(json.loads(line))
        except Exception: pass
    if not records: return jsonify({'error':'empty data'}),400
    fs=[]; ls=[]                       # 策略样本
    vfs=[]; vls=[]                     # 价值样本
    for rec in records[-400:]:
        moves=[tuple(m) for m in rec['moves']][:maxhand]
        if not moves: continue
        winner=rec.get('winner',0)
        if not winner and 'sb' in rec:
            winner=1 if rec.get('sb',0)>rec.get('sw',0) else -1
        take_all=rec.get('src')=='external'
        has_result=bool(winner)        # 有胜负才能产生价值标签
        b=np.zeros(N*N,dtype=np.int8); last=-1
        for p,c in moves:
            if b[p]!=0: break
            if take_all or c==winner or not has_result:
                fs.append(features(b,c,last)); ls.append(p)
            if has_result:
                vfs.append(features(b,c,last)); vls.append(1.0 if c==winner else -1.0)
            r=play(b,p,c)
            if r is None: break
            b=r[0] if isinstance(r,tuple) else r; last=p
    info={'policy_samples':len(ls),'value_samples':len(vls)}
    if len(ls)>=10:
        X=torch.from_numpy(np.stack(fs).astype(np.float32))
        Y=torch.from_numpy(np.array(ls,dtype=np.int64))
        model.train(); opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        losses=[]
        for s in range(steps):
            idx=torch.randint(0,len(Y),(min(256,len(Y)),))
            x,y=X[idx].to(dev),Y[idx].to(dev)
            loss=F.cross_entropy(model(x),y)
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        model.eval()
        info['policy_loss']=[round(losses[0],4),round(losses[-1],4)]
    if VALUE_OK and len(vls)>=10:
        VX=torch.from_numpy(np.stack(vfs).astype(np.float32))
        VY=torch.from_numpy(np.array(vls,dtype=np.float32))
        vnet.train(); vopt=torch.optim.Adam(vnet.parameters(),lr=1e-4)
        vlosses=[]
        for s in range(steps):
            idx=torch.randint(0,len(VY),(min(256,len(VY)),))
            x,y=VX[idx].to(dev),VY[idx].to(dev)
            loss=F.mse_loss(vnet(x),y)
            vopt.zero_grad(); loss.backward(); vopt.step(); vlosses.append(loss.item())
        vnet.eval()
        info['value_loss']=[round(vlosses[0],4),round(vlosses[-1],4)]
        ck=torch.load(os.path.join(MODEL_DIR,'value.pt'),map_location=dev,weights_only=False) \
           if os.path.exists(os.path.join(MODEL_DIR,'value.pt')) else {}
        ck['state']=vnet.state_dict()
        torch.save(ck,os.path.join(MODEL_DIR,'value.pt'))
    META['train_count']+=steps
    torch.save({'state':model.state_dict(),**META},os.path.join(MODEL_DIR,'policy.pt'))
    info['train_count']=META['train_count']
    return jsonify({'ok':True,**info})

@app.route('/reset',methods=['POST'])
def reset():
    global META
    META=load_model() or META
    return jsonify({'ok':True,'msg':'model reloaded from disk'})

if __name__=='__main__':
    port=int(os.environ.get('PORT','3000'))
    if '--port' in sys.argv: port=int(sys.argv[sys.argv.index('--port')+1])
    host=os.environ.get('HOST','0.0.0.0')
    print(f'model server on http://{host}:{port} device={dev} value={VALUE_OK} meta={META}',flush=True)
    app.run(host=host,port=port,threaded=True)
