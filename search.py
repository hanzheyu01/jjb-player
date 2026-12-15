# -*- coding: utf-8 -*-
"""深算搜索引擎 v2 (迭代加深 + 对抗推演)
对根候选逐一模拟: 我方一手 -> 对方最佳应对 -> 我方 -> ...,
叶子用目数网络评估"十步后形势", 选最终形势最好的一手。

设计要点(吸取 v1 被浅算 3:1 反杀的教训):
- 迭代加深: 深度 4→6→8→10 逐轮递增, 每轮必须把【全部】根候选读完才生效,
  超时的残轮丢弃, 保证所有候选在【同一深度】下比较, 不会被截断深度偏置;
- 对手建模: 内部节点对手候选 3 个(策略+战术强制点), 避免把虚优当真优;
- 容差切换: 目数网络 MAE≈11 目, 噪声大 —— 只有当深算认为某候选比
  浅算首选明显更好(超过 switch_margin)才改选, 否则保留浅算首选;
- 全程带劫规则(play_ko), 推演中不会走出劫禁手。
"""
import time
import numpy as np
from engine import N, play_ko

# 叶子评估缓存: (棋盘字节, 行棋方, last) -> 目数差
_EVAL_CACHE = {}

def _eval(b, color, last):
    """叶子评估: 目数网络, 返回 color 视角终局目数差(正=领先)。"""
    key = (b.tobytes(), color, last)
    v = _EVAL_CACHE.get(key)
    if v is None:
        from server import score_est
        v = score_est(b, color, last)
        if len(_EVAL_CACHE) > 300000:
            _EVAL_CACHE.clear()
        _EVAL_CACHE[key] = v
    return v

def _moves(b, color, last, ko, lg, width):
    """内部节点候选: 策略 top-width + 对杀强制点, 全部合法(含劫规则)。"""
    from tactics import hot_moves
    out = []
    for p in np.argsort(-lg):
        if len(out) >= width:
            break
        if b[p] == 0 and play_ko(b, int(p), color, ko) is not None:
            out.append(int(p))
    for hp in hot_moves(b, color):
        if hp not in out and b[hp] == 0 and play_ko(b, hp, color, ko) is not None:
            out.append(int(hp))
    return out

def _negamax(b, color, last, ko, depth, alpha, beta, deadline, wr, wi):
    """negamax: 返回 (score, 主变列表), score 为 color 视角。"""
    if depth <= 0 or time.time() > deadline:
        return _eval(b, color, last), []
    from server import policy_logits
    lg = policy_logits(b, color, last)
    width = wr if depth >= 8 else wi
    moves = _moves(b, color, last, ko, lg, width)
    if not moves:
        return _eval(b, color, last), []
    best_v, best_pv = -1e18, []
    for p in moves:
        r = play_ko(b, p, color, ko)
        if r is None:
            continue
        b2, cap = r[0], r[1]
        nko = r[2] if r[1] > 0 else -1
        v, pv2 = _negamax(b2, -color, p, nko, depth - 1, -beta, -alpha,
                          deadline, wr, wi)
        v = -v + 0.15 * cap          # 提子是实利, 小幅加分帮助排序
        if v > best_v:
            best_v = v
            best_pv = [p] + pv2
        if best_v > alpha:
            alpha = best_v
        if alpha >= beta:
            break
    return best_v, best_pv

def has_tension(b, color):
    """局面是否存在战斗张力(有紧气/打吃/提子/救棋点)。
    平静局面深算只会放大目数网络噪声, 跳过可同时省 9 秒延迟。"""
    from tactics import hot_moves
    return len(hot_moves(b, color)) > 0

def search_move(b, me, last, ko=-1, move_num=999, cands=None,
                depth=10, time_budget=9.0, root_width=6, inner_width=2,
                switch_margin=2.5, min_depth=6):
    """深算选点(迭代加深, 仅战斗局面)。
    返回 (best_p, 所选着法的十步后我方预估目数差, 主变, 完成到的深度)。
    best_p=-1 表示无候选。
    改选条件(防噪声): ①实际完成深度 >= min_depth ②比浅算首选好超过 switch_margin。"""
    deadline = time.time() + time_budget
    _EVAL_CACHE.clear()
    legal_c = []
    for p in (cands or []):
        p = int(p)
        if b[p] == 0 and play_ko(b, p, me, ko) is not None and p not in legal_c:
            legal_c.append(p)
        if len(legal_c) >= root_width:
            break
    if not legal_c:
        from server import policy_logits
        legal_c = _moves(b, me, last, ko, policy_logits(b, me, last), root_width)
    if not legal_c:
        return -1, 0.0, [], 0
    base = legal_c[0]                        # 浅算(predict_value)首选
    values = {p: -1e18 for p in legal_c}
    pv_map = {}
    reached = 0
    for d in range(4, depth + 1, 2):
        snap_v, snap_pv = dict(values), dict(pv_map)
        complete = True
        for p in legal_c:
            r = play_ko(b, p, me, ko)
            v, pv2 = _negamax(r[0], -me, p, r[2] if r[1] > 0 else -1,
                              d - 1, -1e18, 1e18, deadline, root_width, inner_width)
            values[p] = -v + 0.15 * r[1]
            pv_map[p] = [p] + pv2
            if time.time() > deadline:
                complete = False
                break
        if complete:
            reached = d
        else:
            # 残轮丢弃, 用上一轮完整深度结果
            values, pv_map = snap_v, snap_pv
            break
        if time.time() > deadline:
            break
    best_p = max(values, key=values.get)
    # 容差+深度门槛: 深算读得够深且明显更优才改选, 防目数网络噪声带偏
    if best_p != base:
        if reached < min_depth or values[best_p] < values[base] + switch_margin:
            best_p = base
    return int(best_p), round(values[best_p], 1), pv_map.get(best_p, [best_p]), reached
