# -*- coding: utf-8 -*-
"""
对杀守卫: 防止 KataGo 在贴身对杀中脱先跑到别处。
背景: KataGo(b10c128) 小网络在多气对杀(双方大块互贴、气数告急但未到1气)时
      会低估生死、选择脱先占大场。本模块用确定性规则检测"必须应对的对杀",
      生成对杀急所, 供 server 在 KataGo 明显脱先时把着法拉回战场。

设计原则(避免削弱职业级 KataGo):
  - 只在"高危对杀"时介入: 我方或非活块气数≤4 且与对方块贴身互杀
  - 已活透块(is_alive_group)/必死块(is_dead_group)不参与
  - 只把 KataGo 的着法限制在"对杀急所集"内重选, 不凭空造着法
  - 返回 urgency 供 server 决定是否干预
"""
import numpy as np
from engine import N, NB, group, play
from global_sense import is_dead_group, is_alive_group

def _libs(b, p, color):
    st, libs = group(b, p, color)
    return st, libs

def find_fight(b, me):
    """检测当前行棋方 me 是否处于需要应对的贴身对杀。
    返回 dict:
      urgent: bool  是否高危对杀(需要干预)
      points: set  对杀急所(紧气/提子/救棋点), server 据此约束 KataGo
      severity: float 0..1 紧急度
    """
    opp = -me
    seen = bytearray(N * N)
    my_groups = []   # (代表点, 块集合, 气集合)
    op_groups = []
    for p in range(N * N):
        color = int(b[p])
        if color == 0 or seen[p]:
            continue
        st, libs = group(b, p, color)
        for s in st:
            seen[s] = 1
        if not libs:
            continue
        rec = (p, st, set(libs))
        (my_groups if color == me else op_groups).append(rec)

    urgent_points = set()
    max_sev = 0.0
    critical = False

    # 强触发2(全局): 对方任一块只剩1气且我能一手提掉 —— 绝对收益, 必须提。
    # 与我方块是否活透无关, 不能因为"我块已活"就跳过。
    op_seen = bytearray(N * N)
    for op_start in range(N * N):
        if b[op_start] != opp or op_seen[op_start]:
            continue
        ost, ol = group(b, op_start, opp)
        for s in ost:
            op_seen[s] = 1
        if len(ol) == 1:
            q = next(iter(ol))
            r = play(b, q, me)
            if r is not None and r[1] > 0:      # 落此点能提子
                urgent_points.add(q)
                critical = True
                max_sev = max(max_sev, 0.95)
                # 提子点本身即最优应对

    for mp, mst, mlibs in my_groups:
        if is_dead_group(b, mp, me) or is_alive_group(b, mp, me, min_libs=4):
            continue
        mcnt = len(mlibs)
        # 强触发1: 我方块本身濒危(≤3气、未活、被对方贴身) —— 必须救/逃,
        # 无论贴身的对方块是否"活透"。这覆盖"我方被打吃却跑去占角"的场景。
        adj_op = set()
        for s in mst:
            for q in NB[s]:
                if b[q] == opp:
                    adj_op.add(q)
        if adj_op and mcnt <= 3:
            # 长气点(我方气) + 能提对方的气点
            for q in mlibs:
                if b[q] == 0 and play(b, q, me) is not None:
                    urgent_points.add(q)
            for op in adj_op:
                ost, ol = group(b, op, opp)
                for q in ol:
                    if q in mlibs:      # 公共气: 紧气兼长气, 最优
                        urgent_points.add(q)
            sev = max(0.0, 1.0 - mcnt / 5.0)
            max_sev = max(max_sev, sev)
            if mcnt <= 3:
                critical = True
        if not adj_op:
            continue
        op_handled = set()
        for op_start in adj_op:
            # 定位对方块代表
            if op_start in op_handled:
                continue
            ost, olibs = group(b, op_start, opp)
            for s in ost:
                op_handled.add(s)
            if is_alive_group(b, op_start, opp, min_libs=4):
                continue
            if is_dead_group(b, op_start, opp) and len(olibs) >= 2:
                # 对方已必死且还有气, 不必急着紧, 让它自然死
                continue
            # 双方都未活, 贴身对杀。气数越少越紧急
            mcnt, ocnt = len(mlibs), len(olibs)
            if min(mcnt, ocnt) > 5:
                continue   # 气都很多, 不算对杀
            # 公共气(双方都能下到, 决定生死的点)
            common = mlibs & olibs
            # 对杀急所 = 公共气 + 我方气 + 对方气(紧气点)
            # 优先级: 能提对方的点 > 公共气(先紧) > 我方气(长气)
            cand_pts = set()
            for q in common:
                cand_pts.add(q)
            for q in olibs:
                if b[q] == 0:
                    cand_pts.add(q)
            for q in mlibs:
                if b[q] == 0:
                    cand_pts.add(q)
            # 提子点加权确认
            for q in list(cand_pts):
                r = play(b, q, me)
                if r is None:
                    cand_pts.discard(q)
            if not cand_pts:
                continue
            sev = max(0.0, 1.0 - min(mcnt, ocnt) / 6.0)
            if sev > max_sev:
                max_sev = sev
            urgent_points |= cand_pts
            # 高危: 任一方 ≤3 气
            if min(mcnt, ocnt) <= 3:
                critical = True

    return {
        'urgent': critical and len(urgent_points) > 0,
        'points': urgent_points,
        'severity': round(max_sev, 3),
    }

def guard_move(b, me, katago_p, ko=-1):
    """若 KataGo 着法脱离高危对杀战场, 返回替补着法; 否则返回 -1(不干预)。
    替补只在 KataGo 给出的合法着法里无法命中急所时, 从急所里按确定性规则选。"""
    info = find_fight(b, me)
    if not info['urgent']:
        return -1, info
    pts = info['points']
    if katago_p in pts:
        return -1, info            # KataGo 已在战场, 不干预
    # 安全条件: KataGo 着法若离战场很近(曼哈顿距离≤2), 说明它仍在附近行棋,
    # 尊重职业判断, 不干预。只有明显脱先(跑远)才拉回。
    if katago_p >= 0:
        kx, ky = katago_p % N, katago_p // N
        min_d = min(abs(kx - q % N) + abs(ky - q // N) for q in pts)
        if min_d <= 2:
            return -1, info
    # 从急所里选: 优先提子多, 其次紧对方气(落子后对方块气最少), 再长己气
    best = -1; best_sc = -1e9
    for q in pts:
        if b[q] != 0:
            continue
        r = play(b, q, me)
        if r is None:
            continue
        b2, cap = r[0], r[1]
        sc = cap * 10.0
        # 落子后, 相邻对方块气数下降越多越好
        opp = -me
        seen = bytearray(N * N)
        for nb in NB[q]:
            if b2[nb] == opp and not seen[nb]:
                ost, ol = group(b2, nb, opp)
                for s in ost:
                    seen[s] = 1
                sc += max(0, 6 - len(ol)) * 1.5
        # 新子自身别只有1气(自杀式)
        st, ml = group(b2, q, me)
        if len(ml) <= 1:
            sc -= 12.0
        # 救援有效性: 落在己方弱块的气上属于"救棋", 仅当落子后该块
        # 气≥4 或能活(is_alive) 才算有效救援; 只是2→3气仍被围死则重罚,
        # 尊重 KataGo 的弃子判断(用户要求"已必死的子不要再走")。
        if b[q] == 0 and any(b[n] == me for n in NB[q]) and cap == 0:
            from global_sense import is_alive_group as _alive
            if len(ml) < 4 and not _alive(b2, q, me, min_libs=4):
                sc -= 8.0
        if sc > best_sc:
            best_sc = sc; best = q
    # 若所有急所都是负分(纯送死), 不干预, 让 KataGo 自己决定(通常应弃子)
    if best < 0 or best_sc < -6.0:
        return -1, info
    return best, info
