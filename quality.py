# -*- coding: utf-8 -*-
"""棋形质量过滤 / 终局停一手判定。
目标: 把"明显的废着"(填自己的眼、往己方/对方已活定的地里投子、单官、
      大块自撞气、开局第一二线无谓爬)直接从候选里剔掉, 让 AI 只下有效率的棋。
所有规则都是确定性的, 不依赖任何网络, 因此不会因为价值网络误判而送子/下废棋。
"""
from engine import N, NB, group, play
from global_sense import is_dead_group

# ---------------------------------------------------------------- 基础工具
def _region(b, p):
    """p 所在空点连通域: (点集, 相邻棋子颜色集合)。"""
    seen = bytearray(N * N)
    seen[p] = 1
    stack = [p]
    pts = []
    borders = set()
    while stack:
        q = stack.pop()
        pts.append(q)
        for r in NB[q]:
            if b[r] == 0:
                if not seen[r]:
                    seen[r] = 1
                    stack.append(r)
            else:
                borders.add(int(b[r]))
    return pts, borders


def _near_stone(b, p, color, dist=2):
    """曼哈顿距离 dist 内是否存在指定颜色的子。"""
    x, y = p % N, p // N
    for dy in range(-dist, dist + 1):
        for dx in range(-dist, dist + 1):
            if abs(dx) + abs(dy) > dist:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < N and 0 <= ny < N and b[ny * N + nx] == color:
                return True
    return False


def _min_stone_dist(b, p):
    x, y = p % N, p // N
    best = 9
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            d = abs(dx) + abs(dy)
            if d >= best or d > 4:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < N and 0 <= ny < N and b[ny * N + nx] != 0:
                best = d
    return best


# ---------------------------------------------------------------- 着法质量
def move_quality(b, me, p, cap=0, move_num=999):
    """返回该手的"质量分": 0=正常, 负值=废着/恶手, 正值=好点。
    cap 为该手提子数(提子可覆盖大部分禁入手规则)。"""
    opp = -me
    own = sum(1 for q in NB[p] if b[q] == me)
    enemy = sum(1 for q in NB[p] if b[q] == opp)
    edge = 4 - len(NB[p])          # 棋盘边缘按"己方壁垒"计(角=2, 边=1)
    score = 0.0

    # 1) 填自己的眼 —— 最典型的废着, 直接重罚(提子/做活除外)
    if cap == 0 and enemy == 0 and own + edge >= 3:
        score -= 3.0

    # 2) 空域归属: 己方地 / 对方已活定的地 —— 往里投子几乎无收益
    pts, borders = _region(b, p)
    if cap == 0 and 2 <= len(pts) <= 60:         # 大空(开片)不是任何一方的"已定地"
        if borders == {me}:                      # 己方确定的地
            if not _near_stone(b, p, opp, 3):
                score -= 2.0
        elif borders == {opp}:                   # 对方确定的地
            if len(pts) <= 10:                   # 小空=已活定; 大空允许打入
                score -= 2.2
            elif len(pts) <= 36 and not _near_stone(b, p, me, 2):
                score -= 1.8

    # 3) 单官/孤点: 周围四气皆空且离所有棋子都远 —— 中盘下这里等于送一手
    if enemy == 0 and own == 0 and len(pts) >= 4:
        d = _min_stone_dist(b, p)
        if d >= 4:
            score -= 1.6
        elif d >= 3:
            score -= 0.8

    # 4) 大块自撞气: 落子后自己成一块只有一气且块≥3 —— 立即被打吃
    r = play(b, p, me)
    if r is not None:
        b2 = r[0]
        st, libs = group(b2, p, me)
        if len(libs) <= 1 and len(st) >= 3:
            score -= 2.5
        elif len(libs) <= 1:
            score -= 0.9
        # 5) 贴着厚壁重复: 周围己子多、敌子少, 效率极低
        if enemy == 0 and own >= 3:
            score -= 1.2
        elif enemy == 0 and own == 2 and cap == 0:
            score -= 0.35

    # 6) 开局阶段(前 40 手)往一二线爬且附近没有棋子 —— 违反金角银边
    if move_num < 40 and cap == 0:
        x, y = p % N, p // N
        if (x == 0 or x == N - 1 or y == 0 or y == N - 1) and _min_stone_dist(b, p) >= 3:
            score -= 2.0

    # 7) 往已必死的块里投子: 落子后所连的己方块仍是死棋 → 纯送子
    if cap == 0 and r is not None:
        # 落子点所在的新块
        if is_dead_group(b2, p, me):
            score -= 2.2
        else:
            # 或紧邻的某个己方死块(长气也救不活)
            for q in NB[p]:
                if b[q] == me and is_dead_group(b, q, me):
                    # 若这一手不能让该块彻底活出(气≥3或有眼), 判为填死子
                    st_d, libs_d = group(b2, q, me)
                    if len(libs_d) < 3:
                        score -= 1.6
                    break

    # ---- 正向: 只有真正有收益的着法才加分 ----
    if cap > 0:
        score += 0.5 * min(cap, 3)
    # 紧气/打吃对方弱块
    for q in NB[p]:
        if b[q] == opp:
            st2, l2 = group(b, q, opp)
            if len(l2) <= 2:
                score += 0.6
                break
    return score


def quality_filter(b, me, cands, cap_map, move_num=999, threshold=-1.5):
    """过滤明显废着。返回 (保留候选, 被剔除的候选)。
    threshold=-1.5 只剔最明显的; 极端情况(候选全被剔)自动放宽到 -99。"""
    good, bad = [], []
    for p in cands:
        cap = cap_map.get(p, 0)
        if cap > 0:                       # 提子是真收益, 不受眼/地过滤误杀
            good.append((p, move_quality(b, me, p, cap, move_num)))
            continue
        q = move_quality(b, me, p, cap, move_num)
        if q >= threshold:
            good.append((p, q))
        else:
            bad.append((p, q))
    if not good:
        return [(p, move_quality(b, me, p, cap_map.get(p, 0), move_num)) for p in cands], []
    return good, bad


# ---------------------------------------------------------------- 停一手
def _has_fight(b):
    """是否还有需要处理的战斗: 任一棋块 ≤2 气(可被吃/可反吃)。
    双方交界的大空不算战斗 —— 中腹单官双方轮流填即可, 不是"必须处理的急所"。"""
    seen = bytearray(N * N)
    for p in range(N * N):
        if b[p] == 0 or seen[p]:
            continue
        st, libs = group(b, p, int(b[p]))
        for s in st:
            seen[s] = 1
        if len(libs) <= 2:
            return True
    return False


def should_pass(b, me, est, move_num, passes=0):
    """服务器判定 AI 是否该停一手。
    est: 我方视角预估领先目数。领先才主动停; 落后必须继续找机会。"""
    if move_num < 100:                 # 前 100 手绝不主动停
        return False
    if passes >= 1 and est > 1.0 and not _has_fight(b):
        return True
    if est > 6.0 and move_num >= 160 and not _has_fight(b):
        return True
    return False
