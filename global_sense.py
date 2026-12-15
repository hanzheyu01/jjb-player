# -*- coding: utf-8 -*-
"""大局观 / 急所判断。
解决的问题: AI 总跟着对方最后一手走、看不到全盘最大的地方。
核心概念:
  - 急所(urgent): 弱块生死、攻防要点 —— 价值最高, 必须优先
  - 大场(big point): 空角、拆边、模样消长点 —— 价值次高
  - 跟随(follow): 对方在自己地盘/无关处落子后, 跑去旁边应 —— 典型废着, 要罚
所有计算都是确定性的, 一次扫描得到全盘价值表, 供 predict_value 查表。
"""
import numpy as np
from engine import N, NB, group, play

CORNERS = [(3, 3), (15, 3), (3, 15), (15, 15)]          # 四个星位
SIDE_STARS = [(3, 9), (15, 9), (9, 3), (9, 15)]         # 四条边的星位


def _empty_around(b, cx, cy, r):
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            x, y = cx + dx, cy + dy
            if 0 <= x < N and 0 <= y < N and b[y * N + x] != 0:
                return False
    return True


def _alive(st, libs, b, color):
    """两眼判断(简化): 气点里至少两个是对方无法落子的真眼。"""
    eyes = []
    for lib in libs:
        enemy = sum(1 for r in NB[lib] if b[r] == -color)
        own = sum(1 for r in NB[lib] if b[r] == color)
        if enemy == 0 and own >= 3:
            eyes.append(lib)
    if len(eyes) < 2:
        return False
    for i in range(len(eyes)):
        for j in range(i + 1, len(eyes)):
            if eyes[j] not in NB[eyes[i]]:
                return True
    return False


def weak_groups(b, color, max_libs=3):
    """返回 [(stones, libs, nlibs)] 未活且气少的块。"""
    out = []
    seen = bytearray(N * N)
    for p in range(N * N):
        if b[p] != color or seen[p]:
            continue
        st, libs = group(b, p, color)
        for s in st:
            seen[s] = 1
        nl = len(libs)
        if nl <= max_libs and not _alive(st, libs, b, color):
            out.append((st, libs, nl))
    return out


def _eye_shape(lib, b, color):
    """气点 lib 是不是真眼: 正交邻居全是己方子或边界, 且对角被占不超过1。"""
    x, y = lib % N, lib // N
    opp = -color
    orth = [(x-1,y),(x+1,y),(x,y-1),(x,y+1)]
    # 正交必须全被己方占据(边界视为己方屏障)
    for nx, ny in orth:
        if 0 <= nx < N and 0 <= ny < N and b[ny*N+nx] != color:
            return False
    # 对角处对方子 ≥2 → 假眼
    diag = [(x-1,y-1),(x+1,y-1),(x-1,y+1),(x+1,y+1)]
    enemy_diag = sum(1 for nx,ny in diag if 0<=nx<N and 0<=ny<N and b[ny*N+nx]==opp)
    return enemy_diag <= 1


def can_make_two_eyes(b, st, libs, color):
    """判断这块棋所在的空域能否做出两个真眼。
    方法: 看这块棋相邻的空域(连通空点)里, 是否存在≥2个互不相邻的真眼形状点。"""
    # 收集与棋块相邻的所有空点, 再做连通扩展(内部空域)
    region = set()
    frontier = list(libs)
    while frontier:
        p = frontier.pop()
        if p in region or b[p] != 0:
            continue
        region.add(p)
        x, y = p % N, p // N
        for nx, ny in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            if 0 <= nx < N and 0 <= ny < N and (ny*N+nx) not in region:
                frontier.append(ny*N+nx)
    # 空域不能太大, 太大说明是开放逃路而非被围死
    if len(region) > 10:
        return True                      # 空间大, 视为可做活/可逃
    eyes = [p for p in region if _eye_shape(p, b, color)]
    # 找两个互不相邻的真眼
    for i in range(len(eyes)):
        for j in range(i+1, len(eyes)):
            if eyes[j] not in NB[eyes[i]]:
                return True
    return False


def is_dead_group(b, p, color, max_libs=2):
    """判断 p 所在的棋块是否已经必死(确定性启发式, 偏保守)。
    判据: 气≤max_libs、做不出两眼、且被对方围住无法逃出(长气后仍无两眼且气不增)。
    满足则认为是死棋 —— 不应再往里投子救它。"""
    if b[p] != color:
        return False
    st, libs = group(b, p, color)
    nl = len(libs)
    if nl == 0:
        return True
    if nl > max_libs:
        return False
    if _alive(st, libs, b, color):
        return False                      # 已有两眼, 活
    if can_make_two_eyes(b, st, libs, color):
        return False                      # 还能做出两眼
    # 试长气: 若在任一气点落子后能做出两眼或气显著增加(≥3), 认为还有救
    for lib in libs:
        r = play(b, lib, color)
        if r is None:
            continue
        b2 = r[0]
        st2, libs2 = group(b2, lib, color)
        if _alive(st2, libs2, b2, color):
            return False
        if len(libs2) >= 3:
            return False
    return True


def is_alive_group(b, p, color, min_libs=4):
    """判断棋块是否已经“活透/足够安全”——不需要再补, 应该脱先抢大场。
    确定性启发式(偏保守, 宁可漏判成弱块也不误判成活棋):
      - 两个真眼 → 活透(哪怕气少)
      - 气 >= min_libs 且对方无法一手紧成1气(打不死) → 有足够呼吸空间
      - 或内部空域能做出两眼 → 可自活
    返回 True 表示“这块棋不用管了”。"""
    if b[p] != color:
        return False
    st, libs = group(b, p, color)
    nl = len(libs)
    if _alive(st, libs, b, color):
        return True                        # 两个真眼, 活透(优先判断)
    if nl < min_libs:
        return False                       # 气少, 仍是弱块
    # 气够多时, 检查对方能否一手打吃(把气紧到1)
    for lib in libs:
        r = play(b, lib, -color)
        if r is None:
            continue
        b2 = r[0]
        if b2[p] != color:                 # 一手就被提 (气=1 的情形)
            return False
        st2, libs2 = group(b2, p, color)
        if len(libs2) <= 1:
            return False                   # 一手能打吃, 还没活透
    if can_make_two_eyes(b, st, libs, color):
        return True
    # 注意: 不能仅凭“气多无眼”判活 —— 中腹5气孤棋被围攻仍会死,
    # 那样会导致 AI 放弃救援真弱块而送子。保守起见只认“能做两眼”。
    return False


def _near_color(b, p, color, dist=2):
    x, y = p % N, p // N
    for dy in range(-dist, dist + 1):
        for dx in range(-dist, dist + 1):
            if abs(dx) + abs(dy) > dist:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < N and 0 <= ny < N and b[ny * N + nx] == color:
                return True
    return False


def global_map(b, me, last=-1, move_num=999):
    """一次扫描得到全盘价值表 {point: bonus}。正=好点, 负=废着。
    组成: 急所(权重最大) + 大场 + 模样要点 - 盲目跟随惩罚。"""
    opp = -me
    vals = {}

    def add(p, v):
        vals[p] = vals.get(p, 0.0) + v

    # ---------- 1) 急所: 弱块攻防 (跳过已必死/已活透的块) ----------
    live_points = set()                     # 已活透棋块的气点: 补在这里=浪费手数
    for color, own in ((me, True), (opp, False)):
        for st, libs, nl in weak_groups(b, color):
            # 关键: 已必死的块不再当急所。己方死子不救, 对方死子不必急着吃
            if is_dead_group(b, st[0], color):
                # 己方死块的气点给负分, 主动阻止 AI 往里填子
                if own:
                    for lib in libs:
                        add(lib, -0.9)
                continue
            size_w = 0.8 + min(len(st), 12) * 0.12
            # 气越少越急: 1气=必救/必提, 2气=紧要, 3气=需要注意
            base = {1: 1.0, 2: 0.55, 3: 0.22}.get(nl, 0.0)
            v = base * size_w * (1.0 if own else 0.85)
            for lib in libs:
                add(lib, v)                      # 气点: 逃出/紧气/提子
                # 连接己方/切断对方的肩冲点(与气点相邻的空点)
                for r in NB[lib]:
                    if b[r] == 0:
                        add(r, v * 0.35)

    # ---------- 1b) 活棋免补: 扫描所有己方棋块, 已活透的绝不补 ----------
    # 用户痛点: AI 总“顾及自己死活/送子”——反复给已经活透的棋补棋、长气,
    # 浪费手数。这里显式算出每块棋能否活: 活的块其气点/眼位给强负分,
    # 让 AI 把目光转向真正的大场和急所。
    seen_live = bytearray(N * N)
    for p in range(N * N):
        if b[p] != me or seen_live[p]:
            continue
        st, libs = group(b, p, me)
        for s in st:
            seen_live[s] = 1
        if is_alive_group(b, p, me):
            for lib in libs:
                live_points.add(lib)
                add(lib, -0.8)             # 补活棋=缓手, 强负分
                # 该气点的相邻空点(贴着活棋爬)同样低效
                for r in NB[lib]:
                    if b[r] == 0 and r not in live_points:
                        add(r, -0.25)

    # ---------- 2) 大场: 空角 / 拆边 ----------
    for cx, cy in CORNERS:
        if _empty_around(b, cx, cy, 4):
            v = 0.78 if move_num < 60 else 0.40
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                x, y = cx + dx, cy + dy
                if 0 <= x < N and 0 <= y < N and b[y * N + x] == 0:
                    add(y * N + x, v)
    for sx, sy in SIDE_STARS:
        if _empty_around(b, sx, sy, 3):
            v = 0.40 if move_num < 60 else 0.24
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                x, y = sx + dx, sy + dy
                if 0 <= x < N and 0 <= y < N and b[y * N + x] == 0:
                    add(y * N + x, v)

    # ---------- 3) 模样要点: 势力边界上扩张/消长的点 ----------
    inf = np.zeros(N * N, dtype=np.float32)
    for i in range(N * N):
        s = b[i]
        if not s:
            continue
        x, y = i % N, i // N
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                nx, ny = x + dx, y + dy
                if 0 <= nx < N and 0 <= ny < N and abs(dx) + abs(dy) <= 4:
                    inf[ny * N + nx] += s * (4.5 - abs(dx) - abs(dy)) / 4.5
    for p in range(N * N):
        if b[p] != 0:
            continue
        v = inf[p] * me
        if v > 1.2:                              # 我方势力范围内: 扩张/围空
            add(p, min(0.28, v * 0.06))
        elif v < -1.2:                           # 对方势力: 打入/消长
            add(p, min(0.24, -v * 0.05))

    # ---------- 4) 跟随惩罚: 对方落子远离我子时, 不该跑去旁边应 ----------
    if last >= 0 and b[last] == opp:
        contact = _near_color(b, last, me, 2)    # 贴身战: 应一手是对的
        if not contact and inf[last] * me > 1.0:
            contact = True                       # 打入我方模样: 必须围, 不是盲从
        if not contact:
            lx, ly = last % N, last // N
            for p in range(N * N):
                if b[p] != 0:
                    continue
                d = abs(p % N - lx) + abs(p // N - ly)
                if d <= 1:
                    add(p, -0.85)
                elif d == 2:
                    add(p, -0.55)
                elif d == 3:
                    add(p, -0.25)
    return vals


def urgent_candidates(b, me, last=-1, move_num=999, top=10):
    """急所候选点: 按价值取前 top 个, 供 predict_value 强制纳入候选。"""
    gm = global_map(b, me, last, move_num)
    pts = [(p, v) for p, v in gm.items() if v >= 0.30 and b[p] == 0]
    pts.sort(key=lambda x: -x[1])
    return [p for p, _ in pts[:top]]


def should_tenuki(b, me, last, move_num, est=0.0):
    """是否应脱先: 对方最后一手远离我子、不是急所, 且我方无弱块时成立。
    返回 True 表示"可以不理这手, 去占大场"."""
    if last < 0 or b[last] != -me:
        return False
    if move_num < 12:
        return False
    if _near_color(b, last, me, 2):
        return False                              # 贴身战必须应
    if weak_groups(b, me, 2):                     # 自己还有危险块 → 先处理自己
        return False
    return True
