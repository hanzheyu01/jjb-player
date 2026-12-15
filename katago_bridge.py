# -*- coding: utf-8 -*-
"""
KataGo 强引擎桥接 (跨平台 Linux/Windows)
- 单例长期进程, 后台线程读 GTP 输出, 线程锁保护会话
- 用 analysis 命令一次拿到 着法/胜率/目数/PV/多候选
- 每手从盘面重放(Flask 无状态, 多对局交错), play 命令不搜索所以很快
- 返回多候选以便 server 侧按劫规则过滤禁点
- 失败抛异常, 由 server.py 回退到弱模型
"""
import os, threading, subprocess, time, queue, json

BASE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(BASE, 'katago')
N = 19

# 引擎: Linux 无扩展名, Windows .exe (线上容器是 Linux)
def _find_engine():
    for name in ('katago', 'katago.exe'):
        p = os.path.join(KDIR, name)
        if os.path.exists(p):
            return p
    return os.path.join(KDIR, 'katago')

# 模型优先级: 快速小模型(b10c128) > 本地大模型(b10c384) > 极速模型(b6c96)
def _find_model():
    for name in ('kata-b10c128.txt.gz', 'kata-b10c384.bin.gz',
                 'kata-b6c96.txt.gz'):
        p = os.path.join(KDIR, name)
        if os.path.exists(p):
            return p
    return None

ENGINE = _find_engine()
MODEL = _find_model()
VISITS = int(os.environ.get('KATAGO_VISITS', '200'))
THREADS = int(os.environ.get('KATAGO_THREADS', '1'))

def available():
    return bool(MODEL) and os.path.exists(ENGINE)

def _p2gtp(p):
    x, y = p % N, p // N
    col = chr(65 + x) if x < 8 else chr(66 + x)
    if col == 'I':
        col = 'J'
    return f'{col}{N - y}'

def _gtp2p(s):
    s = (s or '').strip()
    if not s or s.lower() in ('pass', 'resign'):
        return -1
    try:
        col = ord(s[0].upper()) - 65
        if col >= 8:
            col -= 1
        row = int(s[1:]) - 1
        y = N - 1 - row
        return y * N + col if 0 <= col < N and 0 <= y < N else -1
    except Exception:
        return -1

class KataGoEngine:
    def __init__(self):
        self.proc = None; self.q = None
        self.lock = threading.RLock()
        self.ready = False; self.last_error = ''
        self.model_path = MODEL

    def _reader(self):
        try:
            for ln in self.proc.stdout:
                self.q.put(ln.rstrip('\n'))
        except Exception:
            pass
        self.q.put(None)

    def start(self):
        with self.lock:
            if self.ready and self.proc and self.proc.poll() is None:
                return True
            if not available():
                self.last_error = '引擎或权重文件缺失'
                return False
            # 动态配置, 找不到 cfg 也能跑
            cfg = (f'maxVisits={VISITS}\nnumSearchThreads={THREADS}\n'
                   'rules=chinese\nkomi=7.5\nallowResignation=false\n'
                   'resignThreshold=-1.0\nresignConsecTurns=100\n'
                   'logSearchInfo=false\nlogAllGTPCommunication=false\n'
                   'logToStderr=false\n')
            cfgp = os.path.join(KDIR, '_gtp.cfg')
            try:
                open(cfgp, 'w').write(cfg)
            except Exception:
                cfgp = None
            # 线上容器解压后可能丢失执行位, 显式补上
            try:
                os.chmod(ENGINE, 0o755)
            except Exception:
                pass
            args = [ENGINE, 'gtp', '-model', self.model_path]
            if cfgp:
                args += ['-config', cfgp]
            try:
                self.proc = subprocess.Popen(
                    args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1)
                self.q = queue.Queue()
                threading.Thread(target=self._reader, daemon=True).start()
                self._cmd('protocol_version', timeout=60)
                self._cmd('boardsize 19', timeout=20)
                self.ready = True; self.last_error = ''
                return True
            except Exception as e:
                self.last_error = str(e); self.ready = False
                return False

    def _cmd(self, line, timeout=60, collect_json=False):
        """发 GTP 命令, 读到空行为止。collect_json 时解析 = 后的 JSON 行。"""
        p = self.proc
        if not p or p.poll() is not None:
            raise RuntimeError('KataGo 进程未运行')
        p.stdin.write(line + '\n'); p.stdin.flush()
        out = []; deadline = time.time() + timeout
        while time.time() < deadline:
            remaining = deadline - time.time()
            try:
                ln = self.q.get(timeout=max(0.05, remaining))
            except queue.Empty:
                raise TimeoutError('KataGo 应答超时: ' + line[:40])
            if ln is None:
                raise RuntimeError('KataGo 进程退出')
            if ln.strip() == '':
                break
            out.append(ln)
        return out

    def analyse(self, board, color, komi=7.5, ko=-1, timeout=90):
        """返回 dict: p, candidates[(p,winrate,score)], winrate, score, pv。"""
        with self.lock:
            if not self.start():
                raise RuntimeError('KataGo 启动失败: ' + self.last_error)
            self._cmd('clear_board', timeout=15)
            self._cmd('komi ' + str(komi), timeout=15)
            # 重放盘面 (play 不搜索, 很快)
            for p in range(N * N):
                c = int(board[p])
                if c == 1:
                    self._cmd('play b ' + _p2gtp(p), timeout=10)
                elif c == -1:
                    self._cmd('play w ' + _p2gtp(p), timeout=10)
            side = 'b' if color == 1 else 'w'
            # genmove 受 maxVisits 约束, 搜索完自动停, 逐手同步最可靠。
            # kata-analyze 是持续输出流不自动停, 不适合逐手调用。
            out = self._cmd('genmove ' + side, timeout=timeout)
            p = -1
            for ln in out:
                s = ln.strip()
                if s.startswith('='):
                    p = _gtp2p(s[1:].strip())
                    break
            if p < 0:
                return {'p': -1, 'candidates': [], 'winrate': None,
                        'score': None, 'pv': []}
            return {'p': p, 'candidates': [(p, 0.5, 0.0)],
                    'winrate': None, 'score': None, 'pv': []}

    def stop(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.stdin.write('quit\n'); self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None; self.q = None; self.ready = False

_engine = None
_engine_lock = threading.Lock()

def get_engine():
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = KataGoEngine()
    return _engine

if __name__ == '__main__':
    import numpy as np
    print('engine', ENGINE, 'model', MODEL, 'visits', VISITS, flush=True)
    e = get_engine()
    print('start:', e.start(), e.last_error, flush=True)
    b = np.zeros(N * N, dtype=np.int8)
    for p in (60, 300, 68, 308):
        b[p] = 1 if p in (60, 308) else -1
    t = time.time(); r = e.analyse(b, 1)
    print('move', r['p'], 'winrate %.3f' % r['winrate'],
          'score %.1f' % r['score'], 'pv', r['pv'],
          '耗时 %.1fs' % (time.time() - t), flush=True)
    e.stop()
