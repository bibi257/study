"""スロースタート AI: 最初の方は詰めが甘いが、途中から本気を出す AI。

    python play.py

仕様書 (A-7_33%メガネ) に基づく。探索エンジンはこのファイルに入っている。
学習した点数表 strong_ai_weights.bin をこのファイルと同じフォルダ (無ければ今のフォルダ) に置くと使い、
無ければ手作りの評価だけで打つ (このファイル 1 つでも動く。点数表があると強い)。
このファイルは train/build_my_ai.py で strong_ai.py と strong_ai_weights.bin から作っている。
- 普通の手 (normal) から強い手 (strong) に移行する。
  切り替えるのは、自分の手番が random[1-5] + 3 回目 (4〜8 手目のどこか) になったとき。
- normal のとき:
    * 角の周り (X 打ち・C 打ち) には打たない (それしか無いときは除く)。
    * 打てる手を全部読んで評価し、最悪の手を除外してから、評価値が 0 に近い手を選ぶ
      (序盤で勝負が決まらないよう、互角を保つ)。NORMAL_POLICY = "plus" で 0 以上で一番小さい手
      (200 局の比較で勝率 46.5%、強くならなかった)、"median" で中央値の手を選ぶ。
    * 最善手以外も正確に評価する (NORMAL_TIME_LIMIT 秒)。
- strong のとき: strong_ai.py と同じ選び方 (反復深化 αβ + Multi-ProbCut + 学習した評価、
  残り ENDGAME_EMPTIES マス以下は勝ち負けの読み切り)。
- 角 [0,0] [0,7] [7,0] [7,7] に打てるなら、どちらのモードでも優先して取る。
- 毎手、コマンドプロンプトに次の内容を出力する (VERBOSE):
    相手が打った手と返したコマの数 (パスも)、自分の手番とモード、
    置ける場所ごとの「返すコマの数・評価値・種類・判定」の一覧、選んだ手と理由。
"""

import random
import sys

# --- スロースタート AI の設定 ---
NORMAL_POLICY = "zero"      # "zero": 評価値が 0 に近い手 / "plus": 0 以上で一番小さい手 / "median": 中央値の手
NORMAL_TIME_LIMIT = 1.0     # normal のときに全部の手を評価する時間 (秒)
STRONG_TIME_LIMIT = 2.0     # strong のとき、中盤に読む時間 (秒)
STRONG_ENDGAME_TIME_LIMIT = 5.0  # strong のとき、残り 20 マス以下で読み切る時間の上限 (秒)
SWITCH_RANDOM = (1, 5)      # 切り替える手番 = random[1-5] + SWITCH_OFFSET
SWITCH_OFFSET = 3
VERBOSE = True              # 状況を詳しく出力する
REFERENCE_TIME_LIMIT = 0.2  # strong のとき、表示用の参考値を読む時間 (秒)。手の選び方には使わない

# ======================================================================
# 探索エンジン (strong_ai.py と同じ)
# ======================================================================
import math
import time

# 1 手あたりの考える時間 (秒)。サーバー側に制限は無いので好みで調整してください。
TIME_LIMIT = 3.0
# 残りの空きマスがこれ以下なら、勝ち負けを最後まで読み切る (間に合わなければ普通に読んだ手)
ENDGAME_EMPTIES = 20
ENDGAME_TIME_LIMIT = 10.0
# 学習した評価 (my_ai_weights.bin) を使うか。False なら手作りの評価
# (2 万局で学習した版は、手作りの評価の版に 200 局で 43% と負け越したので、今は使わない)
USE_LEARNED = True  # GPU で学習した点数表 (strong_ai_weights.bin) を使う。手作り版に 0.3 秒 61.5%・1 秒 55%

# --- Multi-ProbCut ---
USE_MPC = True
MPC_T = 1.5          # 何σ外れたら切るか (大きいほど安全で、切れる枝が減る)
MPC_MIN_DEPTH = 3    # この深さ以上の節点で使う
# MPC_PARAMS[(深さ, 段階)] = (a, b, σ): 深い読みの値 ≈ a × 浅い読みの値 + b (誤差の標準偏差 σ)。
# 段階は空きマス 45 以上 / 33〜44 / 32 以下。train/mpc_calibrate.py で測った値。
MPC_PARAMS = {
    (3, 0): (0.977, -49.2, 205.2), (3, 1): (1.092, -83.8, 211.5), (3, 2): (1.124, -81.1, 430.6),
    (4, 0): (0.987, 23.6, 162.7), (4, 1): (1.082, 61.3, 183.7), (4, 2): (1.095, 62.3, 366.0),
    (5, 0): (0.988, -56.3, 238.4), (5, 1): (1.146, -98.0, 284.2), (5, 2): (1.22, -47.7, 621.0),
    (6, 0): (1.004, 47.2, 204.2), (6, 1): (1.131, 88.9, 250.0), (6, 2): (1.203, 121.3, 560.4),
    (7, 0): (1.039, -16.7, 160.5), (7, 1): (1.129, -0.3, 235.7), (7, 2): (1.182, 70.7, 519.7),
    (8, 0): (1.05, 25.0, 159.2), (8, 1): (1.138, 34.6, 242.0), (8, 2): (1.202, 75.4, 563.4),
}
# 深さ 9 以上は深さ 8 の係数を使う (同じ偶奇の浅い深さで読む)
for _d in range(9, 31):
    for _st in range(3):
        MPC_PARAMS[(_d, _st)] = MPC_PARAMS[(8 if _d % 2 == 0 else 7, _st)]


def mpc_shallow_depth(depth):
    """深さ depth の代わりに読む浅い深さ (偶奇をそろえる)。"""
    return max(1, depth - 2 * ((depth + 3) // 4))


def mpc_stage(empties):
    return 0 if empties >= 45 else (1 if empties >= 33 else 2)

INF = 10 ** 9

# 評価関数の重み (石 1 個 ≒ 100)
WEIGHTS = {
    "mob": 1500,        # 着手可能数の比
    "mob_lin": 30,      # 着手可能数の差
    "corner_move": 250, # 隅に打てる
    "pmob": 500,        # 潜在的な着手可能数
    "front": 600,       # 開放度
    "corner": 1000,     # 隅を取っている
    "x": 450,           # 隅が空いたままの X 打ち
    "c": 120,           # 隅が空いたままの C 打ち
    "stable": 180,      # 隅からつながる辺の確定石
    "edge": 0,          # 辺の石 (取りに行くと弱い形になりやすいので 0)
    "disc": -5,         # 石数 (中盤は少ないくらいが良い)
}
EXACT_SCALE = 100000  # 読み切った結果 (石差) は評価値よりも必ず大きくなるようにする
MPC_GUARD = EXACT_SCALE // 2  # 窓がこれを超える (読み切りの値が絡む) ときは MPC を使わない

_EXACT, _LOWER, _UPPER = 0, 1, 2


class _Timeout(Exception):
    pass


def _popcount(x):
    return bin(x).count("1")


try:
    (0).bit_count()
    _popcount = int.bit_count  # noqa: F811  (Python 3.10 以上なら速い方を使う)
except AttributeError:
    pass


# --- 学習した評価 (8x8 のみ) ---------------------------------------------
# 盤面を 8 通りに回転・反転して、それぞれから「形 (パターン)」を取り出す。
# 形ごとに、3 進数 (空き 0 / 自分 1 / 相手 2) で番号を付け、学習した点数表を引いて合計する。
# 点数表は train/fit.py で作り、my_ai_weights.bin に保存してある。無ければ手作りの評価を使う。

WEIGHTS_FILE = "strong_ai_weights.bin"  # train/fit_gpu.py で作る
N_PHASES = 6  # 空きマス 1-10, 11-20, ..., 51-60 で別々の点数表を使う

_TER = [0] * 1024  # 2 進数のビット列 → 同じ位置に 1 が立った 3 進数
for _i in range(1024):
    _TER[_i] = sum(3 ** _k for _k in range(10) if _i >> _k & 1)
_REV = bytes(int(format(_i, "08b")[::-1], 2) for _i in range(256))  # 1 行の左右反転

P_EDGE = 0                  # 辺 + X 2 個 (10 マス)
P_C25 = P_EDGE + 3 ** 10    # 隅の 2x5 (10 マス)
P_C33 = P_C25 + 3 ** 10     # 隅の 3x3 (9 マス)
P_R1 = P_C33 + 3 ** 9       # 2 行目
P_R2 = P_R1 + 3 ** 8        # 3 行目
P_R3 = P_R2 + 3 ** 8        # 4 行目
P_DIAG = P_R3 + 3 ** 8      # 対角線
N_PATTERN = P_DIAG + 3 ** 8
I_MOB = N_PATTERN           # 着手可能数の差の係数
I_BIAS = N_PATTERN + 1      # 定数項
I_BASE = N_PATTERN + 2      # 手作りの評価 (石単位) の係数
N_WEIGHTS = N_PATTERN + 3   # 1 段階あたりの重みの数

_DIAG_MASK = 0x8040201008040201
_DIAG_MUL = 0x0101010101010101


def _transpose(x):
    """8x8 ビットボードを対角線で折り返す (x, y) → (y, x)。"""
    t = 0x0F0F0F0F00000000 & (x ^ (x << 28))
    x ^= t ^ (t >> 28)
    t = 0x3333000033330000 & (x ^ (x << 14))
    x ^= t ^ (t >> 14)
    t = 0x5500550055005500 & (x ^ (x << 7))
    x ^= t ^ (t >> 7)
    return x


def pattern_features(p, o):
    """局面 (手番側 p, 相手 o) に含まれる形の番号の一覧 (点数表の添字)。"""
    T = _TER
    R = _REV
    out = []
    ap = out.append
    for P, O in ((p, o), (_transpose(p), _transpose(o))):
        pb = P.to_bytes(8, "little")
        ob = O.to_bytes(8, "little")
        pv = pb[::-1]
        ov = ob[::-1]
        for a, b in ((pb, ob), (pv, ov), (pb.translate(R), ob.translate(R)), (pv.translate(R), ov.translate(R))):
            a0, a1, a2, a3 = a[0], a[1], a[2], a[3]
            b0, b1, b2, b3 = b[0], b[1], b[2], b[3]
            ap(T[a0 | (a1 & 2) << 7 | (a1 & 64) << 3] + 2 * T[b0 | (b1 & 2) << 7 | (b1 & 64) << 3])
            ap(P_C25 + T[(a0 & 31) | (a1 & 31) << 5] + 2 * T[(b0 & 31) | (b1 & 31) << 5])
            ap(P_C33 + T[(a0 & 7) | (a1 & 7) << 3 | (a2 & 7) << 6] + 2 * T[(b0 & 7) | (b1 & 7) << 3 | (b2 & 7) << 6])
            ap(P_R1 + T[a1] + 2 * T[b1])
            ap(P_R2 + T[a2] + 2 * T[b2])
            ap(P_R3 + T[a3] + 2 * T[b3])
            A = int.from_bytes(a, "little")
            B = int.from_bytes(b, "little")
            ap(P_DIAG + T[(A & _DIAG_MASK) * _DIAG_MUL >> 56 & 255] + 2 * T[(B & _DIAG_MASK) * _DIAG_MUL >> 56 & 255])
    return out


def phase_of(empties):
    return min(N_PHASES - 1, max(0, (empties - 1) // 10))


def load_learned_weights(path=None):
    """学習した点数表を読む。無ければ None。"""
    import array
    import os
    import zlib

    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), WEIGHTS_FILE)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        raw = zlib.decompress(fh.read())
    arr = array.array("f")
    arr.frombytes(raw)
    if len(arr) != N_PHASES * N_WEIGHTS:
        return None
    return [arr[i * N_WEIGHTS:(i + 1) * N_WEIGHTS].tolist() for i in range(N_PHASES)]


_learned_cache = []


class Engine:
    """盤の大きさ (H 行 x W 列) ごとに作る探索エンジン。"""

    def __init__(self, h, w):
        self.h, self.w = h, w
        n = h * w
        self.n = n
        full = (1 << n) - 1
        self.full = full

        def bit(x, y):
            return 1 << (y * w + x)

        col0 = 0
        col_last = 0
        for y in range(h):
            col0 |= bit(0, y)
            col_last |= bit(w - 1, y)

        # 8 方向のシフト量と、盤の端で折り返さないためのマスク
        ldirs, rdirs = [], []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                s = dy * w + dx
                m = full
                if dx == 1:
                    m &= ~col0
                elif dx == -1:
                    m &= ~col_last
                if s > 0:
                    ldirs.append((s, m))
                else:
                    rdirs.append((-s, m))
        self.ldirs = ldirs
        self.rdirs = rdirs

        # --- 評価用のマスク ---
        corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
        self.corner_mask = 0
        self.corner_info = []  # (隅のビット, X のビット, C のビット集合, 辺をたどる経路 2 本)
        for cx, cy in corners:
            sx = 1 if cx == 0 else -1
            sy = 1 if cy == 0 else -1
            cb = bit(cx, cy)
            self.corner_mask |= cb
            xb = bit(cx + sx, cy + sy)
            cmask = bit(cx + sx, cy) | bit(cx, cy + sy)
            path_h = [bit(cx + sx * i, cy) for i in range(w)]
            path_v = [bit(cx, cy + sy * i) for i in range(h)]
            self.corner_info.append((cb, xb, cmask, path_h, path_v))

        edge = 0
        for x in range(w):
            edge |= bit(x, 0) | bit(x, h - 1)
        for y in range(h):
            edge |= bit(0, y) | bit(w - 1, y)
        c_all = 0
        x_all = 0
        for _, xb, cmask, _, _ in self.corner_info:
            c_all |= cmask
            x_all |= xb
        self.edge_mask = edge & ~self.corner_mask & ~c_all
        self.x_mask = x_all
        self.c_mask = c_all

        # 手の並べ替え用の優先度 (大きいほど先に読む)
        prio = {}
        for y in range(h):
            for x in range(w):
                b = bit(x, y)
                if b & self.corner_mask:
                    p = 5
                elif b & self.x_mask:
                    p = 0
                elif b & self.c_mask:
                    p = 1
                elif b & self.edge_mask:
                    p = 3
                elif x in (1, w - 2) or y in (1, h - 2):
                    p = 1
                else:
                    p = 2
                prio[b] = p
        self.prio = prio

        self.tt = {}
        self.nodes = 0
        self.deadline = 0.0

        # 準偶数理論用: 盤を 4 区画に分け、各マスがどの区画かを覚える
        self.quad_of = {}
        quads = []
        for qy in (range(0, h // 2), range(h // 2, h)):
            for qx in (range(0, w // 2), range(w // 2, w)):
                q = 0
                for y in qy:
                    for x in qx:
                        q |= bit(x, y)
                quads.append(q)
        for q in quads:
            x = q
            while x:
                b = x & -x
                x ^= b
                self.quad_of[b] = q
        # 確定石の判定用: 4 本の辺
        self.edge_lines = [sum(bit(x, 0) for x in range(w)), sum(bit(x, h - 1) for x in range(w)),
                           sum(bit(0, y) for y in range(h)), sum(bit(w - 1, y) for y in range(h))]
        self.use_mpc = USE_MPC

        # 8x8 なら学習した点数表を使う (ファイルが無ければ手作りの評価)
        self.learned = None
        if h == 8 and w == 8 and USE_LEARNED:
            if not _learned_cache:
                _learned_cache.append(_load_weights_near())  # 同じフォルダの点数表を使う (無ければ手作りの評価)
            self.learned = _learned_cache[0]

    # --- 盤の操作 ---

    def moves(self, p, o):
        """手番側 p の合法手 (ビット集合)。"""
        empty = ~(p | o) & self.full
        mv = 0
        for s, m in self.ldirs:
            mo = m & o
            me = m & empty
            t = (p << s) & mo
            while t:
                t <<= s
                mv |= t & me
                t &= mo
        for s, m in self.rdirs:
            mo = m & o
            me = m & empty
            t = (p >> s) & mo
            while t:
                t >>= s
                mv |= t & me
                t &= mo
        return mv

    def flips(self, p, o, b):
        """p が b に打ったときに裏返る石。"""
        f = 0
        for s, m in self.ldirs:
            t = (b << s) & m & o
            acc = 0
            while t:
                acc |= t
                t = (t << s) & m
                if t & p:
                    f |= acc
                    break
                t &= o
        for s, m in self.rdirs:
            t = (b >> s) & m & o
            acc = 0
            while t:
                acc |= t
                t = (t >> s) & m
                if t & p:
                    f |= acc
                    break
                t &= o
        return f

    def neighbors(self, x):
        r = 0
        for s, m in self.ldirs:
            r |= (x << s) & m
        for s, m in self.rdirs:
            r |= (x >> s) & m
        return r

    # --- 評価 ---

    def final_score(self, p, o):
        pc = _popcount(p)
        oc = _popcount(o)
        empties = self.n - pc - oc
        if pc > oc:
            pc += empties
        elif oc > pc:
            oc += empties
        return (pc - oc) * EXACT_SCALE

    def evaluate(self, p, o, mp=None):
        """手番側 p から見た評価値 (石 1 個 ≒ 100)。

        石数そのものは数えない (中盤に石を取りすぎると、打てる場所がなくなって負けるため)。
        石数は終盤の読み切りで初めて考える。
        """
        pc_ = _popcount
        w = WEIGHTS
        occupied = p | o
        empty = ~occupied & self.full

        if mp is None:
            mp = self.moves(p, o)
        mo = self.moves(o, p)
        cp = pc_(mp)
        co = pc_(mo)

        # 着手可能数: 自分の打てる場所が多く、相手の打てる場所が少ないほど良い
        score = w["mob"] * (cp - co) / (cp + co + 2) + w["mob_lin"] * (cp - co)
        # 隅に打てるかどうか
        score += w["corner_move"] * (pc_(mp & self.corner_mask) - pc_(mo & self.corner_mask))

        # 潜在的な着手可能数: 相手の石に接する空きマスが多いほど、後で打てる場所が増える
        pmp = pc_(empty & self.neighbors(o))
        pmo = pc_(empty & self.neighbors(p))
        score += w["pmob"] * (pmp - pmo) / (pmp + pmo + 2)

        # 開放度: 空きマスに接している自分の石は少ないほど良い
        around_empty = self.neighbors(empty)
        fp = pc_(p & around_empty)
        fo = pc_(o & around_empty)
        score += w["front"] * (fo - fp) / (fp + fo + 1)

        # 隅・X 打ち・C 打ち・隅からつながる辺の確定石
        stable_p = 0
        stable_o = 0
        for cb, xb, cmask, path_h, path_v in self.corner_info:
            if cb & p:
                score += w["corner"]
                for path in (path_h, path_v):
                    for b in path:
                        if b & p:
                            stable_p |= b
                        else:
                            break
            elif cb & o:
                score -= w["corner"]
                for path in (path_h, path_v):
                    for b in path:
                        if b & o:
                            stable_o |= b
                        else:
                            break
            else:
                # 隅が空いているのに X / C に石があるのは危険
                if xb & p:
                    score -= w["x"]
                elif xb & o:
                    score += w["x"]
                score -= w["c"] * (pc_(cmask & p) - pc_(cmask & o))
        score += w["stable"] * (pc_(stable_p & ~self.corner_mask) - pc_(stable_o & ~self.corner_mask))

        score += w["edge"] * (pc_(p & self.edge_mask) - pc_(o & self.edge_mask))
        score += w["disc"] * (pc_(p) - pc_(o))

        if self.learned is not None:
            # 手作りの評価を土台にして、形ごとの学習した補正を足す
            W = self.learned[phase_of(self.n - pc_(occupied))]
            s = W[I_BIAS] + W[I_MOB] * (cp - co) + W[I_BASE] * score / 100
            s += sum(map(W.__getitem__, pattern_features(p, o)))
            return int(s * 100)
        return int(score)

    def hand_evaluate(self, p, o):
        """手作りの評価だけ (学習用)。"""
        learned, self.learned = self.learned, None
        try:
            return self.evaluate(p, o)
        finally:
            self.learned = learned

    def stable_edges(self, p, o):
        """辺の確定石 (隅からつながる同じ色の石、埋まりきった辺の石)。(p の確定石, o の確定石)。"""
        sp = so = 0
        for cb, _, _, path_h, path_v in self.corner_info:
            if cb & p:
                owner = p
            elif cb & o:
                owner = o
            else:
                continue
            acc = 0
            for path in (path_h, path_v):
                for b in path:
                    if b & owner:
                        acc |= b
                    else:
                        break
            if owner is p:
                sp |= acc
            else:
                so |= acc
        occ = p | o
        for line in self.edge_lines:
            if occ & line == line:
                sp |= line & p
                so |= line & o
        return sp, so

    # --- 探索 ---

    def order(self, p, o, mv, depth, tt_move):
        bits = []
        while mv:
            b = mv & -mv
            mv ^= b
            bits.append(b)
        if len(bits) <= 1:
            return bits
        prio = self.prio
        if depth >= 3:
            # 相手の着手可能数が少なくなる手から読む (速さ優先の並べ替え)
            keyed = []
            for b in bits:
                f = self.flips(p, o, b)
                np_ = p | b | f
                no = o & ~f
                empty_after = ~(np_ | no) & self.full
                pot = _popcount(self.neighbors(np_) & empty_after)  # 自分の石に接する空きマス (少ないほど良い)
                k = _popcount(self.moves(no, np_)) * 8 + pot - prio[b] * 6
                if b == tt_move:
                    k = -INF
                keyed.append((k, b))
            keyed.sort()
            return [b for _, b in keyed]
        bits.sort(key=lambda b: -prio[b])
        if tt_move in bits:
            bits.remove(tt_move)
            bits.insert(0, tt_move)
        return bits

    def search(self, p, o, depth, alpha, beta, passed):
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self.deadline:
            raise _Timeout

        if (p | o) == self.full:
            return self.final_score(p, o)

        mv = self.moves(p, o)
        if not mv:
            if passed:
                return self.final_score(p, o)
            return -self.search(o, p, depth, -beta, -alpha, True)

        if depth <= 0:
            return self.evaluate(p, o, mv)

        alpha0 = alpha
        key = (p, o)
        tt_move = 0
        if depth >= 2:
            e = self.tt.get(key)
            if e is not None:
                d, flag, val, bm = e
                tt_move = bm
                if d >= depth:
                    if flag == _EXACT:
                        return val
                    if flag == _LOWER:
                        if val > alpha:
                            alpha = val
                    elif val < beta:
                        beta = val
                    if alpha >= beta:
                        return val

        # Multi-ProbCut: 浅く読んだ値から、深く読んでも窓の外になりそうなら読まずに返す
        if self.use_mpc and depth >= MPC_MIN_DEPTH and -MPC_GUARD < alpha and beta < MPC_GUARD:
            prm = MPC_PARAMS.get((depth, mpc_stage(self.n - _popcount(p | o))))
            if prm is not None:
                a, bb, sg = prm
                ds = mpc_shallow_depth(depth)
                up = math.ceil((beta + MPC_T * sg - bb) / a)
                if up < MPC_GUARD and self.search(p, o, ds, up - 1, up, False) >= up:
                    return beta
                lo = math.floor((alpha - MPC_T * sg - bb) / a)
                if lo > -MPC_GUARD and self.search(p, o, ds, lo, lo + 1, False) <= lo:
                    return alpha

        best = -INF
        best_move = 0
        first = True
        for b in self.order(p, o, mv, depth, tt_move):
            f = self.flips(p, o, b)
            np_ = p | b | f
            no = o & ~f
            if first:
                v = -self.search(no, np_, depth - 1, -beta, -alpha, False)
                first = False
            else:
                v = -self.search(no, np_, depth - 1, -alpha - 1, -alpha, False)
                if alpha < v < beta:
                    v = -self.search(no, np_, depth - 1, -beta, -v, False)
            if v > best:
                best = v
                best_move = b
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break

        if depth >= 2:
            if best <= alpha0:
                flag = _UPPER
            elif best >= beta:
                flag = _LOWER
            else:
                flag = _EXACT
            self.tt[key] = (depth, flag, best, best_move)
        return best

    def solve(self, p, o, alpha, beta, passed, empties):
        """終盤の読み切り専用の探索 (評価関数を使わず、最後まで打って石差を返す)。"""
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self.deadline:
            raise _Timeout
        mv = self.moves(p, o)
        if not mv:
            if passed or empties == 0:
                return self.final_score(p, o)
            return -self.solve(o, p, -beta, -alpha, True, empties)
        if empties == 1:
            f = self.flips(p, o, mv)
            return self.final_score(p | mv | f, o & ~f)

        # 確定石による枝刈り: 相手の確定石が W 個なら、自分の石差は最大でも 64 - 2W
        if empties >= 6:
            sp, so = self.stable_edges(p, o)
            upper = (self.n - 2 * _popcount(so)) * EXACT_SCALE
            if upper <= alpha:
                return upper
            lower = (2 * _popcount(sp) - self.n) * EXACT_SCALE
            if lower >= beta:
                return lower

        alpha0 = alpha
        key = None
        tt_move = 0
        if empties >= 7:
            key = (p, o)
            e = self.tt.get(key)
            if e is not None:
                d, flag, val, bm = e
                tt_move = bm
                if d >= 100:  # 読み切り済みの値
                    if flag == _EXACT:
                        return val
                    if flag == _LOWER:
                        if val > alpha:
                            alpha = val
                    elif val < beta:
                        beta = val
                    if alpha >= beta:
                        return val

        if empties >= 6:
            moves = self.order(p, o, mv, 3, tt_move)  # 相手の打てる場所が少なくなる手から
        else:
            moves = []
            prio = self.prio
            while mv:
                b = mv & -mv
                mv ^= b
                moves.append(b)
            # 残りが少ないときは準偶数理論: 空きが奇数の区画の手を先に読む
            empty = ~(p | o) & self.full
            quad_of = self.quad_of
            moves.sort(key=lambda b: (-(_popcount(empty & quad_of[b]) & 1), -prio[b]))

        best = -INF
        best_move = 0
        first = True
        for b in moves:
            f = self.flips(p, o, b)
            np_ = p | b | f
            no = o & ~f
            if first:
                v = -self.solve(no, np_, -beta, -alpha, False, empties - 1)
                first = False
            else:
                v = -self.solve(no, np_, -alpha - 1, -alpha, False, empties - 1)
                if alpha < v < beta:
                    v = -self.solve(no, np_, -beta, -v, False, empties - 1)
            if v > best:
                best = v
                best_move = b
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break

        if key is not None:
            if best <= alpha0:
                flag = _UPPER
            elif best >= beta:
                flag = _LOWER
            else:
                flag = _EXACT
            self.tt[key] = (100, flag, best, best_move)
        return best

    def iterate(self, p, o, root, max_depth, start, budget):
        """反復深化。(最善手, 並べ替えた手の一覧) を返す。時間切れなら、それまでの最善手。"""
        self.deadline = start + budget
        best = root[0]
        for depth in range(1, max_depth + 1):
            cur_best = 0
            try:
                alpha = -INF
                scores = {}
                for i, b in enumerate(root):
                    f = self.flips(p, o, b)
                    np_ = p | b | f
                    no = o & ~f
                    if i == 0:
                        v = -self.search(no, np_, depth - 1, -INF, -alpha, False)
                    else:
                        v = -self.search(no, np_, depth - 1, -alpha - 1, -alpha, False)
                        if v > alpha:
                            v = -self.search(no, np_, depth - 1, -INF, -v, False)
                    scores[b] = v
                    if v > alpha:
                        alpha = v
                        cur_best = b
            except _Timeout:
                if cur_best:
                    best = cur_best
                break
            best = cur_best
            root.sort(key=lambda b: -scores[b])
            if time.perf_counter() - start > budget * 0.6:
                break  # 次の深さは間に合わない見込み
        return best, root

    def choose(self, p, o, legal):
        start = time.perf_counter()
        empties = self.n - _popcount(p | o)
        self.nodes = 0
        if len(self.tt) > 2_000_000:
            self.tt.clear()

        root = self.order(p, o, legal, 3, 0)
        if len(root) == 1:
            return root[0]

        if empties > ENDGAME_EMPTIES:
            best, _ = self.iterate(p, o, root, empties, start, TIME_LIMIT)
            return best

        # 終盤: 少しだけ普通に読んで手の順番を決めてから、勝ち負けを最後まで読み切る
        best, root = self.iterate(p, o, root, min(empties, 8), start, ENDGAME_TIME_LIMIT * 0.15)
        self.deadline = start + ENDGAME_TIME_LIMIT
        try:
            # 窓を (-1 石, +1 石) にしぼると「勝ち・引き分け・負け」だけが速く分かる
            s = EXACT_SCALE
            alpha, beta = -s, s
            win_or_draw = 0
            for i, b in enumerate(root):
                f = self.flips(p, o, b)
                np_ = p | b | f
                no = o & ~f
                if i == 0:
                    v = -self.solve(no, np_, -beta, -alpha, False, empties - 1)
                else:
                    v = -self.solve(no, np_, -alpha - 1, -alpha, False, empties - 1)
                    if alpha < v < beta:
                        v = -self.solve(no, np_, -beta, -v, False, empties - 1)
                if v > alpha:
                    alpha = v
                    win_or_draw = b
                    if v >= beta:
                        break  # 勝ちが確定する手が見つかった
            if win_or_draw:
                best = win_or_draw
        except _Timeout:
            pass  # 読み切れなければ、普通に読んだ最善手を使う
        return best


_engines = {}


# 考える時間は、ファイルの先頭の設定を使う
TIME_LIMIT = STRONG_TIME_LIMIT
ENDGAME_TIME_LIMIT = STRONG_ENDGAME_TIME_LIMIT


_weights_status = ["まだ読んでいない"]


def _load_weights_near():
    """点数表 (strong_ai_weights.bin) を、このファイルと同じフォルダ、無ければ今のフォルダから読む。
    見つからない・壊れているときは None を返し、手作りの評価だけで打つ。"""
    import os

    dirs = []
    try:
        dirs.append(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        pass
    dirs.append(os.getcwd())
    for d in dirs:
        path = os.path.join(d, WEIGHTS_FILE)
        if os.path.exists(path):
            try:
                w = load_learned_weights(path)
            except Exception:
                w = None
            if w is not None:
                _weights_status[0] = f"学習した点数表を使う ({path})"
                return w
            _weights_status[0] = f"{path} が読めないので、手作りの評価だけで打つ"
            return None
    _weights_status[0] = f"{WEIGHTS_FILE} が見つからないので、手作りの評価だけで打つ (置くと強くなる)"
    return None

def _strong_get_action(board, moves):
    """次の一手を返す。

    board: 盤面。board[y][x] で、自分の石 = 1、相手の石 = -1、空き = 0。
           (黒番でも白番でも、自分の石が 1 になるようにそろえて渡されます)
    moves: 今打てる場所の一覧。[[x, y], [x, y], ...]
           x は列 (左から 0, 1, 2, ...)、y は行 (上から 0, 1, 2, ...)。

    戻り値: moves の中の 1 つ ([x, y])。
    """
    if len(moves) == 1:
        return moves[0]
    try:
        h = len(board)
        w = len(board[0])
        eng = _engines.get((h, w))
        if eng is None:
            eng = _engines[(h, w)] = Engine(h, w)
        p = o = 0
        for y in range(h):
            row = board[y]
            for x in range(w):
                c = row[x]
                if c == 1:
                    p |= 1 << (y * w + x)
                elif c == -1:
                    o |= 1 << (y * w + x)
        legal = 0
        for x, y in moves:
            legal |= 1 << (y * w + x)
        b = eng.choose(p, o, legal)
        idx = b.bit_length() - 1
        move = [idx % w, idx // w]
        if move in [list(m) for m in moves]:
            return move
    except Exception:
        pass
    return moves[0]


# ======================================================================
# スロースタート AI
# ======================================================================

class _State:
    """1 局の間だけ覚えておくこと。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.turn = 0              # 自分が何手目か
        self.switch_at = random.randint(*SWITCH_RANDOM) + SWITCH_OFFSET
        self.last_discs = 0
        self.after = None          # 自分が打った直後の局面 (自分の石, 相手の石)


_state = _State()


def _log(msg=""):
    """コマンドプロンプトに出力する。表示できない文字は ? に置き換えて、止まらないようにする。"""
    if not VERBOSE:
        return
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc), flush=True)


def _corner_squares(w, h):
    return {(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)}


def _near_corner_squares(w, h):
    """角の周り: 角が空いているかに関係なく、角に隣接する X 打ち・C 打ちのマス。"""
    near = set()
    for cx, cy in _corner_squares(w, h):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                x, y = cx + dx, cy + dy
                if (dx or dy) and 0 <= x < w and 0 <= y < h:
                    near.add((x, y))
    return near


def _to_bits(board, w, h):
    p = o = 0
    for y in range(h):
        for x in range(w):
            if board[y][x] == 1:
                p |= 1 << (y * w + x)
            elif board[y][x] == -1:
                o |= 1 << (y * w + x)
    return p, o


def _xy(b, w):
    i = b.bit_length() - 1
    return [i % w, i // w]


def _to_disc(v):
    """探索の値を「石何個分」に直す (読み切った値は実際の石差)。"""
    return v / EXACT_SCALE if abs(v) >= MPC_GUARD else v / 100


def _get_engine(h, w):
    eng = _engines.get((h, w))
    if eng is None:
        eng = _engines[(h, w)] = Engine(h, w)
    return eng


def _report_opponent(eng, p, o, w):
    """前の自分の手からの変化を見て、相手が打った手を出力する。"""
    if _state.after is None:
        _log("  相手の手: (この対局で最初の自分の手番)")
        return
    p0, o0 = _state.after
    placed = (p | o) & ~(p0 | o0)
    n_opp_moves = eng.moves(o0, p0).bit_count()
    if not placed:
        _log(f"  相手の手: パス (相手が置ける場所は {n_opp_moves} か所)")
        return
    flipped = (p0 & o).bit_count()
    squares = []
    x = placed
    while x:
        b = x & -x
        x ^= b
        squares.append(_xy(b, w))
    if len(squares) == 1:
        _log(f"  相手の手: {squares[0]} (返したコマ {flipped}、相手が置けた場所 {n_opp_moves} か所)")
    else:
        _log(f"  相手の手: {', '.join(map(str, squares))} の {len(squares)} 手 (その間こちらはパス、返されたコマ 合計 {flipped})")


def _w(s):
    """表示幅 (全角は 2)。"""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in "WFA" else 1 for ch in s)


def _rj(s, n):
    return " " * max(0, n - _w(s)) + s


def _lj(s, n):
    return s + " " * max(0, n - _w(s))


def _print_table(rows):
    """置ける場所の一覧を表にして出力する。rows: [(手, 返すコマ, 評価値の文字, 種類, 判定), ...]"""
    _log("    手       返すコマ   評価値      種類        判定")
    for mv, fl, ev, kind, verdict in rows:
        _log(f"    [{mv[0]},{mv[1]}]    {fl:>3}      {ev:>8}    {kind:<8}    {verdict}")


def _evaluate_all(eng, p, o, cand_bits, time_limit, max_depth=None):
    """候補の手を全部、窓を狭めずに読んで正確に評価する。時間内 (かつ max_depth 以内) に読み終えた一番深い値を返す。"""
    start = time.perf_counter()
    eng.deadline = start + time_limit
    empties = eng.n - (p | o).bit_count()
    scores, prev, depth_done = {}, {}, 0
    for depth in range(1, min(empties, max_depth or empties) + 1):
        cur = {}
        try:
            for b in cand_bits:
                f = eng.flips(p, o, b)
                cur[b] = -eng.search(o & ~f, p | b | f, depth - 1, -INF, INF, False)
        except _Timeout:
            break
        prev, scores, depth_done = scores, cur, depth
        if time.perf_counter() - start > time_limit * 0.4:
            break  # 次の深さは間に合わない見込み
    if not scores:  # 1 手分も読めなかったときは、局面の評価だけで決める
        for b in cand_bits:
            f = eng.flips(p, o, b)
            scores[b] = -eng.evaluate(o & ~f, p | b | f)
    return {b: _even_odd_avg(v, prev.get(b)) for b, v in scores.items()}, depth_done


def _even_odd_avg(v, v_prev):
    """読みの深さが偶数か奇数かで評価値が上下にぶれる (最後に打った側が 2〜3 石分有利に見える) ので、
    1 手浅い読みの値と平均して打ち消す。読み切った値はそのまま使う。"""
    if v_prev is None or abs(v) >= MPC_GUARD or abs(v_prev) >= MPC_GUARD:
        return _to_disc(v)
    return _to_disc((v + v_prev) / 2)


def _strong_midgame(eng, p, o, legal_bits):
    """strong 用 (中盤): strong_ai の反復深化と同じ手順で選ぶ。(手, 各手の値, 読んだ深さ, 秒) を返す。"""
    start = time.perf_counter()
    eng.deadline = start + STRONG_TIME_LIMIT
    eng.nodes = 0
    if len(eng.tt) > 2_000_000:
        eng.tt.clear()
    root = eng.order(p, o, legal_bits, 3, 0)
    empties = eng.n - (p | o).bit_count()
    best, scores, depth_done = root[0], {}, 0
    prev_best_v = None  # 1 手浅い読みでの最善の値 (偶数・奇数のぶれを打ち消す表示用)
    for depth in range(1, empties + 1):
        cur_best, cur = 0, {}
        try:
            alpha = -INF
            for i, b in enumerate(root):
                f = eng.flips(p, o, b)
                np_, no = p | b | f, o & ~f
                if i == 0:
                    v = -eng.search(no, np_, depth - 1, -INF, -alpha, False)
                else:
                    v = -eng.search(no, np_, depth - 1, -alpha - 1, -alpha, False)
                    if v > alpha:
                        v = -eng.search(no, np_, depth - 1, -INF, -v, False)
                cur[b] = v
                if v > alpha:
                    alpha, cur_best = v, b
        except _Timeout:
            if cur_best:
                best = cur_best
            break
        if scores:
            prev_best_v = scores[best]
        best, scores, depth_done = cur_best, cur, depth
        root.sort(key=lambda b: -cur[b])
        if time.perf_counter() - start > STRONG_TIME_LIMIT * 0.6:
            break
    out = {b: _to_disc(v) for b, v in scores.items()}
    if best in scores:
        out[best] = _even_odd_avg(scores[best], prev_best_v)
    return best, out, depth_done, time.perf_counter() - start


def _choose(board, moves):
    h, w = len(board), len(board[0])
    discs = sum(1 for row in board for c in row if c != 0)
    if discs < _state.last_discs or discs <= 5:
        _state.reset()  # 新しい対局が始まった
    _state.last_discs = discs
    _state.turn += 1
    mode = "normal" if _state.turn < _state.switch_at else "strong"

    eng = _get_engine(h, w)
    p, o = _to_bits(board, w, h)
    bit = lambda m: 1 << (m[1] * w + m[0])
    flips = {tuple(m): eng.flips(p, o, bit(m)).bit_count() for m in moves}
    corners, near = _corner_squares(w, h), _near_corner_squares(w, h)
    kind = lambda m: "角" if tuple(m) in corners else ("角の周り" if tuple(m) in near else "-")

    _log("=" * 64)
    _log(f"[スロースタートAI] 自分の {_state.turn} 手目 / 本気を出すのは {_state.switch_at} 手目から → 今は {mode}")
    if _state.turn == 1:
        _log(f"  点数表: {_weights_status[0]}")
    _report_opponent(eng, p, o, w)
    _log(f"  空きマス {w * h - discs}、石 自分 {p.bit_count()} - 相手 {o.bit_count()}、置ける場所 {len(moves)} か所")

    if len(moves) == 1:
        m = moves[0]
        _print_table([(m, flips[tuple(m)], "-", kind(m), "選択 (打てるのはここだけ)")])
        return m, "打てるのはここだけ"

    corner_moves = [m for m in moves if tuple(m) in corners]
    if corner_moves:
        m = max(corner_moves, key=lambda c: flips[tuple(c)])
        _print_table([(c, flips[tuple(c)], "-", kind(c),
                       "選択 (角を優先)" if c == m else ("角 (返すコマが少ない)" if c in corner_moves else "-"))
                      for c in moves])
        return m, "角が空いているので優先して取った"

    if mode == "strong":
        empties = w * h - discs
        if empties <= ENDGAME_EMPTIES:
            t = time.perf_counter()
            m = _strong_get_action(board, moves)
            _print_table([(c, flips[tuple(c)], "-", kind(c), "選択" if c == m else "-") for c in moves])
            return m, f"本気モード: 残り {empties} マスなので勝ち負けを最後まで読み切った ({time.perf_counter() - t:.1f} 秒、読んだ局面 {eng.nodes})"
        legal_bits = 0
        for c in moves:
            legal_bits |= bit(c)
        b, sc, depth, sec = _strong_midgame(eng, p, o, legal_bits)
        m = _xy(b, w)
        nodes = eng.nodes
        # 表示用の参考値: 本番の探索は最善手以外の正確な値を残さないので、全部の手を浅めに正確に読み直す
        ref_depth = max(1, min(4, depth - 2))
        ref, ref_done = _evaluate_all(eng, p, o, [bit(c) for c in moves], REFERENCE_TIME_LIMIT, ref_depth)
        best_v = sc.get(b)
        best_txt = "-" if best_v is None else f"{best_v:+.1f}"
        h_main, h_ref = f"本番({depth}手先)", f"浅い読み({ref_done}手先)"
        _log("    " + _lj("手", 9) + _lj("返すコマ", 10) + _rj(h_main, 16) + _rj(h_ref, 20) + "    " + _lj("種類", 12) + "判定")
        for c in sorted(moves, key=lambda c: (c != m, -ref.get(bit(c), -1e9))):
            v = ref.get(bit(c))
            main = best_txt if c == m else ("-" if best_v is None else f"{best_v:+.1f} より悪い")
            verdict = "選択 (本番の探索でいちばん良い手)" if c == m else "-"
            _log("    " + _lj(f"[{c[0]},{c[1]}]", 9) + _rj(str(flips[tuple(c)]), 5) + " " * 5 + _rj(main, 16)
                 + _rj("-" if v is None else f"{v:+.1f}", 20) + "    " + _lj(kind(c), 12) + verdict)
        _log(f"    (本番: {depth} 手先まで読んで手を決めた値。速く読むため、選んだ手より悪いとわかった手は正確な値を出さない。"
             f"浅い読み: 全部の手を {ref_done} 手先と 1 手浅い読みの平均で読み直した参考値で、手の選び方には使わない)")
        return m, f"本気モード: strong_ai と同じ探索でいちばん良い手 ({sec:.1f} 秒、読んだ局面 {nodes})"

    # --- normal ---
    cand = [c for c in moves if tuple(c) not in near]
    note = ""
    if not cand:
        cand, note = list(moves), "角の周りにしか打てないので、角の周りも候補にした。"
    t = time.perf_counter()
    scores, depth = _evaluate_all(eng, p, o, [bit(c) for c in cand], NORMAL_TIME_LIMIT)
    sc = {tuple(c): scores[bit(c)] for c in cand}
    worst = min(sc.values())
    keep = [c for c in cand if sc[tuple(c)] > worst] if len(cand) >= 2 else cand
    if not keep:
        keep = cand  # 全部同じ評価値なら何も外さない
    if NORMAL_POLICY == "median":
        ordered = sorted(keep, key=lambda c: sc[tuple(c)])
        m = ordered[len(ordered) // 2]
        why = "評価値が中央値の手"
    elif NORMAL_POLICY == "zero":
        m = min(keep, key=lambda c: (abs(sc[tuple(c)]), -sc[tuple(c)]))
        why = "評価値が 0 に近い手 (互角を保つ)"
    else:
        plus = [c for c in keep if sc[tuple(c)] >= 0]
        if plus:
            m = min(plus, key=lambda c: sc[tuple(c)])
            why = "評価値が 0 以上で一番小さい手 (互角を保ちつつ不利にしない)"
        else:
            m = max(keep, key=lambda c: sc[tuple(c)])
            why = "0 以上の手がないので一番良い手"
    rows = []
    for c in sorted(moves, key=lambda c: -sc.get(tuple(c), -1e9)):
        v = sc.get(tuple(c))
        if c == m:
            verdict = "選択 (" + why + ")"
        elif v is None:
            verdict = "除外 (角の周り)"
        elif c not in keep:
            verdict = "除外 (最悪の手)"
        else:
            verdict = "候補"
        rows.append((c, flips[tuple(c)], "-" if v is None else f"{v:+.1f}", kind(c), verdict))
    _print_table(rows)
    _log(f"    (評価値は石何個分の有利さ。全部の手を {depth} 手先と 1 手浅い読みの平均、{time.perf_counter() - t:.1f} 秒)")
    if note:
        _log("    " + note)
    return m, f"普通の手: {why}"


def get_action(board, moves):
    """次の一手を返す。

    board: 盤面。board[y][x] で、自分の石 = 1、相手の石 = -1、空き = 0。
    moves: 今打てる場所の一覧。[[x, y], [x, y], ...]
    戻り値: moves の中の 1 つ ([x, y])。
    """
    h, w = len(board), len(board[0])
    m, reason = _choose(board, moves)
    # 打った直後の局面を覚えておく (次の手番で、相手が何を打ったかを調べるため)
    eng = _get_engine(h, w)
    p, o = _to_bits(board, w, h)
    b = 1 << (m[1] * w + m[0])
    f = eng.flips(p, o, b)
    _state.after = (p | b | f, o & ~f)
    _log(f"  → 選んだ手: [{m[0]},{m[1]}] (返すコマ {f.bit_count()})  理由: {reason}")
    return m
