"""あなたの AI。このファイルの get_action を書き換えてください。

強いオセロ AI (標準ライブラリのみ):
- 盤面をビットボード (Python の int) で表し、合法手・裏返しを高速に計算する
- 反復深化 + αβ 法 (PVS / Negascout) + 置換表 + 手の並べ替え
- 評価関数: 隅・X 打ち/C 打ちの危険度・確定石 (辺)・着手可能数・開放度・辺
- 終盤は残りマスを最後まで読み切り、石差が最大になる手を選ぶ
- 8x8 以外の盤 (6x6, 10x10 など) でもそのまま動く
"""

import time

# 1 手あたりの考える時間 (秒)。サーバー側に制限は無いので好みで調整してください。
TIME_LIMIT = 3.0
# 残りの空きマスがこれ以下なら、最後まで読み切るために長めに考える
ENDGAME_EMPTIES = 16
ENDGAME_TIME_LIMIT = 8.0

INF = 10 ** 9
EXACT_SCALE = 100000  # 読み切った結果 (石差) は評価値よりも必ず大きくなるようにする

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
        """手番側 p から見た評価値 (石 1 個 ≒ 100)。"""
        pc_ = _popcount
        occupied = p | o
        n_disc = pc_(occupied)
        progress = n_disc / self.n  # 0 (序盤) 〜 1 (終盤)

        if mp is None:
            mp = self.moves(p, o)
        mo = self.moves(o, p)
        cp = pc_(mp)
        co = pc_(mo)
        score = 0.0

        # 着手可能数 (序盤〜中盤ほど重要)
        score += (1.0 - 0.6 * progress) * 900.0 * (cp - co) / (cp + co + 2)
        # 角に打てるかどうか
        score += 300 * (pc_(mp & self.corner_mask) - pc_(mo & self.corner_mask))

        # 開放度: 空きマスに接している石は少ないほど良い
        empty = ~occupied & self.full
        around_empty = self.neighbors(empty)
        fp = pc_(p & around_empty)
        fo = pc_(o & around_empty)
        score += (1.0 - 0.5 * progress) * 600.0 * (fo - fp) / (fp + fo + 1)

        # 隅・X 打ち・C 打ち・辺の確定石
        stable_p = 0
        stable_o = 0
        for cb, xb, cmask, path_h, path_v in self.corner_info:
            if cb & p:
                score += 1000
                for path in (path_h, path_v):
                    for b in path:
                        if b & p:
                            stable_p |= b
                        else:
                            break
            elif cb & o:
                score -= 1000
                for path in (path_h, path_v):
                    for b in path:
                        if b & o:
                            stable_o |= b
                        else:
                            break
            else:
                # 隅が空いているのに X / C に石があるのは危険
                if xb & p:
                    score -= 450
                elif xb & o:
                    score += 450
                score -= 120 * (pc_(cmask & p) - pc_(cmask & o))
        score += 200 * (pc_(stable_p & ~self.corner_mask) - pc_(stable_o & ~self.corner_mask))

        # 辺 (隅・C 以外)
        score += 40 * (pc_(p & self.edge_mask) - pc_(o & self.edge_mask))

        # 石数: 序盤は少ない方が良く、終盤は多い方が良い
        diff = pc_(p) - pc_(o)
        if progress < 0.6:
            score -= 10 * diff
        else:
            score += (progress - 0.6) * 250 * diff

        return int(score)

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
                k = _popcount(self.moves(no, np_)) * 4 - prio[b] * 3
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

    def choose(self, p, o, legal):
        start = time.perf_counter()
        empties = self.n - _popcount(p | o)
        budget = ENDGAME_TIME_LIMIT if empties <= ENDGAME_EMPTIES else TIME_LIMIT
        self.deadline = start + budget
        self.nodes = 0
        if len(self.tt) > 2_000_000:
            self.tt.clear()

        root = self.order(p, o, legal, 3, 0)
        if len(root) == 1:
            return root[0]
        best = root[0]

        for depth in range(1, empties + 1):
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
            if depth >= empties:
                break  # 最後まで読み切った
            if time.perf_counter() - start > budget * 0.35:
                break  # 次の深さは間に合わない見込み
        return best


_engines = {}


def get_action(board, moves):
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
