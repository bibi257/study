"""αβ 法 AI: 位置評価表だけを評価関数にして、決まった深さ (DEPTH 手先) まで読む。

my_ai.py との違い: 時間ではなく深さ固定・置換表なし・評価は点数表のみ・終盤の読み切りなし。
"""

DEPTH = 4
INF = 10 ** 9


class Board:
    def __init__(self, h, w):
        self.full = (1 << (h * w)) - 1
        col0 = col_last = 0
        for y in range(h):
            col0 |= 1 << (y * w)
            col_last |= 1 << (y * w + w - 1)
        self.ldirs, self.rdirs = [], []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    s = dy * w + dx
                    m = self.full & (~col0 if dx == 1 else ~col_last if dx == -1 else self.full)
                    (self.ldirs if s > 0 else self.rdirs).append((abs(s), m))
        # 位置の点数を「同じ点数のマスの集合」にまとめる
        groups = {}
        for y in range(h):
            for x in range(w):
                ex, ey = min(x, w - 1 - x), min(y, h - 1 - y)
                if ex == 0 and ey == 0:
                    v = 100
                elif ex == 1 and ey == 1:
                    v = -50
                elif (ex, ey) in ((0, 1), (1, 0)):
                    v = -20
                elif ex == 0 or ey == 0:
                    v = 10 if (ex, ey) in ((0, 2), (2, 0)) else 5
                elif ex == 1 or ey == 1:
                    v = -2
                else:
                    v = -1
                groups[v] = groups.get(v, 0) | (1 << (y * w + x))
        self.groups = list(groups.items())

    def moves(self, p, o):
        empty = ~(p | o) & self.full
        mv = 0
        for s, m in self.ldirs:
            mo, me = m & o, m & empty
            t = (p << s) & mo
            while t:
                t <<= s
                mv |= t & me
                t &= mo
        for s, m in self.rdirs:
            mo, me = m & o, m & empty
            t = (p >> s) & mo
            while t:
                t >>= s
                mv |= t & me
                t &= mo
        return mv

    def flips(self, p, o, b):
        f = 0
        for s, m in self.ldirs:
            t, acc = (b << s) & m & o, 0
            while t:
                acc |= t
                t = (t << s) & m
                if t & p:
                    f |= acc
                    break
                t &= o
        for s, m in self.rdirs:
            t, acc = (b >> s) & m & o, 0
            while t:
                acc |= t
                t = (t >> s) & m
                if t & p:
                    f |= acc
                    break
                t &= o
        return f

    def evaluate(self, p, o):
        return sum(v * (bin(p & g).count("1") - bin(o & g).count("1")) for v, g in self.groups)

    def search(self, p, o, depth, alpha, beta, passed=False):
        mv = self.moves(p, o)
        if not mv:
            if passed:
                d = bin(p).count("1") - bin(o).count("1")
                return d * 10000
            return -self.search(o, p, depth, -beta, -alpha, True)
        if depth == 0:
            return self.evaluate(p, o)
        while mv:
            b = mv & -mv
            mv ^= b
            f = self.flips(p, o, b)
            v = -self.search(o & ~f, p | b | f, depth - 1, -beta, -alpha)
            if v > alpha:
                alpha = v
                if alpha >= beta:
                    break
        return alpha


def get_action(board, moves):
    h, w = len(board), len(board[0])
    bd = Board(h, w)
    p = o = 0
    for y in range(h):
        for x in range(w):
            if board[y][x] == 1:
                p |= 1 << (y * w + x)
            elif board[y][x] == -1:
                o |= 1 << (y * w + x)
    best, alpha = moves[0], -INF
    for x, y in moves:
        b = 1 << (y * w + x)
        f = bd.flips(p, o, b)
        v = -bd.search(o & ~f, p | b | f, DEPTH - 1, -INF, -alpha)
        if v > alpha:
            alpha, best = v, [x, y]
    return best
