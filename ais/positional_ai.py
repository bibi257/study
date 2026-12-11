"""位置評価 AI: マスごとの点数表 (隅は高く、隅の隣は低く) で、打った後の盤面がいちばん良い手を選ぶ。"""

import random

DIRS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
TABLE8 = [
    [100, -20, 10, 5, 5, 10, -20, 100],
    [-20, -50, -2, -2, -2, -2, -50, -20],
    [10, -2, -1, -1, -1, -1, -2, 10],
    [5, -2, -1, -1, -1, -1, -2, 5],
    [5, -2, -1, -1, -1, -1, -2, 5],
    [10, -2, -1, -1, -1, -1, -2, 10],
    [-20, -50, -2, -2, -2, -2, -50, -20],
    [100, -20, 10, 5, 5, 10, -20, 100],
]


def weight(x, y, w, h):
    if w == 8 and h == 8:
        return TABLE8[y][x]
    ex = min(x, w - 1 - x)
    ey = min(y, h - 1 - y)
    if ex == 0 and ey == 0:
        return 100
    if ex == 1 and ey == 1:
        return -50
    if (ex, ey) in ((0, 1), (1, 0)):
        return -20
    if ex == 0 or ey == 0:
        return 8
    if ex == 1 or ey == 1:
        return -2
    return -1


def play(board, x, y):
    h, w = len(board), len(board[0])
    b = [row[:] for row in board]
    for dx, dy in DIRS:
        cx, cy, line = x + dx, y + dy, []
        while 0 <= cx < w and 0 <= cy < h and b[cy][cx] == -1:
            line.append((cx, cy))
            cx += dx
            cy += dy
        if line and 0 <= cx < w and 0 <= cy < h and b[cy][cx] == 1:
            for fx, fy in line:
                b[fy][fx] = 1
    b[y][x] = 1
    return b


def get_action(board, moves):
    h, w = len(board), len(board[0])
    best, best_v = moves[0], -10 ** 9
    for x, y in moves:
        b = play(board, x, y)
        v = sum(weight(i, j, w, h) * b[j][i] for j in range(h) for i in range(w)) + random.random()
        if v > best_v:
            best, best_v = [x, y], v
    return best
