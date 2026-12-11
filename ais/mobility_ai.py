"""着手可能数 AI: 隅は必ず取り、それ以外は「相手の打てる場所」がいちばん少なくなる手を選ぶ。"""

import random

DIRS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def flips(b, x, y, me):
    h, w = len(b), len(b[0])
    if b[y][x]:
        return []
    out = []
    for dx, dy in DIRS:
        cx, cy, line = x + dx, y + dy, []
        while 0 <= cx < w and 0 <= cy < h and b[cy][cx] == -me:
            line.append((cx, cy))
            cx += dx
            cy += dy
        if line and 0 <= cx < w and 0 <= cy < h and b[cy][cx] == me:
            out += line
    return out


def count_moves(b, me):
    h, w = len(b), len(b[0])
    return sum(1 for y in range(h) for x in range(w) if flips(b, x, y, me))


def get_action(board, moves):
    h, w = len(board), len(board[0])
    corners = {(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)}
    xs = {(1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2)}
    for x, y in moves:
        if (x, y) in corners:
            return [x, y]
    best, best_v = moves[0], 10 ** 9
    for x, y in moves:
        b = [row[:] for row in board]
        for fx, fy in flips(b, x, y, 1):
            b[fy][fx] = 1
        b[y][x] = 1
        v = count_moves(b, -1) * 10 - count_moves(b, 1) * 3 + random.random()
        if (x, y) in xs:
            v += 50
        if v < best_v:
            best, best_v = [x, y], v
    return best
