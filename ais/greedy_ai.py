"""貪欲 AI: いちばん多く石を裏返せる手を選ぶ (1 手先だけ見る)。"""

import random

DIRS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def count_flips(board, x, y):
    h, w = len(board), len(board[0])
    total = 0
    for dx, dy in DIRS:
        cx, cy, n = x + dx, y + dy, 0
        while 0 <= cx < w and 0 <= cy < h and board[cy][cx] == -1:
            cx += dx
            cy += dy
            n += 1
        if n and 0 <= cx < w and 0 <= cy < h and board[cy][cx] == 1:
            total += n
    return total


def get_action(board, moves):
    best = max(count_flips(board, x, y) for x, y in moves)
    return random.choice([m for m in moves if count_flips(board, m[0], m[1]) == best])
