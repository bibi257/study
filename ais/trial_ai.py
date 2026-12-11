"""お試し AI (OthelloArena のサーバー側 AI) をまねた AI。

観戦メモ (30 手目まで、白 15 手) から推測したルール:
- 隅の隣 (X 打ち・C 打ち) には打たない (候補にあっても一度も選ばなかった)
- その中で、返す枚数がいちばん少ない手を選ぶ (15 手中 10 手が一致)。同じ枚数ならランダム
- 隅に打てる場面は観戦中に無かったので、隅は取ると仮定している (未確認)
"""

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
    h, w = len(board), len(board[0])
    corners = {(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)}
    near_corner = set()
    for cx, cy in corners:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                near_corner.add((cx + dx, cy + dy))
    near_corner -= corners

    corner_moves = [m for m in moves if tuple(m) in corners]
    if corner_moves:
        return random.choice(corner_moves)
    safe = [m for m in moves if tuple(m) not in near_corner] or moves
    fewest = min(count_flips(board, x, y) for x, y in safe)
    return random.choice([m for m in safe if count_flips(board, m[0], m[1]) == fewest])
