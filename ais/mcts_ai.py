"""モンテカルロ木探索 (MCTS / UCT) AI: 評価関数を使わず、ランダムに最後まで打つ試行をくり返して勝率で手を選ぶ。"""

import math
import os
import random
import sys
import time

TIME_LIMIT = 3.0
UCT_C = 1.4

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minimax_ai import Board  # noqa: E402  (同じフォルダのビットボードを使う)


class Node:
    __slots__ = ("p", "o", "move", "parent", "children", "untried", "visits", "wins", "passed")

    def __init__(self, bd, p, o, move, parent, passed):
        # p = このノードで手番の側
        self.p, self.o, self.move, self.parent = p, o, move, parent
        self.passed = passed
        mv = bd.moves(p, o)
        self.untried = []
        while mv:
            b = mv & -mv
            mv ^= b
            self.untried.append(b)
        random.shuffle(self.untried)
        self.children = []
        self.visits = 0
        self.wins = 0.0  # このノードに「来た側」(親の手番) から見た勝ち数


def playout(bd, p, o):
    """p の手番からランダムに最後まで打ち、p から見た結果 (1 勝ち / 0.5 引分 / 0 負け) を返す。"""
    me = True
    passes = 0
    while passes < 2:
        mv = bd.moves(p, o)
        if not mv:
            passes += 1
        else:
            passes = 0
            bits = []
            while mv:
                b = mv & -mv
                mv ^= b
                bits.append(b)
            b = random.choice(bits)
            f = bd.flips(p, o, b)
            p, o = p | b | f, o & ~f
        p, o = o, p
        me = not me
    if not me:
        p, o = o, p
    d = bin(p).count("1") - bin(o).count("1")
    return 1.0 if d > 0 else 0.5 if d == 0 else 0.0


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
    root = Node(bd, p, o, 0, None, False)
    deadline = time.perf_counter() + TIME_LIMIT
    while time.perf_counter() < deadline:
        node = root
        # 1. 選択
        while not node.untried and node.children:
            log_n = math.log(node.visits)
            node = max(node.children, key=lambda c: c.wins / c.visits + UCT_C * math.sqrt(log_n / c.visits))
        # 2. 展開
        if node.untried:
            b = node.untried.pop()
            f = bd.flips(node.p, node.o, b)
            child = Node(bd, node.o & ~f, node.p | b | f, b, node, False)
            node.children.append(child)
            node = child
        elif not node.children and not node.passed and bd.moves(node.o, node.p):
            child = Node(bd, node.o, node.p, 0, node, True)  # パス
            node.children.append(child)
            node = child
        # 3. シミュレーション (node の手番側から見た結果)
        r = playout(bd, node.p, node.o)
        # 4. 逆伝播: wins は「そのノードに来た側」= 手番の逆側から見た値
        while node is not None:
            node.visits += 1
            node.wins += 1.0 - r
            r = 1.0 - r
            node = node.parent
    if not root.children:
        return moves[0]
    best = max(root.children, key=lambda c: c.visits)
    idx = best.move.bit_length() - 1
    move = [idx % w, idx // w]
    return move if move in moves else moves[0]
