"""ランダム AI: 合法手の中から適当に 1 つ選ぶ (比較の基準)。"""

import random


def get_action(board, moves):
    return random.choice(moves)
