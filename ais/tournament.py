"""いろいろな AI を総当たりで対戦させて強さを比べる (サーバーには接続しない)。

    python ais/tournament.py                    # 既定: 各組み合わせ 20 局、1 手 0.3 秒
    python ais/tournament.py --games 40 --time 1.0

同じ組み合わせでは、最初の数手をランダムに決めた開局を先手・後手を入れ替えて 2 回ずつ打つ。
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

PLAYERS = {
    "random": HERE / "random_ai.py",
    "greedy": HERE / "greedy_ai.py",
    "positional": HERE / "positional_ai.py",
    "mobility": HERE / "mobility_ai.py",
    "minimax": HERE / "minimax_ai.py",
    "mcts": HERE / "mcts_ai.py",
    "trial": HERE / "trial_ai.py",
    "my_ai": ROOT / "my_ai.py",  # スロースタート AI (1 ファイル版)
    "strong_ai": ROOT / "strong_ai.py",  # いちばん強い AI
    "my_ai_old": HERE / "my_ai.py",  # strong_ai を my_ai.py にする前の my_ai
    "my_ai_v1": HERE / "my_ai_v1.py",
    "my_ai_v2": HERE / "my_ai_v2.py",
}
DIRS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
_loaded = {}


def load(name, think_time):
    if name not in _loaded:
        path = PLAYERS.get(name) or Path(name)  # 一覧に無い名前は .py ファイルのパスとして読む
        spec = importlib.util.spec_from_file_location(f"cmp_{Path(name).stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "TIME_LIMIT"):
            mod.TIME_LIMIT = think_time
        if hasattr(mod, "ENDGAME_TIME_LIMIT"):
            mod.ENDGAME_TIME_LIMIT = think_time * 3
        _loaded[name] = mod
    return _loaded[name]


def flips(b, x, y, c):
    n = len(b)
    if b[y][x]:
        return []
    out = []
    for dx, dy in DIRS:
        cx, cy, line = x + dx, y + dy, []
        while 0 <= cx < n and 0 <= cy < n and b[cy][cx] == -c:
            line.append((cx, cy))
            cx += dx
            cy += dy
        if line and 0 <= cx < n and 0 <= cy < n and b[cy][cx] == c:
            out += line
    return out


def legal(b, c):
    n = len(b)
    return [[x, y] for y in range(n) for x in range(n) if flips(b, x, y, c)]


def play(b, x, y, c):
    for fx, fy in flips(b, x, y, c):
        b[fy][fx] = c
    b[y][x] = c


def run_game(args):
    """(黒の名前, 白の名前, 開局の乱数シード, 開局手数, 思考時間) -> (黒石 - 白石, 各 AI の思考時間)"""
    black, white, seed, opening, think_time, size = args
    rng = random.Random(seed)
    random.seed(seed * 7919 + hash((black, white)) % 1000)
    b = [[0] * size for _ in range(size)]
    m = size // 2
    b[m - 1][m - 1] = b[m][m] = 1
    b[m - 1][m] = b[m][m - 1] = -1
    c = -1
    for _ in range(opening):  # ランダムな開局
        mv = legal(b, c)
        x, y = rng.choice(mv)
        play(b, x, y, c)
        c = -c
    ais = {-1: load(black, think_time), 1: load(white, think_time)}
    spent = {-1: [0.0, 0], 1: [0.0, 0]}
    passes = 0
    while passes < 2:
        mv = legal(b, c)
        if not mv:
            passes += 1
            c = -c
            continue
        passes = 0
        t = time.perf_counter()
        move = ais[c].get_action([[v * c for v in row] for row in b], [list(x) for x in mv])
        spent[c][0] += time.perf_counter() - t
        spent[c][1] += 1
        if move not in mv:
            raise RuntimeError(f"{black if c == -1 else white} returned illegal move {move}")
        play(b, move[0], move[1], c)
        c = -c
    black_n = sum(row.count(-1) for row in b)
    white_n = sum(row.count(1) for row in b)
    return black, white, black_n - white_n, spent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20, help="1 組あたりの対局数 (偶数)")
    ap.add_argument("--time", type=float, default=0.3, help="時間で考える AI の 1 手あたりの秒数")
    ap.add_argument("--opening", type=int, default=4, help="最初にランダムに打つ手数")
    ap.add_argument("--size", type=int, default=8)
    ap.add_argument("--players", nargs="*", default=list(PLAYERS), help="AI の名前か .py ファイルのパス")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    names = args.players
    jobs = []
    for i, a in enumerate(names):
        for bname in names[i + 1:]:
            for g in range(args.games // 2):
                seed = hash((a, bname, g)) % 10 ** 9
                jobs.append((a, bname, seed, args.opening, args.time, args.size))
                jobs.append((bname, a, seed, args.opening, args.time, args.size))

    score = {(a, b): 0.0 for a in names for b in names}  # a の b に対する勝ち点
    games = {(a, b): 0 for a in names for b in names}
    margin = {a: 0 for a in names}
    played = {a: 0 for a in names}
    think = {a: [0.0, 0] for a in names}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (black, white, d, spent) in enumerate(ex.map(run_game, jobs, chunksize=1), 1):
            pb = 1.0 if d > 0 else 0.5 if d == 0 else 0.0
            score[(black, white)] += pb
            score[(white, black)] += 1.0 - pb
            games[(black, white)] += 1
            games[(white, black)] += 1
            margin[black] += d
            margin[white] -= d
            played[black] += 1
            played[white] += 1
            for col, nm in ((-1, black), (1, white)):
                think[nm][0] += spent[col][0]
                think[nm][1] += spent[col][1]
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} 局終了 ({time.time() - t0:.0f} 秒)", flush=True)

    total = {a: sum(score[(a, b)] for b in names if b != a) / max(1, played[a]) for a in names}
    order = sorted(names, key=lambda a: -total[a])
    print()
    print(f"盤 {args.size}x{args.size} / 1 組 {args.games} 局 / 思考時間 {args.time} 秒 / 開局ランダム {args.opening} 手")
    print("勝率 (%) : 行の AI が列の AI に対して (引き分けは 0.5 勝)")
    label = {n: (n if n in PLAYERS else Path(n).stem) for n in names}  # ファイル指定の AI はファイル名で表示
    w = max(len(v) for v in label.values()) + 2
    print(" " * w + "".join(f"{label[n]:>{w}}" for n in order))
    for a in order:
        cells = "".join(f"{'-':>{w}}" if a == b else f"{100 * score[(a, b)] / games[(a, b)]:>{w}.0f}" for b in order)
        print(f"{label[a]:<{w}}" + cells)
    print()
    print(f"{'順位':<4}{'AI':<{w}}{'総合勝率':>8}{'平均石差':>9}{'平均思考時間':>13}")
    for r, a in enumerate(order, 1):
        tt = think[a][0] / max(1, think[a][1])
        print(f"{r:<5}{label[a]:<{w}}{100 * total[a]:>9.1f}%{margin[a] / max(1, played[a]):>+10.1f}{tt:>12.3f}s")


if __name__ == "__main__":
    main()
