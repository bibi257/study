"""学習用の対局データを作る (my_ai 同士の自己対戦)。

    python train/selfplay.py --games 20000

- 最初の数手はランダム、中盤は浅く読んで打ち、残り 14 マスからは完全に読み切って打つ。
- 各局面 (手番側から見た自分・相手のビットボード) に、最終的な石差 (手番側から見た値) を付けて保存する。
- 保存先: train/data/games_*.bin (1 局面 17 バイト: 自分 8 + 相手 8 + 石差 1)

対局に使う AI は --engine で選ぶ (既定は train/gen_engine.py = 最初の my_ai.py のコピー)。
学習した評価を使う AI を選ぶときは、点数表のファイルを AI と同じフォルダに置く。
2 回目のデータ: python train/selfplay.py --engine train/gen_r2/strong_ai.py --depth 4 --random-rate 0 --clean
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import random
import struct
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXACT_EMPTIES = 14
DEPTH = 3
RANDOM_RATE = 0.03

_M = None


def engine_module(path):
    global _M
    if _M is None:
        spec = importlib.util.spec_from_file_location("gen_engine", path)
        _M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_M)
    return _M


def bits_of(x):
    out = []
    while x:
        b = x & -x
        x ^= b
        out.append(b)
    return out


def play_game(args):
    seed, engine_path, depth, random_rate, clean = args
    M = engine_module(engine_path)
    rng = random.Random(seed)
    eng = M.Engine(8, 8)
    eng.deadline = float("inf")
    p = (1 << 28) | (1 << 35)  # 黒 (先手)
    o = (1 << 27) | (1 << 36)  # 白
    side = 0
    history = []
    last_random = -1  # 最後にランダムな手を打った局面の番号 (clean ならそれより前は保存しない)
    n_random = rng.randint(4, 12)
    ply = 0
    while True:
        mv = eng.moves(p, o)
        if not mv:
            if not eng.moves(o, p):
                break
            p, o, side = o, p, side ^ 1
            continue
        empties = 64 - (p | o).bit_count()
        history.append((p, o, side))
        moves = bits_of(mv)
        if empties > EXACT_EMPTIES and (ply < n_random or rng.random() < random_rate):
            b = rng.choice(moves)
            last_random = len(history) - 1
        elif empties <= EXACT_EMPTIES:
            best, bv = moves[0], -M.INF
            for b in eng.order(p, o, mv, 3, 0):
                f = eng.flips(p, o, b)
                v = -eng.solve(o & ~f, p | b | f, -M.INF, -bv, False, empties - 1)
                if v > bv:
                    best, bv = b, v
            b = best
        else:
            if len(eng.tt) > 300_000:
                eng.tt.clear()
            root = eng.order(p, o, mv, 3, 0)
            rng.shuffle(root)  # 同じ評価の手の選び方を散らす
            b, _ = eng.iterate(p, o, root, depth, time.perf_counter(), 1e9)
        f = eng.flips(p, o, b)
        p, o = o & ~f, p | b | f
        side ^= 1
        ply += 1
    # 終局: p が side の石
    black, white = (p, o) if side == 0 else (o, p)
    bc, wc = black.bit_count(), white.bit_count()
    empties = 64 - bc - wc
    if bc > wc:
        bc += empties
    elif wc > bc:
        wc += empties
    diff = bc - wc
    out = bytearray()
    # clean: ランダムな手を打った局面までは結果が運に左右されるので、学習に使わない (Egaroucid と同じ)
    for hp, ho, hs in history[last_random + 1:] if clean else history:
        out += struct.pack("<QQb", hp, ho, diff if hs == 0 else -diff)
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--engine", default=str(HERE / "gen_engine.py"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--depth", type=int, default=DEPTH, help="中盤に読む深さ")
    ap.add_argument("--random-rate", type=float, default=RANDOM_RATE, help="中盤にランダムな手を打つ確率")
    ap.add_argument("--clean", action="store_true", help="最後のランダムな手より前の局面は保存しない")
    ap.add_argument("--max-seconds", type=float, default=float("inf"), help="この秒数を過ぎたら新しい対局を始めない")
    args = ap.parse_args()
    out = Path(args.out) if args.out else HERE / "data" / f"games_{int(time.time())}.bin"
    out.parent.mkdir(parents=True, exist_ok=True)
    job = lambda: (random.randrange(1 << 62), args.engine, args.depth, args.random_rate, args.clean)
    t0 = time.time()
    n_pos = 0
    k = 0
    with ProcessPoolExecutor(args.workers) as ex, open(out, "ab") as fh:
        pending = set()
        submitted = 0
        while True:
            # 制限時間内なら、空いている分だけ新しい対局を始める
            while submitted < args.games and len(pending) < args.workers * 2 and time.time() - t0 < args.max_seconds:
                pending.add(ex.submit(play_game, job()))
                submitted += 1
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                data = fut.result()
                fh.write(data)
                n_pos += len(data) // 17
                k += 1
                if k % 200 == 0:
                    fh.flush()
                    print(f"{k}/{args.games} 局, {n_pos} 局面, {time.time() - t0:.0f} 秒", flush=True)
    print(f"終了: {k} 局, {n_pos} 局面, {time.time() - t0:.0f} 秒", flush=True)

if __name__ == "__main__":
    main()
