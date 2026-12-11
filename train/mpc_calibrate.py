"""Multi-ProbCut の係数を測る。

    python train/mpc_calibrate.py --per-stage 200

自己対戦データ (train/data/*.bin) から局面を選び、深さ 1〜8 で読んだ値を求める。
深さ d と、その代わりに読む浅い深さ ds の値の組から「深い値 ≈ a × 浅い値 + b」を最小二乗法で当てはめ、
外れ具合の標準偏差 σ と一緒に、strong_ai.py に貼る形で表示する。
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import random
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAX_DEPTH = 8
_M = None


def engine_module():
    global _M
    if _M is None:
        spec = importlib.util.spec_from_file_location("strong_ai_cal", ROOT / "strong_ai.py")
        _M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_M)
    return _M


def values(args):
    p, o = args
    M = engine_module()
    eng = M.Engine(8, 8)
    eng.use_mpc = False
    eng.deadline = float("inf")
    out = []
    for d in range(1, MAX_DEPTH + 1):
        out.append(eng.search(p, o, d, -M.INF, M.INF, False))
    return (64 - (p | o).bit_count(), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-stage", type=int, default=200)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    M = engine_module()
    recs = []
    for fn in sorted((HERE / "data").glob("games_*.bin")):
        data = fn.read_bytes()
        recs += [(p, o) for p, o, _ in struct.iter_unpack("<QQb", data[: len(data) // 17 * 17])]
    rng = random.Random(1)
    rng.shuffle(recs)
    picked = {0: [], 1: [], 2: []}
    eng = M.Engine(8, 8)
    for p, o in recs:
        e = 64 - (p | o).bit_count()
        if e < 21 or e > 56 or not eng.moves(p, o):
            continue
        st = M.mpc_stage(e)
        if len(picked[st]) < args.per_stage:
            picked[st].append((p, o))
        if all(len(v) >= args.per_stage for v in picked.values()):
            break
    jobs = [x for v in picked.values() for x in v]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, r in enumerate(ex.map(values, jobs, chunksize=1), 1):
            results.append(r)
            if k % 60 == 0:
                print(f"  {k}/{len(jobs)} 局面 ({time.time() - t0:.0f} 秒)", flush=True)

    params = {}
    print("\n深さ 段階 浅い深さ  a      b       σ     局面数")
    for d in range(M.MPC_MIN_DEPTH, MAX_DEPTH + 1):
        ds = M.mpc_shallow_depth(d)
        for st in range(3):
            xs, ys = [], []
            for e, v in results:
                if M.mpc_stage(e) != st:
                    continue
                x, y = v[ds - 1], v[d - 1]
                if abs(x) >= M.MPC_GUARD or abs(y) >= M.MPC_GUARD:
                    continue  # 読み切りの値が混じる局面は除く
                xs.append(x)
                ys.append(y)
            n = len(xs)
            if n < 30:
                continue
            mx, my = sum(xs) / n, sum(ys) / n
            sxx = sum((x - mx) ** 2 for x in xs)
            a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            b = my - a * mx
            sg = (sum((y - a * x - b) ** 2 for x, y in zip(xs, ys)) / (n - 2)) ** 0.5
            params[(d, st)] = (round(a, 3), round(b, 1), round(sg, 1))
            print(f"{d:>3} {st:>4} {ds:>6}   {a:6.3f} {b:7.1f} {sg:7.1f}   {n}")
    print("\nMPC_PARAMS = {")
    for k, v in params.items():
        print(f"    {k}: {v},")
    print("}")


if __name__ == "__main__":
    main()
