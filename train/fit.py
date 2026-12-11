"""対局データから、my_ai の点数表 (形ごとの点数) を学習する。

    python train/fit.py                 # train/data/*.bin を全部使う
    python train/fit.py --epochs 20

局面ごとに「手作りの評価 × 倍率 + 形の点数の合計 + 着手可能数の差 × 係数 + 定数」が最終石差に近づくように、
確率的勾配降下法 (正規化 LMS) で点数を少しずつ直す。序盤〜終盤の 6 段階は別々のプロセスで同時に学習する。
結果は my_ai.py と同じフォルダの my_ai_weights.bin に保存する。
"""

from __future__ import annotations

import argparse
import array
import random
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import my_ai as M  # noqa: E402


def load_phase(files, phase):
    eng = M.Engine(8, 8)
    samples = []
    for fn in files:
        data = Path(fn).read_bytes()
        for p, o, y in struct.iter_unpack("<QQb", data[: len(data) // 17 * 17]):
            empties = 64 - (p | o).bit_count()
            if M.phase_of(empties) != phase:
                continue
            mob = eng.moves(p, o).bit_count() - eng.moves(o, p).bit_count()
            base = eng.hand_evaluate(p, o) / 100  # 手作りの評価 (石単位)
            feats = M.pattern_features(p, o)
            # 同じ形が何回も出る局面 (対称な盤面) で修正が強くなりすぎないよう、重なり具合で割る
            counts = {}
            for f in feats:
                counts[f] = counts.get(f, 0) + 1
            norm = sum(c * c for c in counts.values())
            samples.append((feats, mob, base, y, norm))
    return samples


def train_phase(args):
    files, phase, epochs, lr0, shrink, seed = args
    t0 = time.time()
    samples = load_phase(files, phase)
    n_val = max(1, len(samples) // 20)
    val = samples[-n_val:]  # 後半の対局を検証用に取っておく
    tr = samples[:-n_val]
    log = []

    # 1. 手作りの評価を石差に合わせる倍率を、最小二乗法で一度に決める (土台)
    sxx = sum(b * b for _, _, b, _, _ in tr) or 1.0
    a = sum(b * y for _, _, b, y, _ in tr) / sxx

    # 2. 土台で説明しきれない分を、形ごとの点数で少しずつ補正する
    W = [0.0] * M.N_WEIGHTS
    wm = 0.0
    bias = 0.0
    seen = [0] * M.N_PATTERN  # 形ごとの出現回数
    for feats, *_ in tr:
        for f in feats:
            seen[f] += 1
    keep = [c / (c + shrink) for c in seen]  # 珍しい形ほど点数を 0 に近づける倍率
    rng = random.Random(seed)

    def finished(Wcur):
        Wf = [w * k for w, k in zip(Wcur, keep)] + [0.0] * (M.N_WEIGHTS - M.N_PATTERN)
        Wf[M.I_MOB] = wm
        Wf[M.I_BIAS] = bias
        Wf[M.I_BASE] = a
        return Wf

    def rmse(data, Wf):
        s = 0.0
        for feats, mob, base, y, _ in data:
            e = y - (Wf[M.I_BIAS] + Wf[M.I_MOB] * mob + Wf[M.I_BASE] * base + sum(map(Wf.__getitem__, feats)))
            s += e * e
        return (s / max(1, len(data))) ** 0.5

    base_only = rmse(val, finished([0.0] * M.N_WEIGHTS))
    log.append(f"  段階{phase}: 手作りの評価だけ (倍率 {a:.3f}) の検証誤差 {base_only:.2f} 石")
    best = (float("inf"), None)
    for ep in range(epochs):
        lr = lr0 / (1 + ep * 0.3)
        lr_m = lr / 2000
        lr_b = lr / 100
        rng.shuffle(tr)
        for feats, mob, base, y, norm in tr:
            err = y - (bias + wm * mob + a * base + sum(map(W.__getitem__, feats)))
            step = lr * err / norm
            for f in feats:
                W[f] += step
            wm += lr_m * err * mob
            bias += lr_b * err
        Wf = finished(W)
        v = rmse(val, Wf)
        log.append(f"  段階{phase} epoch{ep + 1}: 検証誤差 {v:.2f} 石")
        if v < best[0]:
            best = (v, Wf)
    log.append(f"  段階{phase}: 局面 {len(samples)}, 手作りだけ {base_only:.2f} → 学習後 {best[0]:.2f} 石, {time.time() - t0:.0f} 秒")
    return phase, best[1], log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.3, help="1 局面あたりの修正の強さ (0〜1)")
    ap.add_argument("--shrink", type=float, default=30, help="出現回数がこれくらいの形は点数を半分にする")
    ap.add_argument("--out", default=str(ROOT / M.WEIGHTS_FILE))
    args = ap.parse_args()
    files = args.data or sorted(str(f) for f in (HERE / "data").glob("games_*.bin"))
    print("データ:", ", ".join(Path(f).name for f in files))
    jobs = [(files, ph, args.epochs, args.lr, args.shrink, ph) for ph in range(M.N_PHASES)]
    result = [None] * M.N_PHASES
    with ProcessPoolExecutor(M.N_PHASES) as ex:
        for phase, W, log in ex.map(train_phase, jobs):
            result[phase] = W
            print("\n".join(log), flush=True)
    arr = array.array("f")
    for W in result:
        arr.extend(W)
    Path(args.out).write_bytes(zlib.compress(arr.tobytes(), 9))
    print(f"保存しました: {args.out} ({Path(args.out).stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
