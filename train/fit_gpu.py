"""PyTorch (GPU) で strong_ai の点数表を学習する。

    .venv-gpu/Scripts/python train/fit_gpu.py               # AMD などの GPU (DirectML) を使う
    .venv-gpu/Scripts/python train/fit_gpu.py --device cpu  # CPU を使う (このパソコンでは CPU の方が速い)

train/fit.py と同じ形 (手作りの評価 × 倍率 + 形ごとの点数 + 着手可能数の差 × 係数 + 定数) を、
Adam で全データを何周も学習する。珍しい形の点数は L2 正則化で 0 に近づける。
学習に使う局面の特徴 (形の番号など) は train/data/features.npz に一度だけ計算して保存する。
結果は strong_ai_weights.bin (strong_ai.py と同じフォルダ) に保存する。
"""

from __future__ import annotations

import argparse
import array
import importlib.util
import os
import struct
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_M = None


def engine_module():
    global _M
    if _M is None:
        spec = importlib.util.spec_from_file_location("strong_ai_fit", ROOT / "strong_ai.py")
        _M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_M)
    return _M


def featurize(chunk):
    M = engine_module()
    eng = M.Engine(8, 8)
    eng.learned = None
    feats = np.zeros((len(chunk), len(M.pattern_features(0, 0))), dtype=np.int32)
    extra = np.zeros((len(chunk), 4), dtype=np.float32)  # 段階, 着手可能数の差, 手作りの評価 (石), 正解
    for k, (p, o, y) in enumerate(chunk):
        feats[k] = M.pattern_features(p, o)
        mob = eng.moves(p, o).bit_count() - eng.moves(o, p).bit_count()
        extra[k] = (M.phase_of(64 - (p | o).bit_count()), mob, eng.evaluate(p, o) / 100, y)
    return feats, extra


def build_cache(files, cache):
    recs = []
    for fn in files:
        data = Path(fn).read_bytes()
        recs += list(struct.iter_unpack("<QQb", data[: len(data) // 17 * 17]))
    print(f"特徴を計算します: {len(recs)} 局面", flush=True)
    chunks = [recs[i:i + 20000] for i in range(0, len(recs), 20000)]
    t0 = time.time()
    with ProcessPoolExecutor(min(8, os.cpu_count())) as ex:  # メモリを使いすぎないよう 8 プロセスまで
        parts = list(ex.map(featurize, chunks))
    feats = np.concatenate([f for f, _ in parts])
    extra = np.concatenate([e for _, e in parts])
    np.savez(cache, feats=feats, extra=extra)
    print(f"  {time.time() - t0:.0f} 秒で計算して保存しました: {cache}", flush=True)
    return feats, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--l2", type=float, default=1e-4, help="点数を 0 に近づける強さ (珍しい形ほど効く)")
    ap.add_argument("--no-base", action="store_true", help="手作りの評価を土台にしない")
    ap.add_argument("--out", default=None)
    ap.add_argument("--data", nargs="*", default=None, help="使うデータ (既定: train/data/*.bin 全部)")
    args = ap.parse_args()
    M = engine_module()

    if args.device == "gpu":
        import torch_directml
        dev = torch_directml.device()
        print("GPU:", torch_directml.device_name(0))
    else:
        dev = torch.device("cpu")
        print("CPU で学習します")

    files = sorted(args.data) if args.data else sorted(str(f) for f in (HERE / "data").glob("games_*.bin"))
    print("データ:", ", ".join(Path(f).name for f in files))
    # データの組み合わせごとに特徴を保存しておく
    tag = "_".join(Path(f).stem for f in files)
    cache = HERE / "data" / f"features_{zlib.crc32(tag.encode()):08x}.npz"
    if cache.exists():
        z = np.load(cache)
        feats, extra = z["feats"], z["extra"]
    else:
        feats, extra = build_cache(files, cache)
    n = len(feats)
    phase = extra[:, 0].astype(np.int64)
    n_val = n // 20
    tr, va = np.arange(n - n_val), np.arange(n - n_val, n)  # 後半の対局を検証用に取っておく

    P, NP = M.N_PHASES, M.N_PATTERN
    feats_t = torch.from_numpy(feats)  # int32 のまま持ち、使う分だけ添字に直す (メモリ節約)
    ph = torch.from_numpy(phase)
    mob = torch.from_numpy(extra[:, 1])
    base = torch.from_numpy(extra[:, 2]) * (0.0 if args.no_base else 1.0)
    y = torch.from_numpy(extra[:, 3])

    W = torch.zeros(P * NP, device=dev, requires_grad=True)  # 形ごとの点数
    S = torch.zeros(P, 3, device=dev, requires_grad=True)    # 段階ごとの (着手可能数の係数, 定数, 土台の倍率)
    with torch.no_grad():
        S[:, 2] = 0.0 if args.no_base else 1.0
    params = [W, S]
    mom = [torch.zeros_like(t) for t in params]
    vel = [torch.zeros_like(t) for t in params]

    def predict(sel):
        i = (feats_t[sel].long() + (ph[sel] * NP)[:, None]).to(dev)  # 段階ごとに別の点数表
        s = S[ph[sel].to(dev)]
        return W[i].sum(1) + s[:, 0] * mob[sel].to(dev) + s[:, 1] + s[:, 2] * base[sel].to(dev)

    def val_rmse():
        with torch.no_grad():
            err = torch.zeros(P)
            cnt = torch.zeros(P)
            for k in range(0, len(va), 65536):
                sel = torch.from_numpy(va[k:k + 65536])
                e = ((predict(sel) - y[sel].to(dev)) ** 2).cpu()
                err.index_add_(0, ph[sel], e)
                cnt.index_add_(0, ph[sel], torch.ones(len(sel)))
            return (err / cnt.clamp(min=1)).sqrt(), float((err.sum() / cnt.sum()).sqrt())

    r0, _ = val_rmse()
    print("学習前 (土台だけ) の検証誤差:", " ".join(f"{v:.2f}" for v in r0.tolist()))
    best = (float("inf"), None)
    step = 0
    rng = np.random.default_rng(0)
    for ep in range(args.epochs):
        t0 = time.time()
        order = rng.permutation(tr)
        for k in range(0, len(order), args.batch):
            sel = torch.from_numpy(order[k:k + args.batch])
            loss = ((predict(sel) - y[sel].to(dev)) ** 2).mean()
            loss.backward()
            step += 1
            with torch.no_grad():  # Adam (GPU が対応している計算だけで書く) + L2 正則化
                W.grad.add_(W, alpha=args.l2)
                for t, m, v in zip(params, mom, vel):
                    g = t.grad
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.999).addcmul_(g, g, value=0.001)
                    mh = m / (1 - 0.9 ** step)
                    vh = v / (1 - 0.999 ** step)
                    t.sub_(args.lr * mh / (vh.sqrt() + 1e-8))
                    t.grad = None
        per, tot = val_rmse()
        print(f"epoch {ep + 1:>2}: 検証誤差 {tot:.2f} 石 (段階別 " + " ".join(f"{v:.2f}" for v in per.tolist()) + f") {time.time() - t0:.1f} 秒", flush=True)
        if tot < best[0]:
            best = (tot, (W.detach().cpu().clone(), S.detach().cpu().clone(), per))
    Wb, Sb, per = best[1]
    out = array.array("f")
    for k in range(P):
        w = Wb[k * NP:(k + 1) * NP].tolist() + [0.0] * (M.N_WEIGHTS - NP)
        w[M.I_MOB], w[M.I_BIAS], w[M.I_BASE] = Sb[k].tolist()
        out.extend(w)
    path = Path(args.out) if args.out else ROOT / M.WEIGHTS_FILE
    path.write_bytes(zlib.compress(out.tobytes(), 9))
    print(f"最良の検証誤差 {best[0]:.2f} 石 (段階別 " + " ".join(f"{v:.2f}" for v in per.tolist()) + f")\n保存しました: {path}")


if __name__ == "__main__":
    main()
