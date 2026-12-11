"""自己対戦による強化学習を、自動で何回か繰り返す。

    python train/rl_loop.py --iters 3

1 回分の流れ (AlphaZero と同じ「自己対戦 → 学習 → 強ければ入れ替え」):
  1. 今の一番強い AI (strong_ai.py + strong_ai_weights.bin) の写しを作り、その写し同士で自己対戦する。
     ランダムな序盤は学習に使わず、途中のランダムな手も打たない (train/selfplay.py --clean)。
  2. これまでの対局データ全部で、GPU で点数表を学び直す (train/fit_gpu.py)。
  3. 新しい点数表の版と今の版を対戦させ、GATE (既定 55%) 以上勝ったら入れ替える。
  4. 入れ替えたら、1 ファイル版の my_ai.py (スロースタート AI) も作り直す (train/build_my_ai.py)。
経過は train/data/rl_log.txt に書く。入れ替える前の点数表は train/data/rl_rN_prev_weights.bin に残す。
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
LOG = DATA / "rl_log.txt"
GPU_PY = ROOT / ".venv-gpu" / "Scripts" / "python.exe"


def log(msg):
    line = f"[{time.strftime('%m/%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(cmd, out_file):
    """コマンドを実行し、出力をファイルに残す。失敗したら止める。"""
    with open(out_file, "w", encoding="utf-8") as fh:
        r = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    if r.returncode != 0:
        raise RuntimeError(f"失敗しました ({r.returncode}): {' '.join(map(str, cmd))} → {out_file}")
    return Path(out_file).read_text(encoding="utf-8", errors="replace")


def snapshot(folder: Path, weights: Path):
    """strong_ai.py と点数表の写しを folder に作る (学習中に元を書き換えても影響しない)。"""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "strong_ai.py", folder / "strong_ai.py")
    shutil.copy(weights, folder / "strong_ai_weights.bin")
    return folder / "strong_ai.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--selfplay-seconds", type=int, default=2400, help="1 回の自己対戦の時間 (秒)")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--depth", type=int, default=4, help="自己対戦で中盤に読む深さ")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--match-games", type=int, default=200)
    ap.add_argument("--match-time", type=float, default=0.3)
    ap.add_argument("--gate", type=float, default=55.0, help="入れ替える勝率 (%)")
    ap.add_argument("--start", type=int, default=3, help="最初の回の番号 (データのファイル名に使う)")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    log(f"強化学習を始めます: {args.iters} 回、自己対戦 {args.selfplay_seconds} 秒/回、入れ替えの基準 {args.gate}%")

    for k in range(args.start, args.start + args.iters):
        tag = f"r{k}"
        log(f"===== {tag} =====")
        # 1. 自己対戦 (今の一番強い AI の写し同士)
        gen = snapshot(DATA / f"rl_{tag}_gen", ROOT / "strong_ai_weights.bin")
        games = DATA / f"games_round{k}.bin"
        out = run([sys.executable, HERE / "selfplay.py", "--engine", gen, "--depth", args.depth,
                   "--random-rate", "0", "--clean", "--games", "1000000", "--workers", args.workers,
                   "--max-seconds", args.selfplay_seconds, "--out", games], DATA / f"rl_{tag}_selfplay.log")
        log("自己対戦: " + out.strip().splitlines()[-1])

        # 2. これまでのデータ全部で学び直す
        data_files = sorted(DATA.glob("games_*.bin"))
        cand_w = DATA / f"rl_{tag}_weights.bin"
        out = run([GPU_PY, HERE / "fit_gpu.py", "--epochs", args.epochs, "--data", *data_files, "--out", cand_w],
                  DATA / f"rl_{tag}_fit.log")
        best = [l for l in out.splitlines() if "最良の検証誤差" in l]
        log(f"学習 ({len(data_files)} ファイル): " + (best[-1] if best else "?"))
        for f in DATA.glob("features_*.npz"):  # 特徴の計算結果は 1 GB 近くあるので、使い終わったら消す
            f.unlink()

        # 3. 新しい版と今の版を対戦させる
        cand = snapshot(DATA / f"rl_{tag}_cand", cand_w)
        cur = snapshot(DATA / f"rl_{tag}_cur", ROOT / "strong_ai_weights.bin")
        # 総当たりの表では、ファイル名ではなくフォルダ名で区別できるよう名前を変える
        cand_py = cand.with_name(f"cand_{tag}.py")
        cur_py = cur.with_name(f"cur_{tag}.py")
        cand.rename(cand_py)
        cur.rename(cur_py)
        out = run([sys.executable, ROOT / "ais" / "tournament.py", "--players", cand_py, cur_py,
                   "--games", args.match_games, "--time", args.match_time, "--opening", "6"],
                  DATA / f"rl_{tag}_match.txt")
        m = re.search(rf"cand_{tag}\s+([\d.]+)%", out)
        if not m:
            raise RuntimeError("対戦結果を読み取れませんでした: " + str(DATA / f"rl_{tag}_match.txt"))
        rate = float(m.group(1))
        log(f"対戦: 新しい版の勝率 {rate:.1f}% ({args.match_games} 局、1 手 {args.match_time} 秒)")

        # 4. 基準以上なら入れ替える
        if rate >= args.gate:
            shutil.copy(ROOT / "strong_ai_weights.bin", DATA / f"rl_{tag}_prev_weights.bin")
            shutil.copy(cand_w, ROOT / "strong_ai_weights.bin")
            run([sys.executable, HERE / "build_my_ai.py"], DATA / f"rl_{tag}_build.log")
            log(f"採用: strong_ai_weights.bin を入れ替え、my_ai.py を作り直しました (前の点数表は rl_{tag}_prev_weights.bin)")
        else:
            log("不採用: 今の点数表のままにします (この回の対局データは次の学習に使います)")
    log("強化学習を終わりました")


if __name__ == "__main__":
    main()
