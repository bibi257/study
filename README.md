# オセロ AI の強化学習 (GitHub Actions)

`rl` ブランチに push すると、自己対戦による強化学習を 3 回続けて行います (`.github/workflows/rl.yml`)。

1 回分 (`.github/workflows/rl-iter.yml`):
1. 今の一番強い AI 同士で自己対戦 (10 台 × 40 分、`train/selfplay.py`)
2. これまでの対局データ全部で点数表を学び直す (1 台、CPU 版 PyTorch、`train/fit_gpu.py --device cpu`)
3. 新しい点数表と今の点数表を 200 局対戦させる (10 台、`ais/tournament.py`)
4. 55% 以上勝ったら、`rl-results` ブランチの `champion/strong_ai_weights.bin` を入れ替える

- `strong_ai.py` / `strong_ai_weights.bin`: AI 本体と、最初の点数表
- `data/base/`: これまでの対局データ (1 回目・2 回目)。2 回目の残りは `selfplay-results` ブランチ
- `scripts/champion.sh`: 今の一番強い点数表で打つ AI を用意する

データの形式: 1 局面 17 バイト (手番側の石 8 バイト + 相手の石 8 バイト + 手番側から見た最終石差 1 バイト)。
