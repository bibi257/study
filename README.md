# オセロ AI の自己対戦データ作り (GitHub Actions)

学習用の自己対戦データを GitHub Actions のサーバー 20 台で手分けして作るためのブランチです。

- `train/selfplay.py`: 自己対戦してデータを作るスクリプト (標準ライブラリのみ)
- `train/gen_r2/strong_ai.py` と `strong_ai_weights.bin`: 対局に使う AI と、その学習済みの点数表
- `.github/workflows/selfplay.yml`: このブランチ (`selfplay-run`) に push すると動く。結果は `selfplay-results` ブランチの `results/` に保存される

データの形式: 1 局面 17 バイト (手番側の石 8 バイト + 相手の石 8 バイト + 手番側から見た最終石差 1 バイト)。
