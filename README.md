# Othello AI — スロースタート AI と強い探索エンジン

[OthelloArena](https://tdu-othello.com) 用のオセロ AI です。序盤はわざと互角を保ち、自分の 4〜8 手目のどこかから本気を出す **スロースタート AI** (`my_ai.py`) と、その本気の部分に使っている **一番強い AI** (`strong_ai.py`) が入っています。

- 対戦に使うのは `my_ai.py` (約 50 KB) と、学習した点数表 `strong_ai_weights.bin` (約 1.2 MB) の 2 つです。標準ライブラリだけで動きます。
- 点数表は `my_ai.py` と同じフォルダ (無ければ今のフォルダ) から読みます。無くても `my_ai.py` 1 つで動きますが、手作りの評価だけになるので弱くなります。
- 対戦用クライアント (`play.py`, `arena/`) は [KousukeIshii/OthelloArenaPython](https://github.com/KousukeIshii/OthelloArenaPython) のものを使います。このリポジトリには含めていません。

## 使い方

クライアントのフォルダに `my_ai.py` と `strong_ai_weights.bin` を置いて、いつもどおり動かします。

```
python play.py
```

毎手、相手の手・置ける場所ごとの評価値・選んだ手と理由がコマンドプロンプトに出ます (`VERBOSE = False` で止められます)。

## my_ai.py の打ち方

| 場面 | 打ち方 |
|---|---|
| 打てる手が 1 つ | その手 |
| 角に打てる | どちらのモードでも必ず角を取る |
| 普通の手 (normal、序盤) | 角の周り 12 マスを外し、全部の手を読んで評価、最悪の手を外して、評価値が 0 に一番近い手を選ぶ (互角を保つ) |
| 強い手 (strong、`random(1..5)+3` 手目から) | `strong_ai.py` と同じ探索。空きマス 21 以上は 2 秒の反復深化 αβ、20 以下は勝ち負けを最後まで読み切る |

評価値は「石何個分有利か」で、読みの深さが偶数か奇数かで出るぶれを打ち消すため、一番深い読みと 1 手浅い読みの値を平均して表示します。

## strong_ai.py の中身

- ビットボード (Python の整数) で着手生成
- 反復深化 + PVS (αβ) + 置換表
- Multi-ProbCut (Logistello 方式の前向き枝刈り。係数は自己対戦の局面で測定)
- 手の並べ替え (相手の着手可能数・潜在的着手可能数)、終盤の準偶数理論、確定石による枝刈り
- 評価関数: 手作りの評価 (着手可能数、開放度、隅、X・C 打ち、辺の確定石) + 形ごとに学習した点数 (辺+2X、隅の 2×5 と 3×3、2〜4 行目、対角線。8 方向の対称性、空きマス数で 6 段階)

## 強さ (1 手 0.3〜1 秒での対戦)

| 比べたもの | 結果 |
|---|---|
| 学習した評価 vs 手作りの評価だけ | 61.5% (200 局) |
| 学習 2 回目 vs 1 回目 | 60.2% (200 局) |
| 強化学習 (GitHub Actions で 3 回) | 1 回目 55.0% で採用、2・3 回目は 50.8%・52.8% で不採用 |
| 強い手の中盤 2 秒 vs 1 秒 | 67.5% (200 局、2 秒を採用) |
| 普通の手を「0 以上で一番小さい手」に変えた版 vs 今の版 | 46.5% (200 局、変えなかった) |
| 比較用 AI 7 種との総当たり | `ais/results.txt` |

詳しい経緯は [docs/report.html](docs/report.html) にまとめています (ダウンロードしてブラウザで開いてください)。

## ファイル

```
my_ai.py                スロースタート AI (train/build_my_ai.py で生成。点数表は同じフォルダから読む)
strong_ai.py            一番強い AI (strong_ai_weights.bin を読む)
strong_ai_weights.bin   学習した点数表 (my_ai.py と strong_ai.py の両方が使う)
ais/                    比較用の AI と総当たり戦 (tournament.py)
train/                  自己対戦・学習・MPC の係数測定・my_ai.py の組み立て
docs/report.html        開発レポート
```

## 作り直す・学習する

```
python train/build_my_ai.py                       # strong_ai.py と点数表から my_ai.py を作る
python ais/tournament.py --games 20 --time 0.3     # 総当たり戦
python ais/tournament.py --players strong_ai my_ai # 2 つだけ対戦
python train/selfplay.py --games 2000 --clean      # 自己対戦で学習データを作る (train/data/)
pip install -r requirements-train.txt
python train/fit_gpu.py --device cpu               # 点数表を学習する
```

GitHub Actions での自己対戦・強化学習・対戦比較のワークフローは、`rl`・`selfplay-run`・`policy-test` ブランチにあります (結果は `rl-results`・`selfplay-results` ブランチ)。
