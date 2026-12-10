#!/usr/bin/env bash
# 今の「一番強い点数表」で打つ AI を、指定したフォルダに用意する。
#   bash scripts/champion.sh フォルダ [ファイル名(拡張子なし)]
# rl-results ブランチに champion/strong_ai_weights.bin があればそれを、無ければ最初の点数表を使う。
set -e
dir="$1"
name="${2:-strong_ai}"
mkdir -p "$dir"
cp strong_ai.py "$dir/$name.py"
git fetch -q origin rl-results 2>/dev/null || true
if git cat-file -e origin/rl-results:champion/strong_ai_weights.bin 2>/dev/null; then
  git show origin/rl-results:champion/strong_ai_weights.bin > "$dir/strong_ai_weights.bin"
  echo "rl-results の点数表を使います"
else
  cp strong_ai_weights.bin "$dir/strong_ai_weights.bin"
  echo "最初の点数表を使います"
fi
