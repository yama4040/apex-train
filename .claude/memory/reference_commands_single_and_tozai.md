---
name: reference-commands-single-and-tozai
description: 実行コマンド: 単一区間版・先行列車パターン・東西線5ノッチ版・東西線3ノッチ版（*_tozai）
metadata:
  type: reference
---

# 実行コマンド（単一区間・東西線 *_multi / *_tozai）

> 2026-12-18 に旧 CLAUDE.md（1420〜1451行）から本文をそのまま移した記録。日付の無い「今」「本番」は移した時点ではなく、その段落が書かれた日の状態。

## 実行コマンド例
```bash
# 回帰NNを報酬関数として使うApex DQN学習（本研究で基本的に使用）
python apex2.py

# 先行列車の走行パターンCSVの生成（惰行ポイント40〜65km/h × 次駅停車[30,45,60]秒の78種）
python generate_forward_train.py
python generate_forward_train.py --legacy   # 旧形式（定速走行）のinput/f_train_*.csvを再生成

# 複数駅間版（東西線）の路線諸元の確認・標準運転曲線の生成
python track_multi.py tozai                                  # 駅・ATC現示・勾配の一覧
python train_multi.py                                        # 5ノッチ×勾配の加速度表
python generate_standard_curve_multi.py                      # 全駅間の標準運転曲線を standard_curve_multi/ へ
python generate_standard_curve_multi.py --section 0           # 東陽町→木場のみ
uv run python standard_curve_tozai.py                        # 東西線 B線 東陽町→九段下の標準運転曲線（3ノッチ・現示−1km/h・パターン探索と DP の良い方・約10分）→ standard_curve_tozai/
uv run python standard_curve_tozai.py --section 2 --atc-margin 2   # 1区間だけ・現示から下げる余裕を変える
uv run python standard_curve_tozai.py --method pattern       # パターン探索だけ（数秒。DP を入れる前の曲線）
uv run python standard_curve_dp_tozai.py --section 2          # 動的計画法で1区間を解き、パターン探索と並べる（--t-min 1 で5秒の制約を外す）
# --- 東西線3ノッチ版（*_tozai 系。仮の時刻表）---
uv run python config_tozai.py                                # 駅・仮の時刻表・列車長などの一覧
uv run python generate_forward_train_tozai.py                # 先行の走行表9種 → input/f_train_tozai/
uv run python headway_table_tozai.py                         # 列車間隔の標準表 → headway_table_tozai/
uv run python prompt_tozai.py                                # 下書きのプロンプトを表示
uv run python generate_eval_csv_tozai.py --plan              # 報酬NNの穴を埋める評価用CSV（候補を集めて区分と件数だけ。約20分）
uv run python generate_eval_csv_tozai.py --reuse-candidates  # → 評価用csv_Tozai3/（既定 走行中1,800・停車中600行の目安＋規則の枠）
uv run python evaluate_csv_with_llm_tozai.py --dry-run       # APIを呼ばず全行のプロンプトを確かめる
uv run python evaluate_csv_with_llm_tozai.py --in-dir 評価用csv_Tozai3 --out-dir 評価済ログ_Tozai3 --limit 111 --workers 2 --verbose   # まず 00_試し評価 だけ
python generate_forward_train_multi.py                       # 先行列車パターンを input/f_train_multi/ へ
python generate_eval_csv_multi.py                            # LLM評価用の走行ログを 評価用csv_Tozai/ へ
python evaluate_csv_with_llm_multi.py --dry-run              # APIを呼ばずプロンプトを確認
python evaluate_csv_with_llm_multi.py --workers 6            # LLM評価の本番実行（.env が必要）
