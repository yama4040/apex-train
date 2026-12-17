---
name: reference-commands-misc
description: 実行コマンド: 単一区間の報酬NN・LLM 評価・分析・TASC・マルチエージェント・運転曲線モニター・標準運転曲線
metadata:
  type: reference
---

# 実行コマンド（そのほか・モニター・マルチエージェント）

> 2026-12-18 に旧 CLAUDE.md（1776〜1831行）から本文をそのまま移した記録。日付の無い「今」「本番」は移した時点ではなく、その段落が書かれた日の状態。

# 回帰NNの学習（train_reward_csv_direct/のデータを使用・既定はHL-Gaussianヘッド）
python train_reward_network2.py
python train_reward_network2.py --head scalar        # 旧構成（Huber回帰）の再現
python train_reward_network2.py --bins 19 --guard-bins 1 --sigma-ratio 0.75   # 既定値（明示指定する場合）

# LLMによるデータセット評価（.envにLLM_API_URL/LLM_API_KEYが必要）
python evaluate_csv_with_llm.py

# NN出力とLLMラベルの分布比較
python analyze_reward_nn_vs_llm.py

# ラベル不均衡による予測バイアスの診断（複数モデルを同一分割で比較できる）
python analyze_reward_imbalance.py                   # 本番モデルを診断
python analyze_reward_imbalance.py --noise-check     # ラベルの既約ノイズ（改善余地の上限）も測る

# 出力ヘッドの比較（本番モデルは上書きしない。新ヘッドを本番へ入れる前の検証用）
python train_reward_heads.py --variants baseline hl_gauss
python compare_reward_heads.py --tags _base _hlg

# QNetworkの学習具合（Qテーブルの埋まり具合）を可視化（data/以下の最新重みを自動選択）
python analyze_qnet_coverage.py --overlay-csv comp/12100_0.csv

# TASC制御で停止部分を上書きした運転曲線・CSVの生成（学習後の後処理）
python apply_tasc_to_runcurve.py data/<run> <cycle>          # そのcycleの全テストケース
python apply_tasc_to_runcurve.py data/<run>                  # cycle省略＝最新cycle
python apply_tasc_to_runcurve.py data/<run> <cycle> --cases 0 3 14
python apply_tasc_to_runcurve.py --csv data/<run>/<cycle>_0.csv

# 複数列車の協調運転（マルチエージェント化・設計図 docs_マルチエージェント_設計.md §12）
uv run python ma_scenarios_ymulti.py                                                   # 協調のテストケース MA00〜MA21 の一覧
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --check-consistency    # 一致テスト1〜3（約3分）→ data_ma_ymulti/<日時>_一致テスト/
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --drivers ato std rule dqn --dump --rule-score   # 協調のテスト（24本×4・約2.5分）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --random 200 --drivers ato std rule dqn --no-fig  # ランダム評価（ATO との対の差）
uv run python apex_ma_ymulti.py --init-run data_ymulti/20261117105142_split --init-cycle 23000   # M2 の学習（v24 の単独の重みから続ける・GPU）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --drivers ato rule dqn --dqn-run data_ma_ymulti/<run> --dqn-cycle <cycle>   # M2 の重みで協調のテスト
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --drivers ato rule dqn --dqn-run data_ma_ymulti/<run> --every 1000 --no-fig   # M2 の学習の推移（推移.csv・推移.png）

# 運転曲線モニター（複数駅間・複数列車版。山形の data_ymulti/ のテストケース）
uv run python drive_monitor_ymulti.py                                        # GUI でログを選ぶ
uv run python drive_monitor_ymulti.py data_ymulti/<run>/<サイクル>_<ケース>.csv   # 起動時に読み込む
uv run python drive_monitor_ymulti.py data_ymulti/<run> --cycle 5000 --case 32  # run のフォルダ（既定は最新のサイクル・ケース0）
uv run python drive_monitor_ymulti.py A.csv B.csv                            # 2本を重ねて比べる（B は破線・下段の線路）

# 運転曲線モニター（テストケースのログを再生するGUIアプリ）
python drive_monitor.py                                        # GUIでCSVを選択
python drive_monitor.py data/<run>/0_13.csv                    # 起動時に読み込む
python drive_monitor.py data/<run>/0_0.csv data/<run>/0_13.csv  # 2本を重ねて比較

# 数理モデルによる標準運転曲線（省エネ・定時180秒）の生成とDQNとの比較
python generate_standard_curve.py                                   # standard_curve/ にCSV・PNGを出力
python generate_standard_curve.py --strategy pcb                    # 力行→惰行→制動の3ノッチ運転に固定
python generate_standard_curve.py --compare data/<run>/0_0.csv      # DQNログと指標比較＋重ね描き
python drive_monitor.py standard_curve/standard_curve_11.csv data/<run>/0_0.csv  # モニターで並べて再生
```
※ WSL等でQtのxcbプラグインが読み込めない環境では自動的にwaylandへフォールバックする。
それでも起動しない場合は `sudo apt install -y libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libxkbcommon-x11-0` を実行する。
