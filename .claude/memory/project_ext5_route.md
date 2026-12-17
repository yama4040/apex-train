---
name: project-ext5-route
description: 山形の5駅（YMULTI_ROUTE=ext5・11/20〜12/05）の路線切り替え・評価用CSV・DQN のテスト75本・本番の報酬NN と実行コマンド
metadata:
  type: project
---

# 山形の5駅（YMULTI_ROUTE=ext5）

> 2026-12-18 に旧 CLAUDE.md（145〜169行・193〜212行）から本文をそのまま移した記録。日付の無い「今」「本番」は移した時点ではなく、その段落が書かれた日の状態。

### 山形の5駅（`YMULTI_ROUTE=ext5`・2026-11-20〜）
本体の山形のモジュールに路線の切り替えを入れた。**指定しなければ今の2区間（base）のままで、観測・報酬・報酬NN の値・特徴量・プロンプトは1つも変わらない**
（テスト18本・学習データ3,045行・プロンプト180件で直す前と比べて確かめた。v25 で足した規則の文と、急な下りの合成の2行の特徴量だけが違う）。
- `config_ymulti` — `ROUTE`（環境変数 `YMULTI_ROUTE`。base／ext5）・`STATION_INDICES`・`RUNNING_TIMES`（ext5 は 180・130・240・80秒）・路線ごとのフォルダ
  （`standard_curve_ymulti_ext5/`・`input/f_train_ymulti_ext5/`・`headway_table_ymulti_ext5/`・`stop_forecast_cache_ext5/`・`data_ymulti_ext5/`・
  `評価用csv_Yamagata_ext5/`・`評価済ログ_Yamagata_ext5/`・`train_reward_csv_direct_Yamagata_ext5/`。報酬NN の既定は `reward_nn_ext5_ymulti/`＝本番の名前を読み書きしない）・
  `BASE_RUNNING_TIMES`（古い行を路線によらず同じに計算する）・`HORIZON_STATIONS`・`horizon_station()`・v25 の `STEEP_DOWN_*`
- **残りの駅数・距離・時間は「2駅先まで（終着が近ければ終着まで）」**: 環境の生の状態に `horizon_stations`・`horizon_remaining_distance`・`horizon_remaining_time`・
  `next_arrival_remaining`（次駅の定刻までの残り・切らない値）を足し、報酬NN の特徴量と DQN の観測39・40はこちらを使う（今の2区間では2駅先＝終着なので同じ値。
  今の報酬NN と DQN の重みをそのまま使える）。プロンプトは終着まで2駅より多く残るときだけ「2駅先まで」と書く
- 標準運転曲線の区間0〜2・間隔の標準表の区間0・1は今の表と同じ（区間0・1の間隔の表は5駅で作ると最大20秒ずれた〔先行が蚕桑で早発しない分〕ので、今の表を写した。
  作った表は `headway_table_ymulti_ext5/作った区間0・1/`）。5駅の先行の走行表は**各駅をダイヤの発車時刻より前に出ない**（`generate_forward_train_ymulti._with_holds`）
- `generate_eval_csv_ext5_ymulti.py` — 5駅の評価用CSV（今の学習データから遠い状態を選ぶ。`coverage_ymulti_ext5/` に候補と学習データの特徴量の控え）。
  11/20: 候補82,888状態・範囲の外は区間0 5%・区間1 37%・区間2 69%・区間3 59%・蚕桑の停車91%・鮎貝の停車100%。選んだ1,039状態で2,713行（試し121行。80秒の版。78秒の版は `_78秒の版` で残した）。11/20 14:00 から本評価（並列3）
- **DQN のテストと学習の場面（11/20 夕方）**: ext5 のテストは75本（`apex_ymulti.build_test_cases_ext5`。0〜41 は今の42本と同じ種類・同じ順、42〜74 は鮎貝・四季の郷の
  突発的な遅延・指令・指令の時間のずれ。1回約8分）。学習の場面（`sample_scenario`）は今と同じ割合で、突発的な遅延・指令の当該駅・先行の団子の停車を全駅で引く
  （今の2区間は乱数の引き方まで同じ）。発車を規則どおりにする開始は中間駅すべて。5駅の先行の走行表は**ダイヤ待ちなし**（環境は30秒を超えた停車を先行の遅延とみなすため。
  ダイヤ待ちの表は `input/f_train_ymulti_ext5_早発しない版/`）。学習の入口は **`apex_ext5_ymulti.py`**（今の2区間の 23,000 から・学習率を1000サイクルで立ち上げ・
  テスト200サイクルごと・報酬NN は `reward_nn_ext5_ymulti/`・出力 `data_ymulti_ext5/`）。今の2区間の重みのまま75本を回すと到着73本・失敗2（鮎貝の指令で停滞）・
  通常運転で四季の郷に22秒遅れ（`data_ymulti_ext5/テストの確かめ_20261117105142_split_23000/`）。矛盾の判定（`label_checks_ymulti`）に v25 のノコギリ運転の除外を足した
- 直す前の控えは `*_backup_20261120_before_ext5.py`（config・environment・reward_features・rule_reward・prompt・headway_table・stop_forecast・generate_forward_train・
  standard_curve・compare_gate_composition・check_reward_sanity）と `prompt_versions_ymulti_backup_20261120_before_v25.py`。作業のスクリプトは `logs/ext5_20261120/`
- **2026-12-05（利用者の判断「A」）: 5駅の本番の報酬NN（`reward_nn_ext5_ymulti/`）は v30 の種3**（前の本番 v29 種42 は `reward_nn_ext5_ymulti_20261205_v29種42_v30の前/`。
  日中の「続ける」126/138 は分かっている穴・直すなら v30b。`docs_マルチエージェント_設計.md` §18.27・§18.28）。同日 05:37 から M2 `data_ma_ymulti_ext5/20261205053722_split`
  （75次元・日中3割・`--dwell-to-depart 90`・`--max-cycles 10000`。起動は `logs/ma_20261205_v30/launch.sh`）

```bash
# 5駅の表を作る（CPU）
YMULTI_ROUTE=ext5 uv run python standard_curve_ymulti.py                       # 標準運転曲線（4区間）
YMULTI_ROUTE=ext5 uv run python generate_forward_train_ymulti.py --jobs 16      # 先行の走行表（白兎・蚕桑とも30秒・各駅で早発しない）
YMULTI_ROUTE=ext5 uv run python generate_forward_train_ymulti.py --slow --jobs 16
YMULTI_ROUTE=ext5 uv run python headway_table_ymulti.py                        # 間隔の標準表（区間0・1は今の表を写す）
# 評価用CSV と LLM の評価（評価ランナーも YMULTI_ROUTE=ext5 で動かす）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_ext5_ymulti.py --plan
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_ext5_ymulti.py --reuse-candidates
YMULTI_ROUTE=ext5 uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_ext5 --out-dir 評価済ログ_Yamagata_ext5 --dry-run
YMULTI_ROUTE=ext5 uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_ext5 --out-dir 評価済ログ_Yamagata_ext5 --limit 121 --workers 3   # 試し評価だけ
YMULTI_ROUTE=ext5 uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_ext5 --out-dir 評価済ログ_Yamagata_ext5 --resume --workers 3     # 残り
# DQN（5駅の報酬NN を reward_nn_ext5_ymulti/ に学んでから。GPU）
uv run python apex_ext5_ymulti.py --dry-run                 # 設定・テストケース・重みの確かめだけ
uv run python apex_ext5_ymulti.py                           # 今の2区間の 23,000 から延長（テスト200サイクルごと）
# 5駅のテスト75本を、ある重みのまま回す（CPU・約8分）
YMULTI_ROUTE=ext5 YMULTI_REWARD_NN_DIR=reward_nn_v24_ymulti_seed42 CUDA_VISIBLE_DEVICES="" uv run python logs/ext5_20261120/run_tests_ext5.py data_ymulti/20261117105142_split 23000
```
