---
name: reference-commands-ymulti
description: 実行コマンド: 山形版（データ生成・LLM 評価・報酬NN・v16〜v24 の写し・分析・DQN・後処理）
metadata:
  type: reference
---

# 実行コマンド（山形版 *_ymulti）

> 2026-12-18 に旧 CLAUDE.md（1452〜1775行）から本文をそのまま移した記録。日付の無い「今」「本番」は移した時点ではなく、その段落が書かれた日の状態。

# 複数駅間版・山形（羽前成田→白兎→蚕桑・3ノッチ）※実行順に並べてある
# --- 確認用（引数なし・出力を眺めるだけ） ---
uv run python config_ymulti.py                                # 区間・ダイヤ・停車・指令交信の設定一覧
uv run python brake_curve_ymulti.py                           # 制動距離（逆積分 vs 一定勾配近似）
uv run python required_speed_ymulti.py                        # 目標速度・惰行到達可能性・CBTC現示の一覧
uv run python reward_features_ymulti.py                       # 状態特徴量（101次元）とCSV列の一覧
uv run python prompt_ymulti.py                                # LLM評価プロンプトの実物を表示
# --- ① データ生成（この順で依存する） ---
uv run python standard_curve_ymulti.py                        # 標準運転曲線とv_std表 → standard_curve_ymulti/
uv run python generate_forward_train_ymulti.py --jobs 6       # 先行列車338種 → input/f_train_ymulti/
uv run python generate_eval_csv_ymulti.py --rows 5500         # LLM評価用CSV → 評価用csv_Yamagata/
# --- ② LLM評価（.env に LLM_API_URL / LLM_API_KEY が必要） ---
uv run python evaluate_csv_with_llm_ymulti.py --dry-run       # APIを呼ばずプロンプトを全行検証
uv run python bench_llm_workers_ymulti.py                     # 最適な並列数を実測（1/2/4/8並列を比較）
uv run python evaluate_csv_with_llm_ymulti.py --workers 4     # 本番実行（--workers で並列数を指定）
uv run python evaluate_csv_with_llm_ymulti.py --resume        # 中断した続きから
# --- ③ 報酬NNの蒸留学習 ---
uv run python refresh_train_data_ymulti.py                    # 学習データ置き場を作り直す（**手でコピーしない**。2026-10-16 に手で置いたファイルとスナップショットで1,769行が二重になった）
uv run python convert_legacy_dataset_ymulti.py                # 既存データ(羽前成田→白兎)をymultiスキーマへ変換
uv run python convert_legacy_dataset_ymulti.py --check-labels 16   # 旧ラベルと新プロンプトの差を実測
uv run python quarantine_contradictions_ymulti.py --dry-run   # 矛盾ラベルの件数を数える
uv run python quarantine_contradictions_ymulti.py             # 矛盾ラベルを退避（元データは自動バックアップ）
uv run python generate_eval_csv_visited_ymulti.py --run data_ymulti/<run> --plan   # DQNが訪れた範囲外の状態（件数だけ）
uv run python generate_eval_csv_visited_ymulti.py --run data_ymulti/<run>          # → 評価用csv_Yamagata_visited/
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_visited \
    --out-dir 評価済ログ_Yamagata_visited --workers 1 --resume --verbose          # 修正後のプロンプトで評価
uv run python generate_eval_csv_outdated_ymulti.py --plan    # 後の修正で基準が変わった評価済みの行（件数だけ）
uv run python generate_eval_csv_standard_ymulti.py           # 標準運転の前後の巡航の状態（3ノッチの組）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_reeval_hold \
    --out-dir 評価済ログ_Yamagata_reeval_hold --workers 1 --resume --verbose      # 評価し直し（v5）
uv run python evaluate_csv_with_llm_ymulti.py --out-dir 評価済ログ_Yamagata_v5 \
    --skip-done-in 評価済ログ_Yamagata --workers 1 --resume --verbose             # 汎用CSVの続き（v5）
uv run python generate_eval_csv_reeval_ymulti.py --plan      # 過去の世代の状態を評価し直す（件数だけ）
uv run python generate_eval_csv_reeval_ymulti.py             # → 評価用csv_Yamagata_reeval/ と _reeval_hold/
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_reeval \
    --out-dir 評価済ログ_Yamagata_reeval --workers 1 --resume --verbose
uv run python replay_states_ymulti.py                        # 評価済みの行を直した環境で作り直し、切り替えの瞬間を見分ける
uv run python refresh_train_data_ymulti.py                    # 評価済みラベルから学習データを作り直す（世代・矛盾・記録のずれ）
uv run python generate_eval_csv_outdated_ymulti.py            # v6で評価し直す行 → 評価用csv_Yamagata_v6_reeval/（＋対比較 _v6_paired/）
uv run python generate_eval_csv_coverage_ymulti.py --plan     # 網羅性の調査（区分ごとの範囲外の数）
uv run python generate_eval_csv_coverage_ymulti.py            # → 評価用csv_Yamagata_v6_gap/（5000行以下）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v6_paired \
    --out-dir 評価済ログ_Yamagata_v6_paired --workers 1 --resume --verbose       # まず対比較（2時間）
uv run python compare_paired_v6_ymulti.py                     # 対比較の集計（元のラベルとの差を σ=0.117 と比べる）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v6_reeval \
    --out-dir 評価済ログ_Yamagata_v6_reeval --workers 1 --resume --verbose       # 評価し直し（v6）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v6_gap \
    --out-dir 評価済ログ_Yamagata_v6_gap --workers 1 --resume --verbose          # 網羅性（v6）
uv run python generate_eval_csv_outdated_ymulti.py --paired 0                # v7で評価し直す行 → 評価用csv_Yamagata_v7_reeval/
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v7_reeval \
    --out-dir 評価済ログ_Yamagata_v7_reeval --workers 2 --resume --verbose       # 評価し直し（v7）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v6_gap \
    --out-dir 評価済ログ_Yamagata_v7_gap --skip-done-in 評価済ログ_Yamagata_v6_gap --workers 2 --resume --verbose   # 網羅性の残り（v7）
uv run python prompt_knowledge_ymulti.py                      # 知識の変種 K0〜K3 の長さの一覧
uv run python prompt_knowledge_ymulti.py --dump docs/プロンプト知識_レビュー_20261016 \
    --states docs/プロンプト知識_レビュー_20261016/代表状態.csv              # レビュー用の書き出し
uv run python evaluate_csv_with_llm_ymulti.py --prompt-variant K1 --in-dir <入力> \
    --out-dir 評価済ログ_Yamagata_knowledge_K1 --workers 2 --resume --verbose    # 変種で評価（学習には入れない）
uv run python generate_eval_csv_knowledge_ymulti.py          # 知識の変種の試験の状態（100状態286行）→ 評価用csv_Yamagata_knowledge/
uv run python run_knowledge_experiment_ymulti.py            # K0〜K3 を同時に1並列ずつ評価（--after-pid <PID> で今の評価のあとに）
uv run python compare_knowledge_variants_ymulti.py          # 試験の結果を比べる（途中でも評価済みの行だけで集計）
uv run python generate_eval_csv_coverage3_ymulti.py --plan   # 駅停車中800行・走行中800行の網羅性（区分の表と件数だけ）
uv run python generate_eval_csv_coverage3_ymulti.py          # → 評価用csv_Yamagata_v7_coverage3/（--reuse-candidates で候補を使い回す）
uv run python generate_eval_csv_trains_ymulti.py --plan      # 先行・後続を厚くした評価用CSV（区分の表と件数だけ）
uv run python generate_eval_csv_trains_ymulti.py --rows 1760 # → 評価用csv_Yamagata_v7_trains/（禁止された行動を除いて約1,500行）
nohup setsid uv run python -u chain_eval_ymulti.py --after-pid <今の評価のPID> --prev-in <今の入力> --prev-out <今の出力先> \
    --next-in 評価用csv_Yamagata_v7_trains --next-out 評価済ログ_Yamagata_v7_trains > /dev/null 2>&1 < /dev/null &   # 今の評価のあとに次を始める
uv run python generate_eval_csv_v8_ymulti.py --plan          # v8 の局面（先行の発車後・早着）の候補の数と配り方だけ
uv run python generate_eval_csv_v8_ymulti.py                 # → 評価用csv_Yamagata_v8_check/・_v8_restart/・_v8_early/（--reuse-candidates）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v8_check \
    --out-dir 評価済ログ_Yamagata_v8_check --workers 2 --resume --verbose       # v8 の確認（学習には入れない）
uv run python compare_v8_check_ymulti.py                     # 確認の集計（局面ごとに LLM と v8 のルール報酬を比べる）
uv run python generate_eval_csv_outdated_ymulti.py --paired 0   # v8 で評価し直す行 → 評価用csv_Yamagata_v8_reeval/（04 は 保留/ へ移す）
uv run python generate_eval_csv_sanity_gap_ymulti.py --stop-mode rough --out-dir 評価用csv_Yamagata_v8_sanity --rows 300   # 健全性チェックの取り違え（--plan で区間だけ）
uv run python generate_eval_csv_recovery_ymulti.py --plan     # 遅延回復の局面の評価用CSV（区分と件数だけ）
uv run python generate_eval_csv_recovery_ymulti.py            # → 評価用csv_Yamagata_v9_recovery/（既定350行）
uv run python generate_eval_csv_v11_ymulti.py --plan          # v11 の評価用データ（候補の数と配り方だけ。候補は控えに残る）
uv run python generate_eval_csv_v11_ymulti.py --reuse-candidates   # → 評価用csv_Yamagata_v11/（01 指令の待ちと発車直後・02 v11 の新しい状態・03 まだ解決できていない局面・04 基準変更の残り）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v11 \
    --out-dir 評価済ログ_Yamagata_v11 --workers 2 --resume --verbose            # v11 の評価（04 は時間があれば）
uv run python generate_eval_csv_v12_ymulti.py --plan          # v12 の評価用データ（失敗で終わる操作・後続がいるときの遅延回復・基準変更。候補の数だけ）
uv run python generate_eval_csv_v12_ymulti.py                 # → 評価用csv_Yamagata_v12/（01〜03・約650行）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v12 \
    --out-dir 評価済ログ_Yamagata_v12 --workers 2 --resume --verbose            # v12 の評価
uv run python generate_forward_train_ymulti.py --slow        # 先行の団子のパターン（V1 で惰行・V2 前後で走る8種）→ input/f_train_ymulti/slow*.csv
uv run python generate_eval_csv_slowfwd_ymulti.py --plan      # 先行の団子の評価用CSV（候補の数と区分だけ）
uv run python generate_eval_csv_slowfwd_ymulti.py --reuse-candidates   # → 評価用csv_Yamagata_v12/00_先行の団子.csv（v12 とまとめて評価する）
uv run python check_slowfwd_labels_ymulti.py --show 20     # 先行の団子の評価済みラベルを規則と照らし合わせる（評価の途中でも）
uv run python generate_eval_csv_v13_ymulti.py --plan          # v13 の評価用データ（先行の停車延長後の再加速。候補の数と区分だけ。候補は控えに残る）
uv run python generate_eval_csv_v13_ymulti.py --reuse-candidates   # → 評価用csv_Yamagata_v13/（01 基準変更 644行・02 新しい状態 388行）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v13 \
    --out-dir 評価済ログ_Yamagata_v13 --workers 2 --resume --verbose            # v13 の評価（SOURCES に v13 で登録済み）
uv run python generate_eval_csv_v14_ymulti.py --plan          # v14 の評価用データ（駅手前を這う・指令の先行発車後の待ち・巡航の速すぎ。候補の数と区分だけ）
uv run python generate_eval_csv_v14_ymulti.py --reuse-candidates   # → 評価用csv_Yamagata_v14/（01 基準変更 83・02 300・03 160・04 149 行）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v14 \
    --out-dir 評価済ログ_Yamagata_v14 --workers 2 --resume --verbose            # v14 の評価（SOURCES に v14 で登録済み）
uv run python generate_eval_csv_v14b_ymulti.py --plan         # 健全性チェックの穴（発車直後の加速・先行の停車延長で這う）。候補の数と区分だけ（GPU は使わない）
uv run python generate_eval_csv_v14b_ymulti.py --reuse-candidates   # → 評価用csv_Yamagata_v14b/（01 315・02 259 行）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v14b \
    --out-dir 評価済ログ_Yamagata_v14b --workers 2 --resume --verbose           # 評価（v15 のプロンプトで。SOURCES に v15 で登録済み）
uv run python generate_eval_csv_v15_ymulti.py --plan          # v15 の評価用データ（前詰まりの加速の目安。候補の数と区分だけ。GPU は使わない）
uv run python generate_eval_csv_v15_ymulti.py --reuse-candidates   # → 評価用csv_Yamagata_v15/（01 基準変更 310・02 前詰まりの加速 330 行）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v15 \
    --out-dir 評価済ログ_Yamagata_v15 --workers 2 --resume --verbose            # v15 の評価（SOURCES に v15 で登録済み）
uv run python apex_ymulti_split.py --stop-mode rough --target-sync 10   # 次の学習（ターゲットネットを10サイクルごとに同期。定時・列車なしのシナリオ10%）
uv run python stop_forecast_ymulti.py                      # 駅間停車の見込み（先行の団子のテストで所定・最大・追加20秒を表示）
uv run python slowfwd_experiment_ymulti.py policies        # 走り方の比較（98シナリオ・8並列・約25分。→ slowfwd_experiment_ymulti/）
uv run python slowfwd_experiment_ymulti.py make-rows       # 変種を比べる評価用の行 → 評価用csv_Yamagata_slowfwd_試験/
uv run python slowfwd_experiment_ymulti.py run --variant D3 --workers 1 --verbose   # 変種で評価（→ 評価済ログ_Yamagata_slowfwd_試験_D3/・学習には入れない）
uv run python slowfwd_experiment_ymulti.py compare         # 変種の比較
uv run python slowfwd_experiment_ymulti.py spacing         # 先行が発車したあとの加速と後続列車（25シナリオ・8並列）
uv run python slowfwd_experiment_ymulti.py spacing --set approach   # 駅接近時に加速しない目安（利用者の案）の比較
uv run python slowfwd_experiment_ymulti.py make-rows-approach       # 先行が発車したあと駅に近づく状態の評価用の行 → 評価用csv_Yamagata_slowfwd_試験2/
# --- v16（作業用の写し v16_staging/ から動かす。作業フォルダは本体のまま。設計メモ §10.72）---
uv run python v16_staging/generate_eval_csv_v16_ymulti.py --plan              # v16 の評価用CSV（候補の数と配り方だけ。候補は coverage_ymulti/candidates_v16.pkl）
uv run python v16_staging/generate_eval_csv_v16_ymulti.py --reuse-candidates  # → 評価用csv_Yamagata_v16/（01 駅接近と再加速・02 新しい状態・03 団子運転の帯・04 モードの判定とそのほか）
uv run python v16_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v16 \
    --out-dir 評価済ログ_Yamagata_v16 --workers 3 --resume --verbose          # v16 の評価（写しの v16 のプロンプトで）
uv run python v16_staging/generate_eval_csv_v17_ymulti.py --plan              # v17 の評価用CSV（候補の数と配り方だけ。候補は coverage_ymulti/candidates_v17.pkl）
uv run python v16_staging/generate_eval_csv_v17_ymulti.py --reuse-candidates  # → 評価用csv_Yamagata_v17/（01 帯と観測した遅延の新しい状態・02 基準変更・03 v16 の帯の矛盾したラベル）
uv run python v16_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v17 \
    --out-dir 評価済ログ_Yamagata_v17 --workers 3 --resume --verbose          # v17 の評価（写しの v17 のプロンプトで）
uv run python generate_eval_csv_v17b_ymulti.py --plan              # 報酬NN の穴（遅延回復の局面・帯の中の脚・速すぎほか）の候補の数と配り方だけ（GPU は使わない・約12分）
uv run python generate_eval_csv_v17b_ymulti.py --reuse-candidates  # → 評価用csv_Yamagata_v17b/（01 331・02 306・03 236 行）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v17b \
    --out-dir 評価済ログ_Yamagata_v17b --workers 3 --resume --verbose        # 評価（v17 のプロンプトのまま。11/04 から v18 の評価用データに含めたので使わない）
# --- v18（作業用の写し v18_staging/ から動かす。作業フォルダは本体のまま。設計メモ §10.78）---
uv run python v18_staging/generate_eval_csv_v18_ymulti.py --plan              # v18 の評価用CSV（件数と配り方だけ。候補は coverage_ymulti/candidates_v18.pkl）
uv run python v18_staging/generate_eval_csv_v18_ymulti.py --reuse-candidates  # → 評価用csv_Yamagata_v18/（01 基準変更・02〜04 v17b・05 案2・06 後ろ詰まり）
uv run python v18_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v18 \
    --out-dir 評価済ログ_Yamagata_v18 --workers 3 --resume --verbose          # v18 の評価（写しの v18 のプロンプトで・約20時間）
uv run python v18_staging/check_reward_sanity_ymulti.py --reward rule --stop-mode rough   # 写しの v18 のルール報酬の健全性チェック
# --- v19（作業用の写し v19_staging/ から動かす。作業フォルダは本体のまま。設計メモ §10.80）---
uv run python v19_staging/check_reward_sanity_ymulti.py --reward rule --stop-mode rough   # 写しの v19 のルール報酬の健全性チェック（【v19】早めに惰行して遅れる走りの比べを含む）
uv run python v19_staging/generate_eval_csv_v19_ymulti.py --plan --skip-01           # v19 の評価用CSV（02 の候補の数と配り方だけ。候補は coverage_ymulti/candidates_v19.pkl）
uv run python v19_staging/generate_eval_csv_v19_ymulti.py --reuse-candidates          # → 評価用csv_Yamagata_v19/（01 基準変更・02 定刻に遅れそうな惰行・03 二重の直しで外れた行。学習データ置き場を作り直してから）
YMULTI_REWARD_NN_DIR=reward_nn_v19_ymulti_seed1 uv run python v19_staging/train_reward_network_ymulti.py --seed 1   # v19 の報酬NN を本番とは別のフォルダへ（写しの既定は reward_nn_v19_ymulti・種42）
YMULTI_REWARD_NN_DIR=reward_nn_v19_ymulti_seed1 uv run python v19_staging/check_reward_sanity_ymulti.py --stop-mode rough   # そのフォルダの報酬NN で健全性チェック
bash "logs/v19を本体へ_20261105/merge_v19.sh"                    # 本体へ写す前の確かめ（--apply で写す・既定は種1の報酬NN・DQN が動いていたら止まる。11/05 14:16 に実施済み・控えがあるのでもう一度は動かない）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261103004057_split/分析_20261105_先行遅延なし/return_compare.py --run data_ymulti/<run> \
    --cycles <cycle> --old-nn . --out <出力.csv>                  # DQN の収益が今の報酬NN で規則どおり（ルール貪欲）に届いているか（低ければ Q の誤り・§10.81）
uv run python v19_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v19 \
    --out-dir 評価済ログ_Yamagata_v19 --workers 3 --resume --verbose          # v19 の評価（写しの v19 のプロンプトで）
# --- v20（作業用の写し v20_staging/ から動かす。作業フォルダは本体のまま。設計メモ §10.83）---
uv run python v20_staging/check_reward_sanity_ymulti.py --reward rule --stop-mode rough   # 写しの v20 のルール報酬の健全性チェック
bash "logs/v20を本体へ_20261106/merge_v20.sh"                    # v20 を本体へ写す前の確かめ（--apply で写す。11/06 に実施済み・控えがあるのでもう一度は動かない）
YMULTI_REWARD_NN_DIR=reward_nn_v20_ymulti_seed1 CUDA_VISIBLE_DEVICES="" uv run python train_reward_network_ymulti.py --seed 1   # 報酬NN を別のフォルダへ（11/06 は種42・1・2 を並べて学習）
YMULTI_REWARD_NN_DIR=reward_nn_v20_ymulti_seed1 CUDA_VISIBLE_DEVICES="" uv run python check_reward_sanity_ymulti.py --stop-mode rough   # そのフォルダの報酬NN で健全性チェック
uv run python v20_staging/generate_eval_csv_v20_ymulti.py --plan --skip-01           # v20 の評価用CSV（候補の数と配り方だけ・約10分。候補は coverage_ymulti/candidates_v20.pkl）
uv run python v20_staging/generate_eval_csv_v20_ymulti.py --reuse-candidates          # → 評価用csv_Yamagata_v20/（01 案C・02 案A・03 案B・04 基準変更）
uv run python v20_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20 \
    --out-dir 評価済ログ_Yamagata_v20 --workers 3 --resume --verbose          # v20 の評価（写しの v20 のプロンプトで・約12〜18時間）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20b_ymulti.py --plan              # 報酬NN の穴（局面×ノッチで LLM が規則どおりなのに報酬NN が外れる状態）の表と件数だけ（並列10で約5分・候補は coverage_ymulti/candidates_v20b.pkl）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20b_ymulti.py --reuse-candidates  # → 評価用csv_Yamagata_v20b/（01 270・02 297・03 59・04 441 行）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20b \
    --out-dir 評価済ログ_Yamagata_v20b --workers 3 --resume --verbose          # 評価（v20 のプロンプトのまま・約11時間・学習中の DQN と並べて回せる）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20c_ymulti.py --plan              # 報酬NN の穴その2（古い世代のラベルの評価し直し・帯・出発直後ほか）の表と件数だけ（並列8で約17分・候補は coverage_ymulti/candidates_v20c.pkl）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20c_ymulti.py --reuse-candidates  # → 評価用csv_Yamagata_v20c/（01 191・02 450・03 300・04 600・05 507 行。01・04 は鍵の一致を確かめる）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20c \
    --out-dir 評価済ログ_Yamagata_v20c --workers 3 --resume --verbose          # 評価（v20 のプロンプトのまま・約19時間・11/08 22:08 開始）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261106115032_split/分析_20261107/スクリプト/trace.py <cycle> <case> [区間] [開始km] [終了km]   # 1テストの歩ごとの 許されるノッチ・3ノッチの報酬NN と規則・Q・局面
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261106115032_split/分析_20261107/スクリプト/branch.py <cycle,...> dep|mid   # ノコギリが報酬の穴か Q の誤りか（同じ状態から終点までの割引収益）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261106115032_split/分析_20261107/スクリプト/insample.py . reward_nn_v20r_ymulti_seed1   # 学習データの行で報酬NN が LLM を覚えているか（局面 × ノッチ）
YMULTI_REWARD_NN_DIR=reward_nn_v20r_ymulti_seed1 CUDA_VISIBLE_DEVICES="" uv run python train_reward_network_ymulti.py --seed 1   # 特徴量つきの報酬NN を別のフォルダへ（11/07 は種42・1・2）
bash logs/v20b_20261108/train_and_check.sh                      # 種42・1・2 の学習 → 健全性チェックと発車のためらいの確かめ（11/08。本番には置かない・CPU）
YMULTI_REWARD_NN_DIR=reward_nn_v20b_ymulti_seed1 CUDA_VISIBLE_DEVICES="" uv run python data_ymulti/20261106115032_split/分析_20261108_報酬NNの確認/スクリプト/hesitation.py run 36100 v20b_seed1 dep   # 発車をためらう方が報酬NN で得か（summary で並べる）
YMULTI_REWARD_NN_DIR=reward_nn_v20b_ymulti_seed1 CUDA_VISIBLE_DEVICES="" uv run python data_ymulti/20261106115032_split/分析_20261108_報酬NNの確認/スクリプト/decomp2.py 36100 "10:0,19:1" v20b_seed1   # その得を局面ごとに分解
bash logs/v20c_20261109/train_and_check.sh                      # v20c: 種42・1・2 の学習 → 健全性チェック・発車のためらい・区間途中の制動の枝（11/09。本番には置かない・CPU。発車のためらいと当てはまりは check2.sh で回し直した）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261108212916_split/分析_20261109/スクリプト/scan.py data_ymulti/<run> <名前>   # 全サイクル × 42ケースの区間途中の制動・Q の過大
NNS=".,reward_nn_v20_ymulti_seed1" CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261108212916_split/分析_20261109/スクリプト/branch3.py 25300 all <名前>   # 区間途中の制動の点から 1歩変えて DQN の方策／規則で続けた収益（KIND=dep で発車）。報酬の穴か Q の誤りか
NNS="." CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261108212916_split/分析_20261109/スクリプト/bench3.py 25300 <名前>   # テストの最初から DQN の記録・規則の1歩貪欲・報酬NN の1歩貪欲・標準運転の収益
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261108212916_split/分析_20261109_報酬NNの穴/スクリプト/fit.py   # 学習データを学習のときと同じ分け方で分け、局面 × ノッチごとに 報酬NN と LLM の差（学習の行・テストの行）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20d_ymulti.py --plan              # 報酬NN の穴その3（テストケースごと・局面ごと・古い世代のラベル）の表と件数だけ（並列8で約18分・候補は coverage_ymulti/candidates_v20d.pkl）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20d_ymulti.py --reuse-candidates  # → 評価用csv_Yamagata_v20d/（01 705・02 604・03 400 行）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20d \
    --out-dir 評価済ログ_Yamagata_v20d --workers 3 --resume --verbose          # 評価（v20 のプロンプトのまま・約17時間・11/10 00:04 開始）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261109233131_split/分析_20261110/スクリプト/probe_states.py --run 20261109233131_split   # 学習中の見張り: テスト0 の決まった状態（出発・加速の途中・加速の終わり）での Q の差（S3・S4 が2を超えたら抜け出した合図）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python data_ymulti/20261109233131_split/分析_20261110/スクリプト/probe_states.py            # 8回の学習 × 全サイクルの Q の差（→ probe_states.pkl）
nice -n 19 uv run python data_ymulti/20261109233131_split/分析_20261110/スクリプト/dep_t0.py                # 8回の学習のテスト0 の発車のためらいと加速の終わりの制動
CUDA_VISIBLE_DEVICES="" NPROC=8 nice -n 19 uv run python data_ymulti/20261109233131_split/分析_20261110/スクリプト/nn_diff.py data_ymulti/<run> <cycle,...> 3   # 報酬NN どうしの違い（種・特徴量・データ）→ nn_diff_sum.py で集計
uv run python apex_ymulti_split.py --stop-mode rough                  # 11/10 夜から 規則どおりの走りの経験を混ぜる（--demo-prob 0.2）・走行中も3ステップ（--run-nstep 3）が既定
uv run python apex_ymulti_split.py --stop-mode rough --demo-prob 0 --run-nstep 1   # 11/10 までと同じ学習（11/12 からは下の3つも 0 に）
uv run python apex_ymulti_split.py --stop-mode rough                  # 11/12 夜から 案A（--trains-ontime-prob 0.5）・D1（--pre-start-weight 1）・D2（--long-depart-weight 1）も既定
uv run python apex_ymulti_split.py --stop-mode rough --trains-ontime-prob 0 --pre-start-weight 0 --long-depart-weight 0   # 11/12 までと同じ学習（案1 まで）
uv run python apex_ymulti_split.py --resume data_ymulti/<run>          # 止まった学習を最後の重みから同じ設定で続ける（--resume-cycle <サイクル>・--resume-warmup 200）
# --- 学習中の DQN の分析（11/15・設計メモ §10.110。読むだけ・CPU）---
S=data_ymulti/20261114220352_split/分析_20261115/スクリプト
CUDA_VISIBLE_DEVICES="" NPROC=10 nice -n 19 uv run python $S/fwd_react.py 21100,21200 fwd 名前   # 先行の発車への反応（各歩の3ノッチの規則・報酬NN・Q。RUN で前の学習も）
nice -n 19 uv run python $S/fwd_sum.py 名前 && nice -n 19 uv run python $S/fig_react.py 名前      # 集計と図（先行の発車の瞬間の判断）
CUDA_VISIBLE_DEVICES="" NPROC=10 nice -n 19 uv run python $S/overlap_react.py 21100,21200 名前    # 駅間停車防止と遅延回復が重なる局面でどちらに沿うか
nice -n 19 uv run python $S/dep_react.py data_ymulti/<run> 名前 15000                                 # 駅で待って発車する判断（先行の発車との差）
nice -n 19 uv run python $S/short_where.py data_ymulti/<run> 名前 0 30000                            # 5秒未満のノッチ操作の場所
RUN=data_ymulti/<run> CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python $S/branch5.py <cycle> <ケース> <時刻,...>   # 1歩目を変えて DQN／規則で続けた収益（報酬の穴か Q の誤りか）
CUDA_VISIBLE_DEVICES="" NPROC=10 nice -n 19 uv run python $S/prompt_check.py <cycle,...> 名前   # テスト42本を DQN（記録）・規則貪欲・NN貪欲・標準運転で走らせ、崩れの数と割引収益（報酬NN・規則）を比べる（11/15・§10.111）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python $S/collapse_values.py 名前                   # fwd_react の結果で、崩れの歩を規則・報酬NN が最良としたか（→ ../崩れの歩の規則と報酬NN_名前.csv）
CUDA_VISIBLE_DEVICES="" NPROC=10 nice -n 19 uv run python $S/decomp_check.py <ケース,...> <cycle,...> 名前   # 規則と報酬NN の採点の差を局面ごとに
nice -n 19 uv run python $S/dispatch_sense.py logs 名前 15000                                 # 指令の待ちの発車（Δ・先に出た時刻・Q の推移）
CUDA_VISIBLE_DEVICES="" NPROC=10 nice -n 19 uv run python $S/dispatch_sense.py live 名前 <cycle,...>   # 先行の停車を指令の時間 −120〜+170秒に変えて DQN で走らせる（OFFS・FAMS で選ぶ）
CUDA_VISIBLE_DEVICES="" LOGS=名前 NPROC=10 nice -n 19 uv run python $S/dispatch_sense.py branch 名前2 19000 29,33,37,38,40,41 8   # 先に出た点から 待つ→DQN／今発車 の収益
# --- 報酬NN の穴 v22b・指令の待ち v23（11/15 夜・設計メモ §10.112）---
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v22b_ymulti.py --plan                # 報酬NN の穴（本番 v22 種3 で判定・今の学習の8サイクル）の表と件数だけ（候補は coverage_ymulti/candidates_v22b.pkl）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v22b_ymulti.py --reuse-candidates    # → 評価用csv_Yamagata_v22b/（01・02。先にこちらを書く）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v22b_top45_ymulti.py --states 50     # → 評価用csv_Yamagata_v22b/00_上端45km超えの力行.csv
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v22b --out-dir 評価済ログ_Yamagata_v22b --workers 3 --resume --verbose   # 評価（v22 のプロンプト・11/15 22:54 開始）
NPROC=6 nice -n 19 uv run python logs/v23_20261115/rule_greedy_dispatch_v23.py                       # 写しの v23 の規則で指令の待ちを走らせる（種類 × 当該駅 × 先行の停車）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v23_staging/check_reward_sanity_ymulti.py --reward rule --stop-mode rough   # 写しの v23 のルール報酬の健全性チェック
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v23_staging/generate_eval_csv_v23_ymulti.py --reuse-candidates   # → 評価用csv_Yamagata_v23/（候補は coverage_ymulti/candidates_v23.pkl）
uv run python v23_staging/dispatch_judgment_ymulti.py --votes 3                                      # 指令の本文ごとに LLM が「待つ／出発してよい」を判断して控えに残す（--show で表示）
uv run python v23_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v23 --out-dir 評価済ログ_Yamagata_v23 --workers 2 --limit 48 --resume --verbose   # 試し48行（v23 のプロンプト）
uv run python logs/v23_20261115/check_v23_labels.py                                                   # LLM の「待つ／出発してよい」が指令の内容ごとにそろうか・規則との差
# --- v24（運転調整で出発したあとは団子運転の帯・写し v23_staging/ から動かす。設計メモ §10.113）---
CUDA_VISIBLE_DEVICES="" NPROC=12 nice -n 19 uv run python logs/v23b_20261116/compare_variants.py v23 V2 V4b   # 運転調整の走りの形を規則の1歩貪欲で比べる（"v23" は今の写し＝v24・V2/V4b は差し替え）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v23_staging/check_reward_sanity_ymulti.py --reward rule --stop-mode rough   # 写しの v24 のルール報酬の健全性チェック（【v24】を含む）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v23_staging/generate_eval_csv_v24_ymulti.py --reuse-candidates --n02 130     # → 評価用csv_Yamagata_v24/（00 試し・01 基準変更・02 帯）
uv run python v23_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v24 --out-dir 評価済ログ_Yamagata_v24 --workers 2 --resume --verbose   # v24 の評価（11/16 16:34 開始）
uv run python logs/v23b_20261116/check_v24_labels.py                                                  # 評価済みの行を v24 の規則と照らし合わせる（途中でも）
# --- v23＋v24 を本体へ写したあと（11/17・設計メモ §10.114。本体から動かす）---
bash logs/v24_20261117/refresh_train_and_check.sh                # 学習データ置き場の作り直し → 種42・1・2・3・4・5 の学習（reward_nn_v24_ymulti_seed<種>/）→ 健全性チェック・【v21】の比べ（CPU・約35分。SKIP_REFRESH=1 SEEDS="6 7" で種だけ足す）
CUDA_VISIBLE_DEVICES="" NNS=".,reward_nn_v24_ymulti_seed42" nice -n 19 uv run python logs/v24_20261117/fit_v24.py   # 新しい行（v22b・v23・v24）の当てはまり
YMULTI_REWARD_NN_DIR=reward_nn_v24_ymulti_seed42 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python logs/v24_20261117/decomp_v24.py 2 3   # 【v24】の比べを歩ごとに分解（報酬NN と規則・局面ごと）
bash logs/v24_20261117/install_seed.sh 42 && SEED_DIR=reward_nn_v24_ymulti_seed42 uv run python logs/v24_20261117/verify_install.py   # 種を本番の名前に置いて確かめる（DQN が動いていたら止まる）
# --- 学習中の DQN の分析（11/18・設計メモ §10.115。読むだけ・CPU。S=data_ymulti/20261117105142_split/分析_20261118/スクリプト）---
CUDA_VISIBLE_DEVICES="" NPROC=10 nice -n 19 uv run python $S/scan.py data_ymulti/<run> 今回 && nice -n 19 uv run python $S/trend4.py 15000 25900   # 推移と群ごと（運転調整・長い指令を分けた）
RUN=data_ymulti/<run> NPROC=10 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python $S/dispatch_sense.py logs 今回 15000      # 指令の待ちの発車（Δ・待たず・先に出たあと）
RUN=data_ymulti/<run> LOGS=今回 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python $S/dispatch_sense.py branch 先に出た 15000 23,27,29,33,37,40,41 6   # 先に出た点から 待つ→DQN／今発車 の収益
RUN=data_ymulti/<run> FAMS=door_st1 OFFS=180,240,300,360,420 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python $S/dispatch_sense.py live 上限超え_door_st1 <cycle,...>   # 先行の停車を学習の上限より長く
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python $S/overwait_branch.py 4,5,6,13,14,15,32 <cycle,...> 白兎の待ちすぎ    # 白兎の発車予定を過ぎて待つ判断の枝分かれ
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python $S/start_hesitate.py 0,4,13,32 <cycle,...> 今回                      # 羽前成田で発車をためらう損（報酬NN 2本・規則）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python $S/adjust_times.py <cycle,...>                                      # 運転調整（test30・31）の着発の時刻
# --- v22 を本体へ写したあと（11/14 夜・設計メモ §10.109。本体から動かす）---
uv run python "logs/v22を本体へ_20261114/merge_v22.py"                # 本体へ写す前の確かめ（--apply で写す。11/14 21:04 に実施済み・控えがあるのでもう一度は動かない）
bash logs/v22_20261114/refresh_train_and_check.sh               # 学習データ置き場の作り直し → 種42・1・2 の学習（reward_nn_v22_ymulti_seed<種>/）→ 健全性チェック・【v21】の比べ（CPU・本番には置かない）
bash logs/v22_20261114/more_seeds.sh                            # 種3〜6 を足して学習・確かめ（CPU・約12分）
CUDA_VISIBLE_DEVICES="" NNS="reward_nn_v22_ymulti_seed42,reward_nn_v22_ymulti_seed3" FIT_OUT=<出力先> nice -n 19 uv run python logs/v22_20261114/fit_v22.py   # v22 の行の当てはまり（学習の行／テストの行・局面 × ノッチ）
bash logs/v22_20261114/install_seed.sh 3                        # 種を本番の名前に置く（学習中の DQN があれば止まる・前の本番は direct_reward_ymulti_backup_<日時>/ と README.txt）
SEED_DIR=reward_nn_v22_ymulti_seed3 CUDA_VISIBLE_DEVICES="" uv run python logs/v22_20261114/verify_install.py   # 環境が使う報酬NN が種3 と同じか（差0）
# --- v22（作業用の写し v22_staging/ から動かす。作業フォルダは本体のまま。設計メモ §10.108）---
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python logs/v22_20261114/rule_greedy_v22.py --out logs/v22_20261114/ルール貪欲_v22b.csv   # 写しの v22 のルール貪欲（テスト42本・団子80本 × v22・帯を常に50km/h の版。約4分）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v22_staging/check_reward_sanity_ymulti.py --reward rule --stop-mode rough   # 写しの v22 のルール報酬の健全性チェック
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v22_staging/generate_eval_csv_v22_ymulti.py --plan              # v22 の評価用CSV（件数と区分だけ・約10分。候補は coverage_ymulti/candidates_v22.pkl）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v22_staging/generate_eval_csv_v22_ymulti.py --reuse-candidates  # → 評価用csv_Yamagata_v22/（00 試し・01 重なる局面・02 上端45km/h・03 駅の近くの惰行・04 基準変更）
uv run python v22_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v22 \
    --out-dir 評価済ログ_Yamagata_v22 --workers 3 --resume --verbose          # v22 の評価（写しの v22 のプロンプトで・11/14 06:19 開始）
CUDA_VISIBLE_DEVICES="" uv run python logs/v22_20261114/check_v22_labels.py --show 15   # 評価済みの行を v22 の規則と照らし合わせる（途中でも・重なる局面で LLM が選んだモード）
# --- v21（作業用の写し v21_staging/ から動かす。作業フォルダは本体のまま。設計メモ §10.95）---
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v21_staging/generate_eval_csv_v21_ymulti.py --plan        # v21 で基準が変わる学習データの行（件数と内訳だけ）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v21_staging/generate_eval_csv_v21_ymulti.py               # → 評価用csv_Yamagata_v21/（01 基準変更 413行）
uv run python v21_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v21 \
    --out-dir 評価済ログ_Yamagata_v21 --workers 3 --resume --verbose          # v21 の評価（写しの v21 のプロンプトで・約4〜5時間・11/10 22:42 開始）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v21_staging/check_reward_sanity_ymulti.py --reward rule --stop-mode rough   # 写しの v21 のルール報酬の健全性チェック
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v21_staging/check_reward_sanity_ymulti.py --only-v21 --reward rule --stop-mode rough   # 【v21】加速の途中で短い制動を挟む走りの比べだけ（数分）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20e_ymulti.py --plan              # 報酬NN の穴その4（v20d 種1 で判定・今の学習の再生）の表と件数だけ（並列8で約17分）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v20e_ymulti.py --reuse-candidates  # → 評価用csv_Yamagata_v20e/（1,567行）
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v20e \
    --out-dir 評価済ログ_Yamagata_v20e --workers 3 --resume --verbose          # 評価（v20 のプロンプトのまま・約16時間・11/11 22:25 開始）
bash logs/v20e_20261112/refresh_train_and_check.sh               # v20e: 作り直し（本体）→ 種42・1・2 の学習（reward_nn_v20e_ymulti_seed<種>/）→ 健全性チェック・【v21】の比べ・発車の枝・当てはまり（約30分・CPU・本番には置かない）
CUDA_VISIBLE_DEVICES="" NNS=".,reward_nn_v20e_ymulti_seed2" nice -n 19 uv run python logs/v20e_20261112/fit_v20e.py   # 報酬NN の当てはまり（局面 × ノッチ・v20e の行の学習の行／テストの行。FIT_OUT で出力先）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python logs/v20e_20261112/verify_install.py   # 本番の名前の報酬NN が v20e 種2 と同じか（環境が使う値との差）
bash logs/v20e_20261112/learning_curve.sh > logs/v20e_20261112/learning_curve.log 2>&1   # 報酬NN の学習曲線（学習の行を25・50・75%に間引いて種1・2・約5分・CPU・本番は変えない）
WORKERS=6 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python logs/v20e_20261112/recheck_holes.py > logs/v20e_20261112/recheck_holes.log 2>&1   # v20e と同じ候補の穴を JUDGE_NN（既定 v20e 種2）で数え直す（約17分）
uv run python slowfwd_experiment_ymulti.py run --variant D4d --in-dir 評価用csv_Yamagata_slowfwd_試験2 \
    --out-dir 評価済ログ_Yamagata_slowfwd_試験2_D4d --workers 3 --verbose        # 駅接近の試験を変種で評価（学習には入れない）
uv run python compare_slowfwd_ymulti.py data_ymulti/<run> [cycle]          # 先行の団子のテストケースで DQN・今の ATO・規則どおり・標準運転曲線を比べる（→ <run>/先行の団子/）
uv run python compare_slowfwd_ymulti.py data_ymulti/<run> [cycle] --dqn-live   # 重みを読んで走らせる（先行の団子のテストケースが無い前の run でも）
uv run python ato_curve_ymulti.py                                   # 既存ATO を模倣した運転曲線（今のテストケース42本・ざっくり停止）→ ato_curve_ymulti/rough/
uv run python ato_curve_ymulti.py data_ymulti/<run> [cycle]         # DQN のテスト走行とテストケースごとに比べる → <run>/ATOとの比較/<cycle>/
uv run python ato_curve_ymulti.py data_ymulti/<run> <cycle> --cases 0 19 22 --reward nn   # ケースを選ぶ・報酬の合計を本番の報酬NN（CPU）で
uv run python check_reward_sanity_ymulti.py                   # 報酬NNの健全性チェック（DQNを回す前に必ず）
uv run python headway_measure_ymulti.py data_ymulti/<run> [cycle] [--all]   # 白兎・蚕桑の到着間隔と出発間隔（→ <run>/列車間隔/）
uv run python runcurve_plot_ymulti.py data_ymulti/<run> [cycle]           # 運転曲線を実際に適用されたモードで描き直す（→ <run>/実際のモード/）
uv run python runcurve_plot_ymulti.py data_ymulti/<run> <cycle> --out-name 先行の発着 [--cases 17 21]   # 先行列車の発着・停車延長の観測の印つきで描き直す（→ <run>/先行の発着/）
uv run python analyze_qnet_coverage_ymulti.py data_ymulti/<run> [cycle]   # Q網の埋まり具合と学習状況（→ <run>/Q網の分析/）
uv run python reuse_old_solo_ymulti.py --dry-run              # 旧世代の単独走行データの採否判定だけ表示
uv run python reuse_old_solo_ymulti.py                        # 採用分を学習データ置き場へ追加（--remove で削除）
uv run python train_reward_network_ymulti.py                  # 報酬NNの学習（HL-Gaussian＋ゲート）
uv run python train_reward_network_ymulti.py --plot-curve 学習曲線.png \
    --plot-heatmap ヒートマップ.png --plot-dist 分布.png --plot-compare 値の比較.png   # 4つの図を別ファイルで出力（値の比較は局面ごとの平均・.csv も出る）
# --- ③-2 学習設定の比較（5モデル・本番の成果物は上書きしない） ---
uv run python compare_reward_models_ymulti.py                 # current/apex2/lds/sigma/lds_sigma
uv run python compare_reward_models_ymulti.py --retrain-current   # currentも同じ分割で学習し直す
uv run python compare_reward_models_ymulti.py --variants lds sigma lds_sigma
uv run python compare_reward_models_ymulti.py --reuse         # 学習済みの派生モデルは再利用
# --- ③-3 ゲート合成方式(soft/hard) × ラベル重み(現行/LDS) の比較（再学習不要） ---
uv run python compare_gate_composition_ymulti.py --with-soft999 \
    --run data_ymulti/<run> --cycle <cycle>                   # 3ノッチ同値率の実測つき
uv run python compare_gate_composition_ymulti.py --hard-threshold 0.3
uv run python compare_gate_composition_ymulti.py --retrain-lds    # LDS重みを学習し直す
# --- ②-2 学習後、NNの弱点を狙って追加評価（DQN学習と並行して回せる） ---
uv run python generate_eval_csv_gap_ymulti.py --plan          # どのセルが弱いかだけ表示
uv run python generate_eval_csv_gap_ymulti.py --rows 2500     # → 評価用csv_Yamagata_gap/
uv run python generate_eval_csv_dwell_ymulti.py --plan        # 停車判断の網羅CSV: シナリオ一覧
uv run python generate_eval_csv_dwell_ymulti.py               # → 評価用csv_Yamagata_dwell/
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_dwell \
    --out-dir 評価済ログ_Yamagata_dwell --resume --workers 4 --verbose
uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_gap \
    --out-dir 評価済ログ_Yamagata_gap --resume --workers 4 --verbose
uv run python direct_reward_predictor_ymulti.py               # 学習済みNNがロードできるかの確認
# --- ④ 強化学習 ---
uv run python apex_ymulti.py                                  # Apex DQN（報酬NNがあれば自動で使用）
uv run python apex_ymulti.py --reward rule                    # 報酬NN無しで環境・DQNの構造を検証
uv run python apex_ymulti.py --actors 4 --test-interval 100   # Actor数・テスト保存間隔の指定
uv run python apex_ymulti.py --dwell-nstep 1 --dwell-priority 0.5   # 停車判断の対策を外す（従来動作）
uv run python apex_ymulti_split.py                            # 走行用・停車用でQ網を分ける版（B案）
uv run python apex_ymulti_split.py --seg-start-prob 0         # 途中開始なし（網の分割だけ）
uv run python apex_ymulti_split.py --reward rule              # 報酬NN無しで構造を検証
uv run python apex_ymulti_split.py --stop-mode rough          # ざっくり停止（停止位置は後処理の TASC で補正）。10/23 から長い停車の観測つき63次元が既定（--obs 59 で今までどおり）
uv run python check_reward_sanity_ymulti.py --stop-mode rough # ざっくり停止の環境で報酬の健全性チェック
# --- ⑤ 学習後の後処理: TASC制御を適用した運転曲線（→ data_ymulti/<run>/TASC制御/） ---
uv run python apply_tasc_to_runcurve_ymulti.py data_ymulti/<run> <cycle>        # そのcycleの全テストケース
uv run python apply_tasc_to_runcurve_ymulti.py data_ymulti/<run>                # cycle省略＝最新cycle
uv run python apply_tasc_to_runcurve_ymulti.py data_ymulti/<run> --cycles 8000 16000 32000
uv run python apply_tasc_to_runcurve_ymulti.py data_ymulti/<run> --every 8000   # 8000刻みの全cycle＋最新
uv run python apply_tasc_to_runcurve_ymulti.py data_ymulti/<run> <cycle> --cases 0 4 22
uv run python apply_tasc_to_runcurve_ymulti.py --csv data_ymulti/<run>/<cycle>_0.csv
# --- ⑥ 力行エネルギー（消費エネルギー）と遅延の可視化（→ data_ymulti/<run>/エネルギーと遅延/） ---
uv run python plot_energy_delay_ymulti.py data_ymulti/<run> <cycle> --apply-tasc   # ケースごと（TASC 適用後・標準運転曲線と並べる）
uv run python plot_energy_delay_ymulti.py data_ymulti/<run> --every 1000           # 学習の推移（1000サイクルおき＋最新）
uv run python plot_energy_delay_ymulti.py data_ymulti/<run> <cycle> --profile 0 22 # 位置ごとの累積エネルギー（ケース番号）
uv run python plot_energy_delay_ymulti.py --standard-only                          # 標準運転曲線のエネルギー（→ standard_curve_ymulti/）
uv run python line_cascade_ymulti.py                                 # 複数列車の連続走行（標準運転・回復運転・ルール貪欲・DQN を21便。→ data_ymulti/line_cascade/<日時>/）
uv run python line_cascade_ymulti.py --board-beta 0.3                # 乗客による停車の延びあり（遅れた便ほど停車が延びる）
uv run python line_cascade_ymulti.py --policies standard dqn --dqn-run data_ymulti/<run> --dqn-cycle <cycle> --delay-s 60
uv run python line_cascade_ymulti.py --delay-s 90 --turn-slack 60 --dump-trips   # 折り返しの余裕60秒・便ごとの記録つき
