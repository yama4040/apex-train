---
name: project-tozai-status-and-commands
description: 東西線の本番の報酬NN・学習データ置き場・時刻表の観測85次元・マルチのシミュレータと実行コマンド一式
metadata:
  type: project
---

# 東西線の現状（本番の報酬NN・時刻表の観測・マルチ）と実行コマンド

> 2026-12-18 に旧 CLAUDE.md（241〜284行）から本文をそのまま移した記録。日付の無い「今」「本番」は移した時点ではなく、その段落が書かれた日の状態。

- 本番の報酬NN は `reward_nn_tozai_ymulti/`（**12/16 08:34 から8回目〔t32〕まで学んだ種1（178列）**・12/15 00:50〜12/16 は7回目〔t31〕まで学んだ種3・12/13 11:54 からは5回目〔t30〕まで学んだ種3・その前は12/11 00:34 から4回目まで学んだ種1〔東西線 9,119行＋山形5駅 33,790行・4回目の行の誤差 0.114→0.058・75ケースで規則と1番の走らせ方が違うのは6〕。前は `reward_nn_tozai_ymulti_20261204_3回目種1_4回目の前/`）。学習データ置き場は `train_reward_csv_direct_Tozai_ymulti/`（4回目の評価は SOURCES に世代 v31 で登録）。
- **時刻表の観測（12/10・利用者の依頼「東西線で違うのは時刻表に従って運行すること」・設計図 §8.5）**: `--tt-obs`（環境変数 `YMULTI_TT_OBS=1`・`--limit-obs --rule-obs` と一緒）で観測を **85次元**にする（76 発車してよい時刻までの残り〔±120秒〕・77 時刻表の停車の残り・78 停車駅の時刻表の停車・79 区間の運転時分・80 区間の余裕時分・81 取り戻せる余地〔次駅の定刻 − 最短で走ったときの着〕・82 予定の列車間隔・83 先行の遅れ・84 先行の停車の延び・85 先行がダイヤどおりに発車するまでの残り。`environment_ymulti._tt_obs`）。**東西線のときだけ効き、山形の観測は変わらない**。始める重みは山形の 2,200（75次元）に0の10行を足した `data_ymulti_tozai/20261210_ttobs_init/`。学習の起動は `logs/tozai_20261210/launch_ma_tozai85.sh`（M2・お勧め）か `launch_single_tozai85.sh`（どちらもまだ起動していない・DQN と LLM の評価は山形のあとで利用者が始める）。12/11 00:37 に写し `tt_staging/` から本体へ写した（前の版は `*_backup_20261210_before_tt.py`・東西線の学習データ置き場などは `*_backup_20261210_before_4th/`）。**12/11 利用者の判断: 東西線の M2 は `--keep-learner` を付けない**（1000サイクルごとに Learner も作り直す＝メモリ不足の対策。作り直すたびに学習率の立ち上げと Adam の記憶は初めから）。**12/12: 東西線の M2 が 200 サイクルで止まる不具合を直した**（テストの運転曲線の図で `env.train.track.get_front_sections` を呼ぶが、東西線の列車が持つ `TrackMulti` に無く、最初のテスト〔サイクル0〕が AttributeError で落ち、次のテストを待つ 200 サイクルで学習全体が止まっていた。`track_multi.TrackMulti.get_front_sections` を足した〔`limit_sections` を同じ形で返す・控え `track_multi_backup_20261212_before_front_sections.py`〕。山形は `track.Track` なので変わらない。`--dry-run` はテストを回さないので気づけなかった）。12/12 23:54 に `launch_ma_tozai85.sh` で学び直しを始めた（`data_ma_ymulti_tozai/20261212235416_split`・止まった run のログは `logs/tozai_20261210/train_ma_20261211_200で停止.log`）。
- マルチのシミュレータも東西線で動く（12/04）: 各列車は東陽町のホームに現れて運転を始める（進入なし）・後続モデルは BackwardTrainTozai・協調のテストは **MT_00〜MT_34**
  （日中の30・31・33 を除く32ケース・140秒／詰まり110秒）・乖離の標準は `headway_table_ma_ymulti_tozai/`（ma）。出力は `data_ma_ymulti_tozai/`。

```bash
# 報酬NN（東西線の行は東西線の設定・山形の行は5駅の設定で特徴量を作ってつなぐ）
YMULTI_ROUTE=tozai uv run python refresh_train_data_ymulti.py
uv run python train_reward_network_tozai_ymulti.py --seed 1 --nn-dir reward_nn_tozai_ymulti_試し
# 単独の DQN（12/10 から観測85次元＝75次元〔制限速度の余裕は ATC の先読みの線・規則の状況〕＋時刻表の観測。出力 data_ymulti_tozai/）
uv run python apex_tozai_ymulti.py --limit-obs --rule-obs --tt-obs --dry-run
uv run python apex_tozai_ymulti.py --limit-obs --rule-obs --tt-obs --adv-alpha 0.9 --adv-clip 10 --dwell-lr-scale 0.25 --dwell-tau 0.01 --dwell-to-depart 90 --max-cycles 10000
# 協調のテスト（DQN がまだ無ければ ato std rule。DQN は --dqn-run data_ymulti_tozai/<run> --dqn-cycle N・85次元かは run から読む。図は必ず保存＝--no-fig を付けない）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --route tozai --drivers ato std rule
# マルチの学習（M2。12/10 から85次元・広げた山形の 2,200 から。--dry-run は学習せずに Actor・Learner の道筋〔1000サイクルごとの Learner の作り直しも〕を CPU で確かめるだけ。
# 12/11 利用者の判断: 東西線は --keep-learner を付けない＝1000サイクルごとに Learner も作り直す〔メモリ不足の対策〕）
uv run python apex_ma_ymulti.py --route tozai --init-run data_ymulti_tozai/20261210_ttobs_init --init-cycle 2200 --limit-obs --rule-obs --tt-obs \
    --ma-rule-prob 0.3 --adv-alpha 0.9 --adv-clip 10 --dwell-lr-scale 0.25 --dwell-tau 0.01 --origin-prob 0.6 --origin-steps 30 --dwell-to-depart 90 --max-cycles 10000 [--dry-run]
setsid nohup bash logs/tozai_20261210/launch_ma_tozai85.sh > logs/tozai_20261210/train_ma.log 2>&1 < /dev/null &   # 同じ設定で端末から切り離して起動
# マルチの間隔の標準表（作成・確かめ）
YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python ma_headway_table_ymulti.py [--check]
# 【12/17】10回目（7時台）の評価用データ・確かめ・学習データ（評価は順番待ちで9回目のあと）
YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_tt7_ymulti.py --workers 12
YMULTI_ROUTE=tozai YMULTI_TOZAI_TT=7 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python logs/tozai_20261217/tt7/check_10th_labels.py [試し|本]
YMULTI_ROUTE=tozai YMULTI_TOZAI_TT=7 uv run python refresh_train_data_ymulti.py          # 7時台の置き場 train_reward_csv_direct_Tozai7_ymulti
YMULTI_ROUTE=tozai uv run python refresh_train_data_ymulti.py                            # 8時台の置き場（今までどおり）
uv run python train_reward_network_tozai_ymulti.py --seed 1 --nn-dir reward_nn_tozai_ymulti_試し   # 山形5駅・8時台・7時台をつなぐ
# 【12/17】協調のテスト（TC{7,8}_00〜32。7時台は YMULTI_TOZAI_TT=7・前の MT_* は YMULTI_MA_CASESET=mt）
YMULTI_TOZAI_TT=7 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python eval_ma_ymulti.py --route tozai --drivers ato rule dqn --dqn-run data_ma_ymulti_tozai/<run> --dqn-cycle <N>
# 【12/17】1つの DQN で7時台・8時台（7時台の Actor 2本）・立ち上げは最初だけ
uv run python apex_ma_ymulti.py --route tozai … --tt7-actors 2 --lr-warmup-once [--dry-run]
# 【12/17 夜】t34（11回目の評価用データ・確かめ・評価後の段取り。段取りは端末から切り離して動いている）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t34_ymulti.py --tt 8 --workers 12        # 8時台（試し・02）
CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t34_ymulti.py --tt 7 --workers 12        # 7時台（02）
YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python logs/tozai_20261217/t34/check_t34_labels.py 評価済ログ_Tozai_ymulti_11回目_試し
uv run python logs/tozai_20261217/t34/compare_rule_t34.py                                                         # 規則どおりの t33 と t34
cat logs/tozai_20261217/t34/status.txt                                                                             # 段取りの進み具合
# 【12/17】実績の2つと別々に比べる・学習曲線
bash logs/tozai_20261217/hikaku/run_hikaku_both.sh data_ma_ymulti_tozai/<run> <N>
uv run python logs/tozai_20261217/learning_curve/plot_lc.py
# 4回目の評価用データ（マルチの状態・基準変更の評価し直し。単独の穴は generate_eval_csv_tozai_holes_ymulti.py --cache …）
YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t28_ymulti.py --workers 12
```
