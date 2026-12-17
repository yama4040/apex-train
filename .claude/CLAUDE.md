# apex-train プロジェクトの指示

## 絶対条件（必ず守る）
- 常に日本語で会話する・コメントも日本語・エラーメッセージの説明も日本語・ドキュメントも日本語
- 出力の細かな決まりは `.claude/rules/`（自動で読み込まれる。1つのルールに1ファイル）
  - `output-language.md` 日本語 / `output-uv-commands.md` 実行コマンド / `output-glossary.md` 専門用語の説明
  - `output-report-terms.md` 報告の用語・図 / `memory-recording.md` 記録の付け方
  - `protected-files.md` 変更してはいけないもの / `backup-before-change.md` 直す前の控え
  - `training-in-progress.md` 学習中の作業 / `prompt-rule-change.md` プロンプト・規則を変える手順
  - `llm-evaluation.md` LLM 評価と学習データ / `reward-design.md` 報酬の作り方の方針
  - `git-data-policy.md` git に上げるデータ・上げないデータ（`.gitignore` を都度更新）
- **CLAUDE.md に日ごとの作業の記録を書かない**。記録は `.claude/memory/` に書く（下の「記録の場所」）

## プロジェクト概要
- 別のシミュレータを用いて走行パターンを集め LLM にノッチ操作の評価を行わせデータセットを作成
- データセットを用いて LLM を蒸留したニューラルネットワーク（報酬NN）を作成
- 作成した報酬NN を報酬関数として Apex DQN（Ape-X: 経験を集める Actor と学習する Learner を分けた分散 DQN）に組み込む
- 単一区間版: `train_reward_network2.py`（回帰）→ `apex2.py`、`train_reward_network3.py`（分類）→ `apex3.py`。基本は `apex2.py`
- 今は**複数駅間・複数列車**へ拡張している。系統は次の4つ（どれも既存の単一区間版には手を入れない）

| 系統 | 区間 | 中身 | 主な記録 |
|---|---|---|---|
| 山形版 `*_ymulti` | 羽前成田→白兎→蚕桑（3駅）・`YMULTI_ROUTE=ext5` で四季の郷まで5駅 | 3ノッチ・中間駅の発車判断・先行／後続列車・指令交信。プロンプトは v6〜v31 | `reference_ymulti_*`・`project_ymulti_log_*`・`project_ext5_route.md` |
| 東西線 `YMULTI_ROUTE=tozai` | 東陽町→日本橋（5駅・B線） | 山形のコードに路線の切り替えを入れたもの。8時台の型（`YMULTI_TOZAI_TT=7` で7時台）。プロンプトは t28〜t34 | `project_tozai_*` |
| マルチエージェント | 山形3駅・5駅・東西線 | 全列車が同じ方策で同時に走る（M0〜M2）。`multi_train_sim_ymulti.py`・`apex_ma_ymulti.py`・`eval_ma_ymulti.py` | `project_multiagent_yamagata3.md`・東西線の記録 |
| 旧系統 `*_multi`・`*_tozai` | 東西線（5ノッチ・3ノッチ） | 10月の試作。今は使っていないが残す | `reference_tozai_*` |

- 東西線で難しければ山形に戻すので、**山形の DQN・報酬NN・学習用データ・評価済みデータは上書き・削除しない**

## 現在の状況（2026-12-18 時点・詳しくは記録を読む）
- 中心は東西線。本番の報酬NN は `reward_nn_tozai_ymulti/`（12/16 から8回目〔t32〕まで学んだ種1）。プロンプトは t34
- 12/17 夜から t34 の自動の段取りが動いている（11回目の評価 → 報酬NN 種42・1・2・3 → 種を選んで本番へ → M2 を7時台の Actor 2本つきで10,000 サイクル → 協調のテスト）。
  進み具合は `logs/tozai_20261217/t34/status.txt`。段取りの中身は `project_tozai_20261217.md`
- 山形のプロンプトは v30（東西線の版の旗は山形では外れる）・5駅の本番の報酬NN は `reward_nn_ext5_ymulti/`（v30 種3）。山形の DQN は今は回していない
- 判断待ち: 東陽町のホームの判定の直しを8時台にも入れるか・指令の待ち合いの直し方（`project_tozai_20261217.md`）

## 記録の場所
- **研究の記録（日ごとの作業・利用者の判断・結果）**: `.claude/memory/`（索引は `.claude/memory/MEMORY.md`。下で読み込む）
  - 元の CLAUDE.md の全文（〜2026-12-17）: `.claude/memory/archive/CLAUDE_旧版_20261218.md`
- **設計書**（節番号で参照される。直すときは控えを残す）:
  - `docs_複数駅間_山形_設計メモ.md`（山形版・§10.xx が版ごとの記録）
  - `docs_マルチエージェント_設計.md`（マルチエージェント・5駅 §15〜§18）
  - `docs_東西線_設計.md`（東西線 §8.x）
  - `docs_複数駅間最適化_計画.md`（旧5ノッチ版・§9.1 変更禁止リスト）・`docs_先行列車対応_設計メモ.md`（単一区間・TASC）
- **作業のスクリプトとログ**: `logs/<話題>_<日付>/`（その日の確かめ・段取りのシェルスクリプト・出力）
- **学習の出力**: `data/`（単一区間）・`data_ymulti/`・`data_ymulti_ext5/`・`data_ymulti_tozai/`・`data_ma_ymulti*/`（run は `<日時>_split`）。
  分析は `<run>/分析_<日付>/README.md`
- **評価用データ**: `評価用csv_<路線>_<版>/` → `評価済ログ_<路線>_<版>/` → `refresh_train_data_ymulti.py` → `train_reward_csv_direct_<路線>/`
- Claude 自身の作業上の気づき（auto memory）は `~/.claude/projects/-home-haru1-apex-train/memory/` に別にある

## 実行環境
- uv で管理した Python 3.11（`.venv/`）。依存は `requirements.txt`（TensorFlow 2.15・Ray 2.54・pandas・scikit-learn・openai など）
- LLM 評価には `.env` に `LLM_API_URL`・`LLM_API_KEY` が必要（研究室の vLLM。ストリーミング受信が既定）
- 既存の `apex.py`・`apex2.py`・`apex3.py` は `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 uv run python apex2.py` で動かす（付けないと `ray.init()` が失敗）
- 路線・設定の切り替えは環境変数: `YMULTI_ROUTE`（base／ext5／tozai）・`YMULTI_TOZAI_TT`（7／8）・`YMULTI_REWARD_NN_DIR`（報酬NN の置き場）・
  `YMULTI_T30`〜`YMULTI_T34`（東西線の版の旗。0 で外す）・`YMULTI_MA_CASESET`（mt で前の協調のテスト）
- WSL で Qt が起動しないときは `sudo apt install -y libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libxkbcommon-x11-0`

## 研究パイプライン（どの系統も同じ流れ）
1. **走行ログを作る**: 環境をそのまま走らせて生の状態を CSV に書く（`generate_eval_csv_*`。報酬NN の穴・網羅性の足りない状態・規則が変わった行を選ぶ）
2. **LLM で評価する**: `evaluate_csv_with_llm_ymulti.py`（`--dry-run` で全行のプロンプトを確かめてから。順番待ちは `llm_eval_queue.py`）
3. **学習データを作り直す**: `refresh_train_data_ymulti.py`（世代が古い行・矛盾したラベル・記録のずれを外す。手でコピーしない）
4. **報酬NN を学ぶ**: `train_reward_network_ymulti.py`（東西線は `train_reward_network_tozai_ymulti.py`）。種を並べて学び、健全性チェック
   （`check_reward_sanity_ymulti.py`）と規則との比べで選んでから本番の名前に置く
5. **DQN を学ぶ**: 単独は `apex_ymulti_split.py`（走行用・停車用の Q網）、マルチは `apex_ma_ymulti.py`
6. **評価する**: テストケース・協調のテスト（`eval_ma_ymulti.py`）・既存 ATO との比べ（`ato_curve_ymulti.py`）・TASC の後処理（`apply_tasc_to_runcurve_ymulti.py`）

- 報酬は「LLM が付けた評価値（0〜1）を蒸留した報酬NN の出力」。`rule_reward_ymulti.py` はプロンプトの**実行できる下書き**で、
  プロンプトと必ず同時に直す（`prompt-rule-change.md`）

## 設計上の重要事項
- **報酬と割引は time_step に合わせて縮める**: 単一区間版は駅手前100m で time_step が1.0→0.1秒になるので、
  `reward = (llm_reward − 0.5) × (time_step / base_time_step)`、割引は `gamma**(time_step/base)`。山形版以降は既定で `--stop-mode rough`（1秒刻みのまま・停止位置は後処理の TASC）
- **崩れが報酬の穴か Q の誤りかを切り分けてから直す**: 同じ状態から規則どおり・DQN の方策で終点まで走らせた割引収益を、報酬NN と規則の両方で比べる。
  これまでの崩れの大半は Q の誤り（記録の `project_ymulti_log_*`・auto memory の dqn-normal-hesitation-value-error）
- 行動の禁止で走り方を直さない（止まるべき状況を学べなくなる）。走り方は報酬で直す（`reward-design.md`）

## 先行列車・後続列車がある場合に実現したいこと
### 先行列車のみいる場合
- 先行列車が遅延している場合でも駅間に停車することなく次の駅まで走行する。（駅間に停車しない速度で惰行する方策を獲得する）
- 先行列車に接近しすぎてしまった場合、CBTCの停止限界距離までに停止することができる。
- 信号により停止した後、信号が開通すれば駅に向かって加速をし、駅停車に向けて減速できる。

### 先行・後続列車どちらもいる場合
- 先行列車が遅れている場合、先行列車と後続列車の列車間隔が一定となるように速度を調整する（早めに惰行をするなど）
- 後続列車が遅れている場合、先行列車と後続列車の列車間隔が一定となるように速度を調整する（早めに惰行するなど）
- 列車間隔で最も重視するのは「前の列車の発車から次の列車の到着までの時間」を各駅で一定にすること（2026-12-10 利用者）

### 共通の目標
- 列車間隔を保つため早めに惰行をした場合、遅延することはやむを得ないが、その遅延量を最小限とする必要がある。
- 駅間停車は極力避ける方策を獲得したい。
- 単一列車時と同様、無駄な加減速やノッチ切り替えはせず、乗り心地の良い省エネルギーな運転方策を獲得する必要がある。

### その他備考
- 各列車の駅停車時間は30秒とする（東西線は駅ごとの標準停車・時刻表）。
- CBTCの停止限界距離は50mとする。（先行列車の最後尾と自列車の先頭部分の距離）
- 各列車は1両編成であり、列車長は20mとする（山形。東西線は15000系10両・200m）。
- その他設定項目は train.py（山形）・line_config.py（東西線）を参照すること。

## 記録の索引
@memory/MEMORY.md
