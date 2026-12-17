# 研究の記録の索引（.claude/memory/）

1行に1つの記録。書き方は `.claude/rules/memory-recording.md`。
元の CLAUDE.md の全文の控えは `archive/CLAUDE_旧版_20261218.md`。

## 方針と経緯
- [研究の方針の変遷](project_timeline_decisions.md) — 10/23 東西線へ・11/16 マルチエージェント・11/20 駅を増やす（利用者の判断）

## 東西線（YMULTI_ROUTE=tozai・東陽町→日本橋・今の中心）
- [東西線の現状とコマンド](project_tozai_status_and_commands.md) — 本番の報酬NN・時刻表の観測85次元・マルチ・実行コマンド
- [東西線 t28〜t32](project_tozai_t28_t32.md) — 12/04〜12/16 の版・評価5〜8回目・M2 の run
- [東西線 12/17](project_tozai_20261217.md) — hikaku・t33・7時台・TC・10回目・t34 と11回目・評価後の自動段取り
- [東西線3ノッチ版（*_tozai）](reference_tozai_3notch_tozai.md) — 10/24〜10/28 の別系統（t2/t3 下書き）
- [東西線5ノッチ版（*_multi）](reference_tozai_5notch_multi.md) — 旧系統・標準運転曲線と DP

## 山形（*_ymulti・羽前成田→白兎→蚕桑）
- [山形版の概要](reference_ymulti_overview.md) — 系統の説明・既存スクリプトとの関係
- [山形 v16〜v17](project_ymulti_log_v16_v17.md) — 10/30〜11/03
- [山形 v18〜v21](project_ymulti_log_v18_v21.md) — 11/04〜11/11
- [山形 v20e〜v22 案](project_ymulti_log_v20e_v22.md) — 11/11〜11/13
- [山形 v22〜v24](project_ymulti_log_v22_v24.md) — 11/14〜11/18
- [山形の5駅（ext5）](project_ext5_route.md) — 11/20〜12/05・テスト75本・本番の報酬NN
- [停車時間を LLM に任せる試し](project_llm_dwell_experiments.md) — その2〜その5（12/05〜12/10）
- [マルチエージェント（山形3駅）](project_multiagent_yamagata3.md) — M0〜M2（11/16〜11/18）

## スクリプトの仕様（山形版）
- [中心モジュール](reference_ymulti_core_modules.md) — config・制動曲線・標準運転曲線・目標速度・特徴量・環境
- [ルール報酬とプロンプト](reference_ymulti_rule_prompt.md) — v6〜v15 の規則と書き方
- [後続・間隔の標準票・世代管理](reference_ymulti_traffic_and_versions.md) — prompt_versions・refresh・label_checks
- [評価用CSV の生成](reference_ymulti_eval_generators.md) — coverage・trains・v8〜v20e
- [健全性チェック・LLM 評価・報酬NN](reference_ymulti_sanity_llm_nn.md) — 分析スクリプトも
- [DQN と後処理・比較の道具](reference_ymulti_dqn_and_tools.md) — apex_ymulti(_split)・TASC・ATO 模倣・モニター
- [データ置き場](reference_data_locations.md) — 評価用CSV・評価済ログ・報酬NN・分析フォルダ

## 単一区間版とコマンド
- [単一区間版（apex2 系）](reference_single_section_apex2.md) — 実行環境・パイプライン・time_step・主要スクリプト
- [コマンド: 単一区間・東西線](reference_commands_single_and_tozai.md)
- [コマンド: 山形版](reference_commands_ymulti.md)
- [コマンド: そのほか](reference_commands_misc.md) — マルチエージェント・モニター・標準運転曲線
