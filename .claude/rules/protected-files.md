# 変更してはいけないもの

- **既存の単一区間版**は変更しない（いつでも実行できる状態に保つ）: `apex2.py`・`apex.py`・`apex3.py`・`environment*.py`・
  `evaluate_csv_with_llm.py` のプロンプト・`train_reward_network*.py`・学習済みモデル（`direct_reward_model*.h5` など）・
  `train.py`・`track.py`・`actions.py`・`model.py`・`segment_tree.py`・`histogram_loss.py`・`generate_standard_curve.py`
  （複数駅間版からは読み取りで import するだけ。変更禁止リストは `docs_複数駅間最適化_計画.md` §9.1）
- `apex_def.py`・`environment_def.py` は先行研究の実装なので書き換え禁止
- **山形の成果物は上書き・削除しない**（東西線で難しければ山形に戻すため）: 山形の DQN の run・報酬NN・学習データ置き場・評価済みデータ。
  東西線の成果物は別の名前・別のフォルダに置く（旧5ノッチ版の `評価用csv_Tozai/` などとも混ぜない）
- データの系統を混ぜない: 単一区間（`評価用csv/`・`train_reward_csv_direct/`）・山形・東西線・旧5ノッチ版は別の置き場
- 本番の報酬NN（`direct_reward_*_ymulti.*`・`reward_nn_ext5_ymulti/`・`reward_nn_tozai_ymulti/`）を置き換えるのは、
  利用者の判断があるか、利用者が決めた自動の段取りの中だけ。置き換える前の本番は `<置き場>_<日付>_<版>_<理由>/` に残す
