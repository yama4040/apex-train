退避日時: 2026-09-17 01:11:40
内容: 学習設定を「ラベル重み=1/√件数 / 合成=soft＋ゲート上限0.9」で学習した本番モデル一式。
      これを LDS × hard に置き換える前の状態。

戻し方:
  cp direct_reward_ymulti_backup_20260917011140/direct_reward_model_ymulti.h5 direct_reward_model_ymulti.h5
  cp direct_reward_ymulti_backup_20260917011140/direct_reward_gate_ymulti.h5 direct_reward_gate_ymulti.h5
  cp direct_reward_ymulti_backup_20260917011140/direct_reward_scaler_ymulti.pkl direct_reward_scaler_ymulti.pkl
  cp direct_reward_ymulti_backup_20260917011140/direct_reward_manifest_ymulti.json direct_reward_manifest_ymulti.json

実測値（テスト分割11,846行・設計メモ §10.16）:
  MAE 0.1065 / balanced-MAE 0.1116 / ラベル0.0のMAE 0.0739
  0.0再現率 57.2% / 校正の傾き 0.781 / std比 0.863
