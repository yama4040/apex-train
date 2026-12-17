退避日時: 2026-11-08 21:13:14
v20b の評価を入れた報酬NN（遅延回復の特徴量つき 157列・種1・reward_nn_v20b_ymulti_seed1/）を本番の名前に置く前の本番の報酬NN（v20・種1・11/06 11:35 に学習・特徴量143列）。

戻し方:
  cp direct_reward_ymulti_backup_20261108211314/direct_reward_model_ymulti.h5 direct_reward_model_ymulti.h5
  cp direct_reward_ymulti_backup_20261108211314/direct_reward_gate_ymulti.h5 direct_reward_gate_ymulti.h5
  cp direct_reward_ymulti_backup_20261108211314/direct_reward_scaler_ymulti.pkl direct_reward_scaler_ymulti.pkl
  cp direct_reward_ymulti_backup_20261108211314/direct_reward_manifest_ymulti.json direct_reward_manifest_ymulti.json
