退避日時: 2026-11-10 21:55:45
v20d の評価を入れた報酬NN（157列・種1・reward_nn_v20d_ymulti_seed1/）を本番の名前に置く前の本番の報酬NN（v20c・種2・11/09 に学習・特徴量157列・reward_nn_v20c_ymulti_seed2/ と同じ）。
DQN 20261109233131_split（11/09 23:31〜11/10・23,200 サイクルで停止）はこの報酬NN で学習した。

戻し方:
  cp direct_reward_ymulti_backup_20261110215545/direct_reward_model_ymulti.h5 direct_reward_model_ymulti.h5
  cp direct_reward_ymulti_backup_20261110215545/direct_reward_gate_ymulti.h5 direct_reward_gate_ymulti.h5
  cp direct_reward_ymulti_backup_20261110215545/direct_reward_scaler_ymulti.pkl direct_reward_scaler_ymulti.pkl
  cp direct_reward_ymulti_backup_20261110215545/direct_reward_manifest_ymulti.json direct_reward_manifest_ymulti.json
