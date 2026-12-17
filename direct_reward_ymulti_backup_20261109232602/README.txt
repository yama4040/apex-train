退避日時: 2026-11-09 23:26:02
v20c の評価を入れた報酬NN（157列・種2・reward_nn_v20c_ymulti_seed2/）を本番の名前に置く前の本番の報酬NN（v20b・種1・11/08 20:44 に学習・特徴量157列・reward_nn_v20b_ymulti_seed1/ と同じ）。
DQN 20261108212916_split（11/08 21:29〜11/09・26,600 サイクルで停止）はこの報酬NN で学習した。

戻し方:
  cp direct_reward_ymulti_backup_20261109232602/direct_reward_model_ymulti.h5 direct_reward_model_ymulti.h5
  cp direct_reward_ymulti_backup_20261109232602/direct_reward_gate_ymulti.h5 direct_reward_gate_ymulti.h5
  cp direct_reward_ymulti_backup_20261109232602/direct_reward_scaler_ymulti.pkl direct_reward_scaler_ymulti.pkl
  cp direct_reward_ymulti_backup_20261109232602/direct_reward_manifest_ymulti.json direct_reward_manifest_ymulti.json
