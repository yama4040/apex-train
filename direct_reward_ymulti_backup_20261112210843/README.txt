退避日時: 2026-11-12 21:08:43
v20e の評価を入れた報酬NN（157列・種2・reward_nn_v20e_ymulti_seed2/）を本番の名前に置く前の本番の報酬NN（v20c・種2・11/09 に学習・特徴量157列・reward_nn_v20c_ymulti_seed2/ と同じ）。
DQN 20261110225957_split（11/10 22:59〜11/12・36,300 サイクルで停止。案1）はこの報酬NN で学習した。

戻し方:
  cp direct_reward_ymulti_backup_20261112210843/direct_reward_model_ymulti.h5 direct_reward_model_ymulti.h5
  cp direct_reward_ymulti_backup_20261112210843/direct_reward_gate_ymulti.h5 direct_reward_gate_ymulti.h5
  cp direct_reward_ymulti_backup_20261112210843/direct_reward_scaler_ymulti.pkl direct_reward_scaler_ymulti.pkl
  cp direct_reward_ymulti_backup_20261112210843/direct_reward_manifest_ymulti.json direct_reward_manifest_ymulti.json
