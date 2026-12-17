退避日時: 2026-11-14 21:51:55
v22 の評価を入れた報酬NN（162列・種3・reward_nn_v22_ymulti_seed3/）を本番の名前に置く前の本番の報酬NN（v20e・種2・11/12 に学習・特徴量157列・reward_nn_v20e_ymulti_seed2/ と同じ）。
DQN 20261112215850_split（11/12 21:58〜11/14・24,800 サイクルで停止。案A・D1・D2）はこの報酬NN で学習した。

戻し方:
  cp direct_reward_ymulti_backup_20261114215155/direct_reward_model_ymulti.h5 direct_reward_model_ymulti.h5
  cp direct_reward_ymulti_backup_20261114215155/direct_reward_gate_ymulti.h5 direct_reward_gate_ymulti.h5
  cp direct_reward_ymulti_backup_20261114215155/direct_reward_scaler_ymulti.pkl direct_reward_scaler_ymulti.pkl
  cp direct_reward_ymulti_backup_20261114215155/direct_reward_manifest_ymulti.json direct_reward_manifest_ymulti.json
