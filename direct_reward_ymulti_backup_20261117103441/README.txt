退避日時: 2026-11-17 10:34:41
v22b・v23・v24 の評価を入れた報酬NN（162列・種42・reward_nn_v24_ymulti_seed42/）を本番の名前に置く前の本番の報酬NN（v22・種3・11/14 に学習・特徴量162列・reward_nn_v22_ymulti_seed3/ と同じ）。
DQN 20261114220352_split（11/14 22:03〜11/16・42,800 サイクルで停止）はこの報酬NN で学習した。

戻し方:
  cp direct_reward_ymulti_backup_20261117103441/direct_reward_model_ymulti.h5 direct_reward_model_ymulti.h5
  cp direct_reward_ymulti_backup_20261117103441/direct_reward_gate_ymulti.h5 direct_reward_gate_ymulti.h5
  cp direct_reward_ymulti_backup_20261117103441/direct_reward_scaler_ymulti.pkl direct_reward_scaler_ymulti.pkl
  cp direct_reward_ymulti_backup_20261117103441/direct_reward_manifest_ymulti.json direct_reward_manifest_ymulti.json
