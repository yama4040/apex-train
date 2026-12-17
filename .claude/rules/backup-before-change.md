# 直す前に控えを残す

- 既存のスクリプト・設計書を直す前に、同じフォルダに控えを残す
  - 形は `<元の名前>_backup_<YYYYMMDD>_before_<直す内容>.py`（例 `rule_reward_ymulti_backup_20261217_before_t34.py`）
  - 設計書も同じ（`docs_東西線_設計_backup_20261211_before_t30.md`）
- 学習データ置き場を作り直す前は `<置き場>_backup_<日付>_before_<内容>/` に写す
- 控えの名前は記録（`.claude/memory/`）に書く。前の版の規則は控えを import して比べることがある（`prompt_versions_ymulti._frozen_*`）ので、控えは消さない
- 直したあと、旗で外した状態や前の路線の値が直す前と同じか（規則の値・特徴量・プロンプトの指示文）を確かめる
