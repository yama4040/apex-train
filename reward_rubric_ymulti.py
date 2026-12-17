# -*- coding: utf-8 -*-
"""
方針A: LLMが既に返している `checks`（8軸のルーブリック）を報酬の学習対象にする。

【背景】
既存 `train_reward_network_ymulti.py` は LLM 応答のうち **`reward`（スカラー1点）だけ**を
学習に使い、`checks` を捨てている。しかし実測で次が分かっている。

  * ラベルの反復誤差 σ=0.145。**中間値 0.4〜0.6 の一致率は 14.3%**、両端（0.0/1.0）は 100%
  * 報酬NNの MAE 0.0880 は、そのラベルノイズの床（≒0.09）に既に達している

つまりスカラー1点は「判断が要る局面」で壊れており、モデル側の改良では下がらない。
一方 `checks` は **OK / NG / 対象外 の3値**なので、中間値のような曖昧さが構造的に無い。
`train_reward_csv_direct_Yamagata/` の 23,737 行すべてで JSON 解析でき、既に揃っている
（**追加のLLM評価は不要**）。

【既存への非干渉】
本モジュールと `train_reward_rubric_ymulti.py` /
`direct_reward_rubric_predictor_ymulti.py` は**新規**であり、
既存の `train_reward_network_ymulti.py`・`direct_reward_predictor_ymulti.py` と
その成果物4点（`direct_reward_{model,gate,scaler,manifest}_ymulti.*`）には一切触れない。
成果物のファイル名も `*_rubric_*` で分離する。

【プロンプト・LLM評価は変更しない】
`checks` は現行プロンプトが既に出力させている8キーそのもの。問い方も、先行・後続の状況を
渡して評価させる構成も変えない。変わるのは「報酬NNが何を学習するか」だけである。

参考: Rubric-as-Reward（応答品質を意味のある基準へ分解し二値判定して合成する）、
      ArmoRM（スカラー1点でなく多目的ヘッドを持つ報酬モデル, arXiv:2406.12845）。
"""
import json

import numpy as np

# =============================================================================
# ルーブリックの8軸（prompt_ymulti.CHECK_KEYS と同一・Step1〜9 に対応）
# =============================================================================
CHECK_KEYS = ["immediate_zero_rule", "signal", "stop_position", "gradient",
              "phase", "sawtooth", "train_interval", "punctuality_energy"]

# ラベルの値（-1 は「対象外」＝損失計算から外す）
OK, NG, MASK = 1.0, 0.0, -1.0

# -----------------------------------------------------------------------------
# 学習に使うキーの選別
# -----------------------------------------------------------------------------
# 実測（23,737行）の NG 件数:
#   immediate_zero_rule 733 / signal 14 / stop_position 2,014 / gradient 3,438 /
#   phase 9,107 / sawtooth 2,803 / train_interval 652 / punctuality_energy 14,069
#
# `signal` は NG が 14 件しか無く学習できない。これは異常ではなく、
# **信号現示超過は即reward0.0ルールで構造的にほぼ起きない**ため。
# 実行時は `environment_ymulti` が signal_speed を持っているので**ルールで判定**すればよく、
# NNに学習させる必要がない。よって既定では学習対象から外す。
MIN_MINORITY = 100          # 少数クラスがこの件数未満のキーは学習対象から外す
EXCLUDE_KEYS = ("signal",)  # 上記の理由で既定除外（--include-signal で戻せる）


def trainable_keys(check_matrix, min_minority=MIN_MINORITY, exclude=EXCLUDE_KEYS):
    """学習対象にできるキーと、外すキーの理由を返す。

    Returns: (使うキーのリスト, {外したキー: 理由})
    """
    use, skipped = [], {}
    for j, k in enumerate(CHECK_KEYS):
        col = check_matrix[:, j]
        n_ok = int((col == OK).sum())
        n_ng = int((col == NG).sum())
        if k in exclude:
            skipped[k] = f"既定除外（OK {n_ok} / NG {n_ng}）"
        elif min(n_ok, n_ng) < min_minority:
            skipped[k] = f"少数クラスが {min(n_ok, n_ng)} 件（< {min_minority}）"
        else:
            use.append(k)
    return use, skipped


# =============================================================================
# checks の解析
# =============================================================================
def parse_checks(raw):
    """`checks` 列の1セル → 長さ8のベクトル（OK=1.0 / NG=0.0 / 対象外=-1.0）"""
    out = np.full(len(CHECK_KEYS), MASK, dtype=np.float32)
    if raw is None:
        return out
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return out
    try:
        d = json.loads(s)
    except Exception:
        return out
    if not isinstance(d, dict):
        return out
    for j, k in enumerate(CHECK_KEYS):
        v = str(d.get(k, "")).strip()
        if not v:
            continue
        u = v.upper()
        if u.startswith("NG"):
            out[j] = NG
        elif "対象外" in v:
            out[j] = MASK
        elif u.startswith("OK"):
            out[j] = OK
    return out


def build_check_matrix(df, col="checks"):
    """DataFrame → (N, 8) のルーブリック行列"""
    if col not in df.columns:
        return np.full((len(df), len(CHECK_KEYS)), MASK, dtype=np.float32)
    return np.stack([parse_checks(v) for v in df[col].values]).astype(np.float32)


def describe(check_matrix):
    """キーごとの OK / NG / 対象外 件数を返す（診断用）"""
    rows = []
    for j, k in enumerate(CHECK_KEYS):
        col = check_matrix[:, j]
        rows.append((k, int((col == OK).sum()), int((col == NG).sum()),
                     int((col == MASK).sum())))
    return rows


# =============================================================================
# 合成（8軸 → スカラー報酬）
# =============================================================================
# 減点の重み。プロンプトの「評価優先順位（絶対）7段」に対応させる。
#   1 信号現示 → signal（ルール判定に回すので既定では未使用）
#   2 停止位置 → stop_position
#   3 運転整理（発車判断・指令）→ train_interval
#   4 フェーズに対するノッチ操作 → phase
#   5 ノコギリ運転（乗り心地）→ sawtooth
#   6 定時性 / 7 省エネ性 → punctuality_energy
#   勾配は上記を横断する判断材料 → gradient
PENALTY_WEIGHTS = {
    "signal": 1.00,
    "stop_position": 0.60,
    "train_interval": 0.50,
    "phase": 0.40,
    "sawtooth": 0.35,
    "gradient": 0.30,
    "punctuality_energy": 0.20,
}
# 即reward0.0ルール。NG確率がこれを超えたら 0.0 に倒す（プロンプトの規定と同じ扱い）
ZERO_RULE_THRESHOLD = 0.5


def compose_multiplicative(ng_probs, keys, weights=None,
                           zero_threshold=ZERO_RULE_THRESHOLD):
    """各軸のNG確率 → スカラー報酬（乗算型の減点）。

    `reward = Π (1 − w_k · P(NG_k))`。上位項目のNGが効くほど積が小さくなるので、
    「下位が優秀でも上位に問題があれば高評価を与えない」というプロンプトの構造に合う。
    `immediate_zero_rule` は積に入れず、閾値を超えたら 0.0 に倒す上書きとして扱う。

    Args:
        ng_probs: (N, K) 各軸のNG確率
        keys:     長さKのキー名リスト（ng_probs の列に対応）
    """
    weights = weights or PENALTY_WEIGHTS
    ng_probs = np.asarray(ng_probs, dtype=np.float64)
    out = np.ones(len(ng_probs), dtype=np.float64)
    zero_col = None
    for j, k in enumerate(keys):
        if k == "immediate_zero_rule":
            zero_col = j
            continue
        w = float(weights.get(k, 0.0))
        if w <= 0.0:
            continue
        out *= (1.0 - w * np.clip(ng_probs[:, j], 0.0, 1.0))
    out = np.clip(out, 0.0, 1.0)
    if zero_col is not None:
        out = np.where(ng_probs[:, zero_col] >= zero_threshold, 0.0, out)
    return out


def compose_linear(ng_probs, coef, intercept, zero_col=None,
                   zero_threshold=ZERO_RULE_THRESHOLD):
    """学習した線形合成（係数はLLMの reward を教師に最小二乗で求める）。

    乗算型は重みを人が決め打ちするので、LLMの評価尺度とずれる可能性がある。
    こちらは **LLM の reward に合わせて合成を較正する**。
    """
    ng_probs = np.asarray(ng_probs, dtype=np.float64)
    out = ng_probs @ np.asarray(coef, dtype=np.float64) + float(intercept)
    out = np.clip(out, 0.0, 1.0)
    if zero_col is not None:
        out = np.where(ng_probs[:, zero_col] >= zero_threshold, 0.0, out)
    return out


if __name__ == "__main__":
    import glob
    import os
    import pandas as pd
    import config_ymulti as CFG

    files = [f for f in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))
             if not f.endswith("Zone.Identifier")]
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    df = df[df["reward"].notna() & (df["reward"].astype(str) != "")]
    M = build_check_matrix(df)
    print(f"{CFG.TRAIN_CSV_DIR}: {len(df):,} 行")
    print(f"\n{'キー':<22}{'OK':>8}{'NG':>8}{'対象外':>9}{'NG率':>8}")
    print("-" * 56)
    for k, n_ok, n_ng, n_mask in describe(M):
        rate = n_ng / max(n_ok + n_ng, 1)
        print(f"  {k:<20}{n_ok:>8,}{n_ng:>8,}{n_mask:>9,}{rate:>8.1%}")
    use, skipped = trainable_keys(M)
    print(f"\n学習対象 {len(use)} キー: {use}")
    for k, why in skipped.items():
        print(f"  除外 {k}: {why}")
