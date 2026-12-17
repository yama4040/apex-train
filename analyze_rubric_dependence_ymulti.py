# -*- coding: utf-8 -*-
"""
主問い: **LLMはプロンプトから前後列車の状況を把握し、評価に反映できているか。**

方針Aの多ヘッドNNは、LLMの各軸の判断を状態から AUC 0.89〜0.997 で再現できた。
つまり LLM の判断は「状態の一貫した関数」である。では**その関数は何に依存しているか**。

ここでは学習済みヘッドに対して**特徴量群ごとの並べ替え重要度**を測る。
ある群をシャッフルして AUC が落ちるなら、LLM の判断はその群に依存していたことになる。

  * `train_interval`（列車間隔）の軸が**先行列車の特徴量群**に依存していれば、
    LLM は前後の状況を把握して評価できている
  * 依存していなければ、その軸は名前だけで中身は別物（位置やフェーズの写し）

追加のLLM評価は不要。既存の学習物・プロンプトには触れない。
"""
import json
import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import config_ymulti as CFG
import reward_features_ymulti as rf
import reward_rubric_ymulti as rub
import train_reward_network_ymulti as base
import train_reward_rubric_ymulti as tr

# 状態特徴量を意味のある群にまとめる（前方一致で判定）
GROUPS = {
    "先行列車": ["f_exist", "f_distance", "f_speed", "f_relative_speed",
                 "forward_clear_remaining_time", "forward_observed_delay",
                 "forward_dwell_elapsed", "forward_train_delay",
                 "forward_departed_flag", "standard_headway"],
    "後続列車": ["b_exist", "b_distance", "b_speed", "b_relative_speed"],
    "指令交信": ["dispatch_"],
    "速度と基準": ["speed_limit", "signal_speed", "current_speed", "margin_speed",
                   "margin_signal_speed", "required_speed", "speed_margin_to_required",
                   "target_speed_no_stop", "speed_margin_to_target", "v_std"],
    "停止位置": ["dist_to_next_station", "time_to_next_station", "req_stop_dist",
                 "margin_stop_dist", "dist_to_station_clip"],
    "勾配・惰行": ["current_gradient", "coast_accel", "power_accel", "coast_reachable",
                   "coast_arrival_speed", "next_limit_", "next_gradient_"],
    "駅停車": ["is_dwelling", "dwell_", "time_to_stop_limit", "clear_minus_reach"],
    "ノッチ保持": ["hold_coast", "hold_accel", "hold_decel", "prev_notch_duration",
                   "hunting_score"],
    "ノッチ種別": ["current_notch_", "prev_notch_惰行", "prev_notch_力行", "prev_notch_ブレーキ"],
    "遅延・通算": ["delay", "total_delay", "stations_remaining", "total_remaining_"],
    "フェーズ": ["phase_"],
}


def group_columns(state_cols):
    """群名 → 列インデックス（状態特徴量のみ。モードone-hotは末尾に別途）"""
    out = {}
    for g, pats in GROUPS.items():
        cols = [i for i, c in enumerate(state_cols)
                if any(c == p or c.startswith(p) for p in pats)]
        if cols:
            out[g] = cols
    covered = {i for v in out.values() for i in v}
    rest = [i for i in range(len(state_cols)) if i not in covered]
    assert not rest, f"群に振り分けられなかった列があります: {[state_cols[i] for i in rest]}"
    return out


def main(n_repeat=5, seed=0):
    man = json.load(open(tr.MANIFEST_PATH, encoding="utf-8"))
    keys, state_cols = man["check_keys"], man["state_cols"]
    model = tf.keras.models.load_model(tr.MODEL_PATH, compile=False)
    scaler = joblib.load(tr.SCALER_PATH)

    df, X_state, mode_oh, y, C, _ = tr.load_data(CFG.TRAIN_CSV_DIR)
    _, bin_idx = base.bin_sample_weights(y)
    idx = np.arange(len(y))
    _, idx_te = train_test_split(idx, test_size=0.2, random_state=42, stratify=bin_idx)
    Xs, mo, Cte = X_state[idx_te], mode_oh[idx_te], C[idx_te]

    groups = group_columns(state_cols)
    groups["モード"] = None            # モードone-hot（状態の後ろに連結されている）
    rng = np.random.default_rng(seed)

    def predict(Xs_, mo_):
        X = np.hstack([scaler.transform(Xs_), mo_]).astype(np.float32)
        return model.predict(X, verbose=0)

    P0 = predict(Xs, mo)
    base_auc = {}
    for k in keys:
        j = rub.CHECK_KEYS.index(k)
        m = Cte[:, j] != rub.MASK
        base_auc[k] = roc_auc_score(Cte[m, j], P0[f"chk_{k}"][m].flatten())

    print("=" * 104)
    print("特徴量群ごとの並べ替え重要度（AUC の低下量。大きいほどその群に依存している）")
    print("=" * 104)
    names = list(groups.keys())
    print(f"{'軸':<21}{'AUC':>7}" + "".join(f"{n:>10}" for n in names))
    print("-" * 104)
    drops = {k: {} for k in keys}
    for g, cols in groups.items():
        acc = {k: [] for k in keys}
        for _ in range(n_repeat):
            Xs2, mo2 = Xs.copy(), mo.copy()
            perm = rng.permutation(len(Xs2))
            if cols is None:
                mo2 = mo2[perm]
            else:
                Xs2[:, cols] = Xs2[perm][:, cols]
            P = predict(Xs2, mo2)
            for k in keys:
                j = rub.CHECK_KEYS.index(k)
                m = Cte[:, j] != rub.MASK
                acc[k].append(roc_auc_score(Cte[m, j], P[f"chk_{k}"][m].flatten()))
        for k in keys:
            drops[k][g] = base_auc[k] - float(np.mean(acc[k]))
    for k in keys:
        print(f"  {k:<19}{base_auc[k]:>7.3f}"
              + "".join(f"{drops[k][g]:>10.3f}" for g in names))

    print("\n" + "=" * 104)
    print("主問いの判定: 各軸が『先行列車』群にどれだけ依存しているか")
    print("=" * 104)
    order = sorted(keys, key=lambda k: -drops[k]["先行列車"])
    for k in order:
        d = drops[k]["先行列車"]
        top = max(d and drops[k], key=lambda g: drops[k][g])
        print(f"  {k:<21} 先行列車の寄与 {d:+.3f}   （最大寄与の群: {top} {drops[k][top]:+.3f}）")
    if "後続列車" in drops[keys[0]]:
        print(f"\n  ※ 後続列車群は現在すべて既定値（後続なし）なので、寄与は 0 付近が正常です")


def reward_dependence(n_repeat=5, seed=0):
    """**DQNが実際に受け取る reward** が前後列車の情報に依存しているかを測る。

    軸（checks）ではなく reward ヘッドの期待値で評価する。指標は MAE の増加量。
    全行と、**先行が次駅に停車して塞いでいる行**の2つで測る。後者に効果が集中するなら、
    全行での測定は薄まって過小評価になる。
    """
    import histogram_loss as hl
    from sklearn.metrics import mean_absolute_error
    man = json.load(open(tr.MANIFEST_PATH, encoding="utf-8"))
    state_cols = man["state_cols"]
    model = tf.keras.models.load_model(tr.MODEL_PATH, compile=False)
    scaler = joblib.load(tr.SCALER_PATH)
    df, X_state, mode_oh, y, C, _ = tr.load_data(CFG.TRAIN_CSV_DIR)
    _, bin_idx = base.bin_sample_weights(y)
    _, idx_te = train_test_split(np.arange(len(y)), test_size=0.2,
                                 random_state=42, stratify=bin_idx)
    Xs, mo, yte = X_state[idx_te], mode_oh[idx_te], y[idx_te].flatten()
    dwell_col = state_cols.index("forward_dwell_elapsed")
    blocking = Xs[:, dwell_col] > 0.0

    centers, _w = hl.make_centers()
    groups = group_columns(state_cols)
    groups["モード"] = None
    rng = np.random.default_rng(seed)

    def pred(Xs_, mo_):
        X = np.hstack([scaler.transform(Xs_), mo_]).astype(np.float32)
        return base.regressor_value(model.predict(X, verbose=0)["reward"], centers)

    p0 = pred(Xs, mo)
    subsets = [("全行", np.ones(len(Xs), bool)), ("先行が塞いでいる行", blocking)]
    print("\n" + "=" * 104)
    print("reward ヘッド（DQNが受け取る値）の依存性 … MAE の増加量（大きいほど依存）")
    print("=" * 104)
    for tag, m in subsets:
        print(f"\n  【{tag}】 n={int(m.sum()):,}  基準MAE {mean_absolute_error(yte[m], p0[m]):.4f}")
        res = {}
        for g, cols in groups.items():
            acc = []
            for _ in range(n_repeat):
                Xs2, mo2 = Xs.copy(), mo.copy()
                perm = rng.permutation(len(Xs2))
                if cols is None:
                    mo2 = mo2[perm]
                else:
                    Xs2[:, cols] = Xs2[perm][:, cols]
                acc.append(mean_absolute_error(yte[m], pred(Xs2, mo2)[m]))
            res[g] = float(np.mean(acc)) - mean_absolute_error(yte[m], p0[m])
        for g, v in sorted(res.items(), key=lambda kv: -kv[1]):
            mark = "  ←前後列車" if g in ("先行列車", "後続列車") else ""
            print(f"    {g:<12}{v:+.4f}{mark}")


if __name__ == "__main__":
    main()
    reward_dependence()
