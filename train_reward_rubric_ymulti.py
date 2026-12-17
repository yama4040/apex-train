# -*- coding: utf-8 -*-
"""
方針A: ルーブリック多ヘッド報酬NNの学習（**新規。既存の学習物には一切触れない**）。

既存 `train_reward_network_ymulti.py` は LLM 応答の `reward`（スカラー1点）だけを学習し、
`checks`（8軸の OK/NG/対象外）を捨てている。本スクリプトは共有トランクの上に
**軸ごとの二値ヘッド**を載せ、`checks` を学習対象に加える。

  * 追加のLLM評価は **不要**（`checks` は既に全行に入っている）
  * プロンプト・LLMへの問い方は **変更しない**
  * 成果物は `direct_reward_rubric_*_ymulti.*` に分離する（既存4点は上書きしない）

【なぜ効くと考えるか】
スカラーの反復誤差は σ=0.145 で、中間値 0.4〜0.6 の一致率は 14.3%（両端は100%）。
つまり「判断が要る局面」でラベルが壊れており、報酬NNの MAE 0.0880 はその床に達している。
`checks` は OK/NG の二値なので中間値の曖昧さが構造的に無く、別の学習信号になりうる。

【評価のしかた】
  (1) 軸ごとの学習しやすさ（AUC・正解率）
  (2) 合成報酬 vs 既存方式（ゲート＋回帰）の MAE を**同一分割**で比較
  (3) 合成は2種類を比べる
        乗算型 … 優先順位から決め打ちした重みで減点を掛ける
        線形型 … LLMの reward を教師に係数を最小二乗で較正する
"""
import os
import json
import glob
import argparse
import datetime

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense, BatchNormalization, Activation, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, mean_absolute_error

import config_ymulti as CFG
import reward_features_ymulti as rf
import reward_rubric_ymulti as rub
import histogram_loss as hl
import train_reward_network_ymulti as base   # 既存のユーティリティを**読むだけ**

MODEL_PATH = "direct_reward_rubric_model_ymulti.h5"
SCALER_PATH = "direct_reward_rubric_scaler_ymulti.pkl"
MANIFEST_PATH = "direct_reward_rubric_manifest_ymulti.json"
ZERO_THRESHOLD = 0.05             # 「reward=0.0」とみなす閾値（既存と同値）


# =============================================================================
# 損失
# =============================================================================
def masked_bce(pos_weight=1.0):
    """対象外（y=-1）を損失から外す二値交差エントロピー。

    軸によって NG が 2.9%〜59.7% と偏るため、少数クラスに `pos_weight` を掛ける。
    """
    pw = float(pos_weight)

    def loss(y_true, y_pred):
        mask = tf.cast(y_true >= 0.0, tf.float32)
        yt = tf.clip_by_value(y_true, 0.0, 1.0)
        eps = 1e-7
        p = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        # y=1(OK) 側を pw 倍する（NG が少数のキーでは pw<1 になる）
        w = yt * pw + (1.0 - yt)
        bce = -(yt * tf.math.log(p) + (1.0 - yt) * tf.math.log(1.0 - p)) * w
        return tf.reduce_sum(bce * mask) / (tf.reduce_sum(mask) + 1e-6)
    return loss


# =============================================================================
# モデル
# =============================================================================
def build_multihead(input_dim, n_centers, check_keys):
    """共有トランク ＋（報酬ヘッド / ゲートヘッド / 軸ごとの二値ヘッド）"""
    reg = l2(1e-4)
    inp = Input(shape=(input_dim,), name="state")
    x = Dense(128, kernel_regularizer=reg)(inp)
    x = BatchNormalization()(x); x = Activation("relu")(x); x = Dropout(0.3)(x)
    x = Dense(64, kernel_regularizer=reg)(x)
    x = BatchNormalization()(x); x = Activation("relu")(x); x = Dropout(0.2)(x)
    x = Dense(32, kernel_regularizer=reg)(x)
    x = BatchNormalization()(x); x = Activation("relu")(x); x = Dropout(0.1)(x)
    trunk = x

    outs = {"reward": Dense(n_centers, activation="softmax", name="reward")(trunk),
            "gate": Dense(1, activation="sigmoid", name="gate")(trunk)}
    for k in check_keys:
        outs[f"chk_{k}"] = Dense(1, activation="sigmoid", name=f"chk_{k}")(trunk)
    return Model(inp, outs)


# =============================================================================
# データ
# =============================================================================
def load_data(csv_dir):
    files = [f for f in glob.glob(os.path.join(csv_dir, "*.csv"))
             if not f.endswith("Zone.Identifier")]
    dfs = []
    for p in files:
        d = pd.read_csv(p, encoding="utf-8-sig")
        if "reward" not in d.columns:
            continue
        d = d[d["reward"].notna() & (d["reward"].astype(str) != "")]
        if len(d):
            d["_src"] = os.path.basename(p)
            dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    if "mode" not in df.columns:
        df["mode"] = "normal"
    df["mode"] = df["mode"].fillna("normal").replace("", "normal")

    X_state, state_cols = rf.build_state_matrix(df)
    mode_oh = np.stack([rf.mode_to_onehot(m) for m in df["mode"]]).astype(np.float32)
    y = df["reward"].astype(np.float32).values.reshape(-1, 1)
    C = rub.build_check_matrix(df)
    return df, X_state, mode_oh, y, C, state_cols


def main(csv_dir=CFG.TRAIN_CSV_DIR, epochs=300, batch_size=256,
         check_loss_weight=0.5, include_signal=False, seed=42):
    print("=" * 78)
    print("方針A: ルーブリック多ヘッド報酬NN（既存の学習物は上書きしません）")
    print("=" * 78)
    df, X_state, mode_oh, y, C, state_cols = load_data(csv_dir)
    n = len(df)
    has_checks = (C != rub.MASK).any(axis=1)
    print(f"合計 {n:,} 行 / うち checks を持つ行 {int(has_checks.sum()):,} "
          f"({has_checks.mean():.1%})")
    print("  checks 無しの内訳:",
          dict(df.loc[~has_checks, "_src"].value_counts().head(3)))

    exclude = () if include_signal else rub.EXCLUDE_KEYS
    keys, skipped = rub.trainable_keys(C, exclude=exclude)
    print(f"\n学習する軸 {len(keys)}: {keys}")
    for k, why in skipped.items():
        print(f"  除外 {k}: {why}")

    # ---- 分割（既存と同じ stratify・同じ random_state で比較可能にする）--------
    _, bin_idx = base.bin_sample_weights(y)
    idx = np.arange(n)
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, random_state=seed,
                                      stratify=bin_idx)
    scaler = StandardScaler()
    Xtr = np.hstack([scaler.fit_transform(X_state[idx_tr]), mode_oh[idx_tr]]).astype(np.float32)
    Xte = np.hstack([scaler.transform(X_state[idx_te]), mode_oh[idx_te]]).astype(np.float32)
    y_tr, y_te = y[idx_tr], y[idx_te]
    C_tr, C_te = C[idx_tr], C[idx_te]
    print(f"\n学習 {len(idx_tr):,} 行 / テスト {len(idx_te):,} 行")

    # ---- 教師 -------------------------------------------------------------
    centers, width = hl.make_centers()
    sigma = width * hl.DEFAULT_SIGMA_RATIO
    t_tr = hl.gaussian_bin_targets(y_tr.flatten(), centers, width, sigma)
    t_te = hl.gaussian_bin_targets(y_te.flatten(), centers, width, sigma)
    g_tr = (y_tr.flatten() <= ZERO_THRESHOLD).astype(np.float32).reshape(-1, 1)
    g_te = (y_te.flatten() <= ZERO_THRESHOLD).astype(np.float32).reshape(-1, 1)

    targets_tr = {"reward": t_tr, "gate": g_tr}
    targets_te = {"reward": t_te, "gate": g_te}
    losses = {"reward": "categorical_crossentropy", "gate": "binary_crossentropy"}
    lw = {"reward": 1.0, "gate": 0.5}
    for k in keys:
        j = rub.CHECK_KEYS.index(k)
        targets_tr[f"chk_{k}"] = C_tr[:, j].reshape(-1, 1)
        targets_te[f"chk_{k}"] = C_te[:, j].reshape(-1, 1)
        col = C_tr[:, j]
        n_ok, n_ng = int((col == rub.OK).sum()), int((col == rub.NG).sum())
        pw = (n_ng / max(n_ok, 1)) if n_ok else 1.0     # OK側を減らして釣り合わせる
        losses[f"chk_{k}"] = masked_bce(pos_weight=max(pw, 1e-3))
        lw[f"chk_{k}"] = check_loss_weight

    model = build_multihead(Xtr.shape[1], len(centers), keys)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0),
                  loss=losses, loss_weights=lw)
    print(f"\n入力 {Xtr.shape[1]} 次元 / ヘッド {len(losses)} 本 "
          f"(reward + gate + 軸{len(keys)})")

    hist = model.fit(Xtr, targets_tr, validation_data=(Xte, targets_te),
                     epochs=epochs, batch_size=batch_size, verbose=0,
                     callbacks=[EarlyStopping(patience=30, restore_best_weights=True,
                                              monitor="val_loss"),
                                ReduceLROnPlateau(patience=12, factor=0.5, min_lr=1e-5)])
    print(f"学習終了（{len(hist.history['loss'])} エポック）")

    # =========================================================================
    # 評価
    # =========================================================================
    P = model.predict(Xte, verbose=0)
    print("\n" + "=" * 78)
    print("① 軸ごとの学習しやすさ（対象外を除いたテスト行で評価）")
    print("=" * 78)
    print(f"{'軸':<22}{'評価行':>8}{'NG率':>8}{'AUC':>8}{'正解率':>8}")
    print("-" * 56)
    auc_rows = []
    for k in keys:
        j = rub.CHECK_KEYS.index(k)
        m = C_te[:, j] != rub.MASK
        yt = C_te[m, j]
        yp = P[f"chk_{k}"][m].flatten()
        if len(np.unique(yt)) < 2:
            print(f"  {k:<20}{int(m.sum()):>8}{'-':>8}{'-':>8}{'-':>8}")
            continue
        auc = roc_auc_score(yt, yp)
        acc = ((yp >= 0.5).astype(float) == yt).mean()
        ngr = (yt == rub.NG).mean()
        auc_rows.append((k, int(m.sum()), ngr, auc, acc))
        print(f"  {k:<20}{int(m.sum()):>8,}{ngr:>8.1%}{auc:>8.3f}{acc:>8.1%}")

    # ---- 合成 --------------------------------------------------------------
    ng_tr = np.column_stack([1.0 - model.predict(Xtr, verbose=0)[f"chk_{k}"].flatten()
                             for k in keys])
    ng_te = np.column_stack([1.0 - P[f"chk_{k}"].flatten() for k in keys])
    zero_col = keys.index("immediate_zero_rule") if "immediate_zero_rule" in keys else None

    r_mult = rub.compose_multiplicative(ng_te, keys)
    ridge = Ridge(alpha=1.0).fit(ng_tr, y_tr.flatten())
    r_lin = rub.compose_linear(ng_te, ridge.coef_, ridge.intercept_, zero_col)

    # 既存方式（ゲート＋HL-Gaussian期待値）を同じモデルの該当ヘッドで再現
    reg_val = base.regressor_value(P["reward"], centers)
    gate_p = P["gate"].flatten()
    r_base = np.where(gate_p >= 0.5, 0.0, reg_val)

    print("\n" + "=" * 78)
    print("② 合成方式ごとの MAE（同一テスト分割）")
    print("=" * 78)
    yte = y_te.flatten()
    for name, pred in [("既存方式（ゲート＋回帰ヘッド）", r_base),
                       ("ルーブリック 乗算型", r_mult),
                       ("ルーブリック 線形型（較正あり）", r_lin),
                       ("線形型 × 回帰ヘッドの平均", (r_lin + r_base) / 2.0)]:
        mae = mean_absolute_error(yte, pred)
        # 中間ラベル（判断が要る局面）だけの MAE も出す
        mid = (yte >= 0.35) & (yte <= 0.65)
        mae_mid = mean_absolute_error(yte[mid], pred[mid]) if mid.sum() else float("nan")
        ends = (yte <= 0.05) | (yte >= 0.95)
        mae_end = mean_absolute_error(yte[ends], pred[ends]) if ends.sum() else float("nan")
        print(f"  {name:<32} 全体 {mae:.4f} / 中間0.35〜0.65 {mae_mid:.4f} "
              f"/ 両端 {mae_end:.4f}")
    print(f"  （参考）中間ラベルのテスト行数 {int(((yte>=0.35)&(yte<=0.65)).sum()):,} / "
          f"両端 {int((((yte<=0.05)|(yte>=0.95))).sum()):,}")

    # =========================================================================
    # 保存（既存の成果物とは別名）
    # =========================================================================
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    manifest = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "note": "方針A: ルーブリック多ヘッド。既存 direct_reward_*_ymulti.* とは別系統。",
        "state_cols": state_cols,
        "mode_classes": rf.MODE_CLASSES,
        "check_keys": keys,
        "regressor_head": hl.head_manifest(),
        "composition": {
            "multiplicative_weights": rub.PENALTY_WEIGHTS,
            "linear_coef": ridge.coef_.tolist(),
            "linear_intercept": float(ridge.intercept_),
            "zero_rule_threshold": rub.ZERO_RULE_THRESHOLD,
        },
        "metrics": {k: {"n": nn, "ng_rate": float(r), "auc": float(a), "acc": float(ac)}
                    for k, nn, r, a, ac in auc_rows},
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n保存: {MODEL_PATH} / {SCALER_PATH} / {MANIFEST_PATH}")
    print("（既存の direct_reward_{model,gate,scaler,manifest}_ymulti.* は変更していません）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default=CFG.TRAIN_CSV_DIR)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--check-loss-weight", type=float, default=0.5)
    ap.add_argument("--include-signal", action="store_true",
                    help="NGが14件しかない signal も学習対象に含める")
    a = ap.parse_args()
    main(a.csv_dir, a.epochs, a.batch_size, a.check_loss_weight, a.include_signal)
