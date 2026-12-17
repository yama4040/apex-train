# -*- coding: utf-8 -*-
"""
方針A の判定: ルーブリック軸は、スカラー回帰ヘッドに**上乗せの情報**を持つか。

学習結果では
  * 軸ごとの AUC は 0.89〜0.997 と非常に高い（軸は学習しやすい）
  * しかし軸だけから報酬を合成すると既存方式より大幅に悪い

この2つは矛盾しない。「軸は当てられるが、軸は報酬の大きさを決めきれない」だけかもしれない。
そこで **回帰ヘッドの出力に軸を足したら改善するか**（スタッキング）を測る。

  基準   : [回帰ヘッド値, ゲート確率]                  → reward
  比較   : [回帰ヘッド値, ゲート確率, 各軸のNG確率]      → reward

改善しなければ、軸はスカラーヘッドに対して**冗長**であり、方針Aは棄却される。
既存の学習物・プロンプト・LLM評価には一切触れない。
"""
import json
import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

import config_ymulti as CFG
import histogram_loss as hl
import reward_rubric_ymulti as rub
import train_reward_network_ymulti as base
import train_reward_rubric_ymulti as tr

BANDS = [("全体", None),
         ("中間 0.35〜0.65", lambda y: (y >= 0.35) & (y <= 0.65)),
         ("低 0.05〜0.35", lambda y: (y > 0.05) & (y < 0.35)),
         ("高 0.65〜0.95", lambda y: (y > 0.65) & (y < 0.95)),
         ("両端 0.0/1.0", lambda y: (y <= 0.05) | (y >= 0.95))]


def band_mae(y, p, tag):
    row = [tag]
    for _, f in BANDS:
        m = np.ones(len(y), bool) if f is None else f(y)
        row.append(mean_absolute_error(y[m], p[m]) if m.sum() else float("nan"))
    return row


def main():
    man = json.load(open(tr.MANIFEST_PATH, encoding="utf-8"))
    keys = man["check_keys"]
    model = tf.keras.models.load_model(tr.MODEL_PATH, compile=False)
    scaler = joblib.load(tr.SCALER_PATH)

    df, X_state, mode_oh, y, C, _ = tr.load_data(CFG.TRAIN_CSV_DIR)
    _, bin_idx = base.bin_sample_weights(y)
    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, random_state=42, stratify=bin_idx)
    Xtr = np.hstack([scaler.transform(X_state[idx_tr]), mode_oh[idx_tr]]).astype(np.float32)
    Xte = np.hstack([scaler.transform(X_state[idx_te]), mode_oh[idx_te]]).astype(np.float32)
    ytr, yte = y[idx_tr].flatten(), y[idx_te].flatten()

    centers, _w = hl.make_centers()
    Ptr, Pte = model.predict(Xtr, verbose=0), model.predict(Xte, verbose=0)

    def feats(P, with_checks):
        cols = [base.regressor_value(P["reward"], centers), P["gate"].flatten()]
        if with_checks:
            cols += [1.0 - P[f"chk_{k}"].flatten() for k in keys]
        return np.column_stack(cols)

    print("=" * 96)
    print("方針A の判定: 軸はスカラー回帰ヘッドに上乗せの情報を持つか（スタッキング）")
    print("=" * 96)
    print(f"{'構成':<34}" + "".join(f"{n:>16}" for n, _ in BANDS))
    print("-" * 96)
    rows = []
    for tag, wc in [("基準 [回帰ヘッド, ゲート]", False),
                    ("比較 [回帰ヘッド, ゲート, 軸7]", True)]:
        r = Ridge(alpha=1.0).fit(feats(Ptr, wc), ytr)
        p = np.clip(r.predict(feats(Pte, wc)), 0.0, 1.0)
        rows.append(band_mae(yte, p, tag))
        print(f"{tag:<34}" + "".join(f"{v:>16.4f}" for v in rows[-1][1:]))
    print("-" * 96)
    print(f"{'改善幅（負なら軸が効いている）':<34}"
          + "".join(f"{b - a:>16.4f}" for a, b in zip(rows[0][1:], rows[1][1:])))

    n = [int((np.ones(len(yte), bool) if f is None else f(yte)).sum()) for _, f in BANDS]
    print(f"{'テスト行数':<34}" + "".join(f"{v:>16,}" for v in n))

    print("\n" + "=" * 96)
    print("参考: 軸の予測値そのものの分離度（NG確率の平均・真のOK行 vs 真のNG行）")
    print("=" * 96)
    for k in keys:
        j = rub.CHECK_KEYS.index(k)
        m = C[idx_te][:, j] != rub.MASK
        t = C[idx_te][m, j]
        p = 1.0 - Pte[f"chk_{k}"][m].flatten()
        print(f"  {k:<22} 真OK {p[t == rub.OK].mean():.3f} / 真NG {p[t == rub.NG].mean():.3f}"
              f"   差 {p[t == rub.NG].mean() - p[t == rub.OK].mean():+.3f}")


if __name__ == "__main__":
    main()
