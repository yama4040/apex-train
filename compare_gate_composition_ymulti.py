# -*- coding: utf-8 -*-
"""報酬NNの **ゲート合成方式（soft / hard）× ラベル重み（現行 / LDS）** の4通りを比較する。

既存スクリプトは一切変更しない。`train_reward_network_ymulti.py` と
`compare_reward_models_ymulti.py` から関数を **import して再利用するだけ**で、
本番の成果物（`direct_reward_model_ymulti.h5` 等）も上書きしない。

---------------------------------------------------------------------------
【最重要】hard にしても「学習」は1ミリも変わらない
---------------------------------------------------------------------------
現行は2段構成（ゲート分類器 ＋ 非0.0のみの回帰器）で、

    ゲート : 全行 × 「reward≤0.05 か否か」の binary_crossentropy
    回帰器 : 非0.0の行のみ × HL-Gaussian の categorical_crossentropy

のどちらの損失にも **合成の式が入っていない**。soft / hard は
「学習済みの2つの出力をどう読み出すか」だけの違いなので、

    soft版と hard版は **完全に同一の重み** になる（学習曲線も同一）。

したがって本スクリプトは**重みを学習し直さず**、同じ重みを2通りに読み出して比較する。
学習が必要なのは「ラベル重み（現行 / LDS）」の軸だけで、そちらは
`compare_reward_models_ymulti.py` が既に学習済みなら再利用する。

    合成方式        読み出し
    ------------   --------------------------------------------------
    soft（現行）    value = (1 − min(gate, GATE_MAX_PROB)) × reg
    soft999        value = (1 − min(gate, 0.999)) × reg   ※上限の副作用を外したもの
    hard           value = 0.0 if gate ≥ 閾値 else reg

hard には **閾値という自由なパラメータ**が1つある（既存実装は0.5固定）。
これは学習ではなく検証データで選ぶべき量なので、閾値を振ったスイープ図も出す。

---------------------------------------------------------------------------
比較する構成（既定4つ）
---------------------------------------------------------------------------
  soft_current   現行モデル（本番の学習済み重み）× soft＋上限0.9      ← 比較の基準
  soft_lds       LDS重みで学習した重み           × soft＋上限0.9      ← 比較の基準
  hard_current   現行モデルと**同じ重み**        × hard 閾値0.5
  hard_lds       LDSの重みと**同じ重み**         × hard 閾値0.5

`--with-soft999` を付けると soft＋上限0.999 の2つも並ぶ。

---------------------------------------------------------------------------
出力（既定 `reward_model_compare_ymulti/composition/`）
---------------------------------------------------------------------------
  heatmap_<名前>.png        縦=LLMラベル / 横=NN出力（構成ごとに別ファイル）
  distribution_all.png      **1枚にまとめた棒グラフ**（LLM＋各構成の件数を0.1刻みで並置）
  gate_threshold_sweep.png  hard の閾値を振ったときのMAE・0.0再現率・リーク率
  metrics.csv               比較表
  per_label_mae.csv         ラベル別の件数・平均予測・MAE・同一ビン再現率
  gate_threshold_sweep.csv  スイープの生数値
  action_tie.csv            （--run 指定時）DQNが訪れた状態で3ノッチが同値になる割合

使い方:
    uv run python compare_gate_composition_ymulti.py
    uv run python compare_gate_composition_ymulti.py --with-soft999
    uv run python compare_gate_composition_ymulti.py --hard-threshold 0.4
    uv run python compare_gate_composition_ymulti.py --run data_ymulti/20260915022118 --cycle 9900
    uv run python compare_gate_composition_ymulti.py --retrain-lds     # LDS重みを学習し直す
"""
import os
import json
import glob
import argparse

import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config_ymulti as CFG
import reward_features_ymulti as rf
import histogram_loss as hl
import train_reward_network_ymulti as trnn          # ← 読み取り専用
import compare_reward_models_ymulti as cmp_models   # ← 読み取り専用

np.random.seed(42)
tf.random.set_seed(42)

OUT_DIR = os.path.join(cmp_models.OUT_DIR, "composition")
GRID = trnn.GRID
ZERO_THRESHOLD = trnn.ZERO_THRESHOLD

COLORS = {
    "soft_current":    "#1f77b4",
    "soft_lds":        "#2ca02c",
    "hard_current":    "#d62728",
    "hard_lds":        "#9467bd",
    "soft999_current": "#17becf",
    "soft999_lds":     "#8c564b",
}


# =====================================================================
# 重みの調達（学習済みがあれば再学習しない）
# =====================================================================
def load_weight_source(src, data, retrain_lds=False, epochs=500, lds_ks=5, lds_sigma=1.0):
    """重みの出どころ（current / lds）から gate・regressor・centers・評価用入力を返す。

    current … 本番の学習済みモデル（`direct_reward_*_ymulti.*`）をそのまま読む。
    lds     … `reward_model_compare_ymulti/models/lds/` を読む。無ければその場で学習する。
    """
    if src == "current":
        with open(CFG.REWARD_MANIFEST_PATH, encoding="utf-8") as f:
            info = json.load(f)
        if info.get("state_feature_cols") != data["state_cols"]:
            raise ValueError("本番マニフェストの状態特徴量列が現在のデータと一致しません。")
        scaler = joblib.load(CFG.REWARD_SCALER_PATH)
        seen = int(getattr(scaler, "n_samples_seen_", -1))
        if seen != len(data["y_tr"]):
            print(f"  [警告] 本番モデルの学習行数 {seen} が今回の学習分割 {len(data['y_tr'])} と違います。"
                  f"テスト分割の一部を学習に見ている可能性があります。")
        else:
            print(f"  学習行数 {seen} が今回の分割と一致 → テスト分割の汚染なし")
        centers = np.asarray(info["regressor_head"]["centers"], dtype=np.float64)
        gate = tf.keras.models.load_model(CFG.REWARD_GATE_PATH, compile=False)
        model = tf.keras.models.load_model(CFG.REWARD_MODEL_PATH, compile=False)
        X = np.hstack([scaler.transform(data["Xs_te"]), data["mo_te"]]).astype(np.float32)
        return gate, model, centers, X, "本番の学習済みモデル"

    # --- lds ---
    d = cmp_models._model_dir("lds")
    if (not retrain_lds) and os.path.exists(os.path.join(d, "manifest.json")):
        print(f"  学習済みを再利用: {d}/")
        gate, model, centers, _ = cmp_models.load_saved_variant("lds")
        return gate, model, centers, data["Xte"], "compare_reward_models_ymulti の学習済み"

    print("  学習済みが無いので LDS 重みで学習します（時間がかかります）")
    spec = cmp_models.variant_specs(hl.DEFAULT_SIGMA_RATIO)["lds"]
    gate, model, centers, hist = cmp_models.fit_variant(
        "lds", spec, data, epochs, lds_ks, lds_sigma)
    trnn.plot_curve(hist, os.path.join(OUT_DIR, "curve_lds.png"), "hl_gauss")
    with open(os.path.join(OUT_DIR, "curve_lds_history.json"), "w", encoding="utf-8") as f:
        json.dump({k: [float(x) for x in v] for k, v in hist.history.items()}, f)
    return gate, model, centers, data["Xte"], "このスクリプトで学習"


# =====================================================================
# 合成
# =====================================================================
def compose(kind, gate_prob, reg, hard_threshold=0.5, cap=None):
    """合成方式ごとの読み出し。`direct_reward_predictor_ymulti` と同じ式。"""
    if kind == "soft":
        c = trnn.GATE_MAX_PROB if cap is None else cap
        return (1.0 - np.minimum(gate_prob, c)) * reg
    if kind == "hard":
        return np.where(gate_prob >= hard_threshold, 0.0, reg)
    raise ValueError(kind)


# =====================================================================
# 指標
# =====================================================================
def evaluate(name, label, y_true, pred, reg, is_dwell_te):
    y = np.asarray(y_true, dtype=np.float64).flatten()
    p = np.asarray(pred, dtype=np.float64).flatten()
    ti, pi = trnn._to_grid_index(y), trnn._to_grid_index(p)
    zm = y <= ZERO_THRESHOLD
    slope, intercept = np.polyfit(y, p, 1)
    top = y >= 0.95
    # ラベル別MAEの単純平均（多数派に支配されない指標）
    bal = np.mean([np.abs(p[ti == b] - y[ti == b]).mean() for b in range(11) if (ti == b).any()])
    return {
        "config": name,
        "label": label,
        "MAE": float(np.abs(p - y).mean()),
        "balanced_MAE": float(bal),
        "MAE_ラベル0.0": float(np.abs(p[zm] - y[zm]).mean()) if zm.any() else np.nan,
        "MAE_非0.0": float(np.abs(p[~zm] - y[~zm]).mean()) if (~zm).any() else np.nan,
        "MAE_駅停車中": (float(np.abs(p[is_dwell_te] - y[is_dwell_te]).mean())
                     if is_dwell_te.any() else np.nan),
        "0.0出力件数": int((pi == 0).sum()),
        "0.0再現率%": float((pi[zm] == 0).mean() * 100.0) if zm.any() else np.nan,
        "0.0リーク率%": float((p[zm] > 0.25).mean() * 100.0) if zm.any() else np.nan,
        "一致率_同一ビン%": float((ti == pi).mean() * 100.0),
        "一致率_±0.1以内%": float((np.abs(ti - pi) <= 1).mean() * 100.0),
        "校正_傾き": float(slope),
        "校正_切片": float(intercept),
        "std比_予測/ラベル": float(p.std() / y.std()),
        "相関r": float(np.corrcoef(y, p)[0, 1]),
        "ラベル1.0_平均予測": float(p[top].mean()) if top.any() else np.nan,
        "1.0出力件数": int((pi == 10).sum()),
    }


def per_label_rows(name, y_true, pred):
    y = np.asarray(y_true, dtype=np.float64).flatten()
    p = np.asarray(pred, dtype=np.float64).flatten()
    ti, pi = trnn._to_grid_index(y), trnn._to_grid_index(p)
    out = []
    for b in range(11):
        m = ti == b
        if not m.any():
            continue
        out.append({"config": name, "ラベル": float(GRID[b]), "件数": int(m.sum()),
                    "平均予測": float(p[m].mean()),
                    "MAE": float(np.abs(p[m] - y[m]).mean()),
                    "同一ビン再現率%": float((pi[m] == b).mean() * 100.0)})
    return out


# =====================================================================
# 図
# =====================================================================
def plot_distribution_all(y_true, preds, labels, path):
    """LLMラベル + 各構成の出力件数を0.1刻みで **1枚に** 並べた棒グラフ。"""
    jp = trnn._jp_font()
    names = list(preds.keys())
    tc = np.bincount(trnn._to_grid_index(y_true), minlength=11)
    cnt = {n: np.bincount(trnn._to_grid_index(preds[n]), minlength=11) for n in names}
    nbar = 1 + len(names)
    x = np.arange(11); tw = 0.86; w = tw / nbar
    fig, ax = plt.subplots(figsize=(max(14, 1.2 * nbar + 9), 6.4), dpi=160)
    ax.bar(x - tw / 2 + w / 2, tc, width=w, color="0.45", edgecolor="black", linewidth=0.4,
           label="LLMの評価ラベル" if jp else "LLM label")
    for i, n in enumerate(names):
        ax.bar(x - tw / 2 + w / 2 + (i + 1) * w, cnt[n], width=w,
               color=COLORS.get(n), edgecolor="black", linewidth=0.4, alpha=0.92,
               label=labels[n] if jp else n)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:.1f}" for v in GRID])
    ax.set_xlabel("報酬の値（0.1刻み）" if jp else "Reward value (0.1 step)")
    ax.set_ylabel("件数" if jp else "Count")
    ax.set_title(("報酬の分布: LLMラベル vs ゲート合成方式 × ラベル重み（同一テスト分割 %d 行）"
                  % len(y_true)) if jp else "Reward distribution (n=%d)" % len(y_true), fontsize=12)
    ax.legend(ncol=2, fontsize=9); ax.grid(axis="y", ls="--", alpha=0.6)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)
    print(f"[保存] {path}")
    print("\n=== 報酬の分布（テスト分割・0.1刻み・件数）===")
    hdr = "   値  |    LLM " + "".join(f"| {n[:12]:>12} " for n in names)
    print(hdr); print("-" * len(hdr))
    for b in range(11):
        print(f"  {GRID[b]:.1f} | {tc[b]:6d} " + "".join(f"| {cnt[n][b]:12d} " for n in names))


def plot_threshold_sweep(y_true, sources, path, csv_path):
    """hard の閾値を振ったときの MAE・0.0再現率・0.0リーク率。

    hard は閾値が自由パラメータなので、0.5 が最適とは限らない。
    「学習では決まらないので検証データで選ぶ」ことを可視化する。
    """
    jp = trnn._jp_font()
    y = np.asarray(y_true).flatten()
    zm = y <= ZERO_THRESHOLD
    thrs = np.round(np.arange(0.05, 0.96, 0.05), 2)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    rows = []
    for src, (gp, reg) in sources.items():
        mae, rec, leak = [], [], []
        for t in thrs:
            v = compose("hard", gp, reg, hard_threshold=t)
            mae.append(np.abs(v - y).mean())
            rec.append((trnn._to_grid_index(v)[zm] == 0).mean() * 100.0)
            leak.append((v[zm] > 0.25).mean() * 100.0)
            rows.append({"重み": src, "閾値": float(t), "MAE": float(mae[-1]),
                         "0.0再現率%": float(rec[-1]), "0.0リーク率%": float(leak[-1])})
        c = COLORS.get(f"hard_{src}")
        for ax, ys in zip(axes, (mae, rec, leak)):
            ax.plot(thrs, ys, marker="o", ms=3.5, color=c, label=f"{src}")
        best = thrs[int(np.argmin(mae))]
        axes[0].axvline(best, color=c, ls=":", lw=1.0)
        print(f"  [{src}] MAE最小の閾値 = {best:.2f}（MAE {min(mae):.4f}）"
              f" / 閾値0.5のMAE {mae[list(thrs).index(0.5)]:.4f}")
    for ax, t in zip(axes, (("MAE（低いほど良い）" if jp else "MAE"),
                            ("ラベル0.0を0.0と出せた割合 %" if jp else "0.0 recall %"),
                            ("ラベル0.0で0.25超を出した割合 %" if jp else "0.0 leak %"))):
        ax.set_xlabel("hard の閾値" if jp else "hard threshold"); ax.set_title(t, fontsize=11)
        ax.grid(ls="--", alpha=0.6); ax.legend(fontsize=9)
    axes[0].axvline(0.5, color="0.3", ls="--", lw=1.0,
                    label="既存実装 0.5" if jp else "current 0.5")
    axes[0].legend(fontsize=9)
    fig.suptitle("hard 合成の閾値スイープ（学習では決まらない自由パラメータ）" if jp
                 else "hard threshold sweep", fontsize=12)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)
    print(f"[保存] {path}")
    import pandas as pd
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[保存] {csv_path}")


# =====================================================================
# DQNが訪れた状態での「3ノッチが同値になる割合」
# =====================================================================
def action_tie_check(run, cycle, sources, hard_threshold, csv_path, cap999=False):
    """hard で「3ノッチ全部が報酬0.0で並ぶ」状態がどれだけ出るかを実測する。

    Tester出力CSVの先頭54列は `rf.RAW_COLS` と一致するので、各行の `current_notch` を
    3ノッチに差し替えて特徴量を作り直し、行動間で報酬がどれだけ割れるかを見る。
    報酬が3行動で同値だと、その1ステップでは報酬が行動を区別できない
    （TASC上書きや停車中の惰行/待機と同じ構造）。
    """
    import pandas as pd
    files = [f for f in sorted(glob.glob(os.path.join(run, f"{cycle}_*.csv")))
             if "_meta" not in f]
    if not files:
        print(f"[注意] {run} に cycle {cycle} のCSVがありません。行動同値の検査は省略します。")
        return
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig").reindex(columns=rf.RAW_COLS) for f in files],
                   ignore_index=True)
    print(f"\n=== 行動の区別（DQNが訪れた {len(df)} 状態・{len(files)} ケース）===")
    notches = sorted(df["current_notch"].dropna().unique().tolist())
    rows = []
    for src, (gate, model, centers, scaler_X) in sources.items():
        G, R = [], []
        for n in notches:
            d2 = df.copy(); d2["current_notch"] = n
            d2["mode"] = [rf.decide_mode(r) for _, r in d2.iterrows()]
            Xs, _ = rf.build_state_matrix(d2)
            mo = np.stack([rf.mode_to_onehot(m) for m in d2["mode"]]).astype(np.float32)
            X = np.hstack([scaler_X.transform(Xs), mo]).astype(np.float32)
            G.append(gate.predict(X, verbose=0, batch_size=8192).flatten())
            R.append(hl.expectation(model.predict(X, verbose=0, batch_size=8192), centers))
        G = np.stack(G, 1); R = np.stack(R, 1)
        variants = [("soft＋上限0.9", compose("soft", G, R)),
                    ("hard 閾値%.2f" % hard_threshold,
                     compose("hard", G, R, hard_threshold=hard_threshold))]
        if cap999:
            variants.insert(1, ("soft＋上限0.999", compose("soft", G, R, cap=0.999)))
        for lab, V in variants:
            rng = V.max(1) - V.min(1)
            rows.append({"重み": src, "合成方式": lab, "状態数": len(V),
                         "3ノッチ完全同値%": float((rng < 1e-9).mean() * 100),
                         "差<0.02%": float((rng < 0.02).mean() * 100),
                         "行動間の幅_平均": float(rng.mean())})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    t.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[保存] {csv_path}")


# =====================================================================
# main
# =====================================================================
def main(csv_dir=CFG.TRAIN_CSV_DIR, out_dir=OUT_DIR, hard_threshold=0.5,
         with_soft999=False, retrain_lds=False, epochs=500,
         lds_ks=5, lds_sigma=1.0, run=None, cycle=None):
    os.makedirs(out_dir, exist_ok=True)

    # ---- データ（全構成で同一の分割）----
    X_state, mode_oh, y, state_cols = trnn.load_data(csv_dir)
    _, bin_idx = trnn.bin_sample_weights(y)
    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, random_state=42, stratify=bin_idx)
    Xs_tr, Xs_te = X_state[idx_tr], X_state[idx_te]
    mo_tr, mo_te = mode_oh[idx_tr], mode_oh[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]
    print(f"学習 {len(idx_tr)} 行 / テスト {len(idx_te)} 行（全構成で同一の分割 random_state=42）")

    scaler = StandardScaler()
    Xtr = np.hstack([scaler.fit_transform(Xs_tr), mo_tr]).astype(np.float32)
    Xte = np.hstack([scaler.transform(Xs_te), mo_te]).astype(np.float32)
    stop_col = state_cols.index(trnn.STOP_PHASE_COL)
    dwell_col = state_cols.index(trnn.DWELL_COL)
    data = dict(Xtr=Xtr, Xte=Xte, Xs_te=Xs_te, mo_te=mo_te, y_tr=y_tr, y_te=y_te,
                is_stop=Xs_tr[:, stop_col] >= 0.5, is_dwell=Xs_tr[:, dwell_col] >= 0.5,
                scaler=scaler, state_cols=state_cols, state_dim=X_state.shape[1])
    is_dwell_te = Xs_te[:, dwell_col] >= 0.5
    yf = y_te.flatten()

    # ---- 重みを2つだけ用意する（soft/hard は同じ重みを読み分けるだけ）----
    print("\n" + "=" * 74)
    print("重みの調達（soft と hard は同じ重みを使う。合成は損失に入らないため）")
    print("=" * 74)
    weights, gate_reg, tie_src = {}, {}, {}
    for src in ("current", "lds"):
        print(f"\n[{src}]")
        gate, model, centers, X_eval, origin = load_weight_source(
            src, data, retrain_lds=retrain_lds, epochs=epochs,
            lds_ks=lds_ks, lds_sigma=lds_sigma)
        print(f"  由来: {origin}")
        gp = gate.predict(X_eval, verbose=0, batch_size=8192).flatten()
        reg = hl.expectation(model.predict(X_eval, verbose=0, batch_size=8192), centers)
        weights[src] = (gate, model, centers, X_eval)
        gate_reg[src] = (gp, reg)
        sc = joblib.load(CFG.REWARD_SCALER_PATH) if src == "current" else scaler
        tie_src[src] = (gate, model, centers, sc)

    # ---- 比較する構成 ----
    configs = [
        ("soft_current", "current", "soft", None, "現行（soft＋上限0.9）"),
        ("soft_lds",     "lds",     "soft", None, "LDS × soft＋上限0.9"),
        ("hard_current", "current", "hard", None, f"現行の重み × hard 閾値{hard_threshold:g}"),
        ("hard_lds",     "lds",     "hard", None, f"LDS × hard 閾値{hard_threshold:g}"),
    ]
    if with_soft999:
        configs.insert(2, ("soft999_current", "current", "soft", 0.999, "現行 × soft＋上限0.999"))
        configs.insert(3, ("soft999_lds",     "lds",     "soft", 0.999, "LDS × soft＋上限0.999"))

    preds, labels, rows, per_label = {}, {}, [], []
    for name, src, kind, cap, label in configs:
        gp, reg = gate_reg[src]
        v = compose(kind, gp, reg, hard_threshold=hard_threshold, cap=cap)
        preds[name] = v; labels[name] = label
        rows.append(evaluate(name, label, yf, v, reg, is_dwell_te))
        per_label += per_label_rows(name, yf, v)
        trnn.plot_label_heatmap(yf, v, os.path.join(out_dir, f"heatmap_{name}.png"))

    plot_distribution_all(yf, preds, labels, os.path.join(out_dir, "distribution_all.png"))

    print("\n=== hard の閾値スイープ ===")
    plot_threshold_sweep(yf, gate_reg, os.path.join(out_dir, "gate_threshold_sweep.png"),
                         os.path.join(out_dir, "gate_threshold_sweep.csv"))

    if run:
        action_tie_check(run, cycle, tie_src, hard_threshold,
                         os.path.join(out_dir, "action_tie.csv"), cap999=with_soft999)

    # ---- 表 ----
    import pandas as pd
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 50)
    df_m = pd.DataFrame(rows)
    mp = os.path.join(out_dir, "metrics.csv"); df_m.to_csv(mp, index=False, encoding="utf-8-sig")
    pl = pd.DataFrame(per_label)
    plp = os.path.join(out_dir, "per_label_mae.csv"); pl.to_csv(plp, index=False, encoding="utf-8-sig")
    print("\n=== 構成の比較（同一テスト分割）===")
    print(df_m.drop(columns=["label"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== ラベル別の平均予測 ===")
    print(pl.pivot(index="ラベル", columns="config", values="平均予測")
            .to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\n[保存] {mp}\n[保存] {plp}")

    print("\n" + "=" * 74)
    print("学習曲線について")
    print("=" * 74)
    print("soft と hard は **同じ重み** なので学習曲線も同一。重みの軸（current / lds）ごとに1本ずつで、")
    cl = os.path.join(cmp_models.OUT_DIR, "curve_lds.png")
    print(f"  current … 本番モデルの学習時の曲線（`train_reward_network_ymulti.py --plot-curve` の出力）")
    print(f"  lds     … {cl}" + ("" if os.path.exists(cl) else "（未生成: --retrain-lds で作れます）"))
    print(f"\n本番モデル（{CFG.REWARD_MODEL_PATH} 等）は一切変更していません。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="報酬NNのゲート合成方式(soft/hard) × ラベル重み(現行/LDS) を比較する")
    ap.add_argument("--csv-dir", default=CFG.TRAIN_CSV_DIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--hard-threshold", type=float, default=0.5,
                    help="hard 合成のゲート閾値（既存実装は0.5）")
    ap.add_argument("--with-soft999", action="store_true",
                    help="soft＋上限0.999 の2構成も並べる")
    ap.add_argument("--retrain-lds", action="store_true",
                    help="LDS重みを学習し直す（既定は学習済みを再利用）")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--lds-ks", type=int, default=5)
    ap.add_argument("--lds-sigma", type=float, default=1.0)
    ap.add_argument("--run", default=None,
                    help="DQNの学習フォルダ（例 data_ymulti/20260915022118）。"
                         "指定すると3ノッチが同値になる割合を実測する")
    ap.add_argument("--cycle", default=None, help="--run と組で使うcycle番号")
    a = ap.parse_args()
    if a.run and not a.cycle:
        ap.error("--run を指定したら --cycle も指定してください")
    main(csv_dir=a.csv_dir, out_dir=a.out_dir, hard_threshold=a.hard_threshold,
         with_soft999=a.with_soft999, retrain_lds=a.retrain_lds, epochs=a.epochs,
         lds_ks=a.lds_ks, lds_sigma=a.lds_sigma, run=a.run, cycle=a.cycle)
