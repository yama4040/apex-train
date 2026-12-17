# -*- coding: utf-8 -*-
"""報酬NN（蒸留）の学習設定を **5モデルで比較する** スクリプト（複数駅間版・山形）。

既存スクリプトは一切変更しない。`train_reward_network_ymulti.py` からデータ読み込み・
ネットワーク構成・描画関数を **import して再利用するだけ** で、本番の成果物
（`direct_reward_model_ymulti.h5` / `_gate_` / `_scaler_` / `_manifest_`）も上書きしない。
学習物はすべて `reward_model_compare_ymulti/` 以下に置く。

---------------------------------------------------------------------------
比較する5モデル
---------------------------------------------------------------------------
  current    現行モデル
             サンプル重み = 1/√件数(0.1刻み) × 停車完了3.0 × 駅停車中4.0 × 満点2.5、
             ゲートの重みも同じ base_w、HL-Gaussian σ比 0.75。
             既定では **学習済みの本番モデルをそのまま読み込む**（--retrain-current で再学習）。

  apex2      apex2.py 学習時のレシピ（`train_reward_network2.py` と同一）
             現行との差は2点だけで、
               ① 駅停車中の重み DWELL_WEIGHT=4.0 を **掛けない**
               ② ゲート分類器の重みが `停車完了フェーズなら3.0/それ以外1.0` のみ
                  （現行は駅停車中4.0も乗った base_w を使う）
             ※ モードone-hotは **ルールベースの mode 列** から作る。apex2 では実行時に
               モードNNのargmaxを使っていたが、ymulti系にモードNNは存在しないので
               ここでも使わない（＝ご依頼の「モードNNは使用しない」）。

  lds        現行 + LDS のみ（Yang et al., "Delving into Deep Imbalanced Regression", ICML 2021）
             ラベル頻度をそのまま逆数にするのではなく、**ガウス核で平滑化した有効密度**の
             逆数（√緩和）を重みにする。隣接ラベルは連続量として互いに支え合うため、
             0.6/0.7 のような希薄ビンが孤立して過大な重みを持つのを防ぐ。
             実測（本データのラベル件数・核長5・σ=1.0ビン）では 0.7 の重みが 1.91→1.37 に下がり、
             逆に件数の多い 1.0 が 0.51→0.73 に上がる。上端を出し切れていない現状
             （ラベル1.0への回帰器出力の平均が0.898）に対して効く方向の変化になる。
             ※ σ=2.0 まで広げると全ビンが 0.83〜1.28 に均され実質「重み無し」になるので注意。

  sigma      σ（HL-Gaussianの教師分布の標準偏差）だけを変えたモデル
             σ = sigma_ratio × ビン幅。既定は 0.75×0.05=0.0375 →（既定の比較値）0.50×0.05=0.025。
             σを小さくすると教師分布が尖り、隣接ビンへの質量の染み出しが減るので
             **平均への縮み（予測std/ラベルstd=0.866）が緩和される**か を見る。

  lds_sigma  LDS と σ変更の組合せ

  huber      回帰器の損失を 2026-08-17 以前の **Huber（スカラー回帰ヘッド）** に戻したもの
             ゲート・サンプル重み・幹はすべて現行のままで、**回帰器の損失だけ**を差し替える。
             ※ 注意: 「reward=0.0 を出すか」を決めているのは **ゲート分類器** であり、
               回帰器は非0.0の行だけで学習される。hard合成では 0.0 の件数は
               ゲートだけで決まるので、**この変更では 0.0 の出力件数は1件も変わらない**。
  huber_lds  Huber＋LDS

---------------------------------------------------------------------------
出力（既定 `reward_model_compare_ymulti/`）
---------------------------------------------------------------------------
  curve_<名前>.png       学習曲線（回帰器）              … モデルごとに別ファイル
  heatmap_<名前>.png     縦=LLMラベル / 横=NN出力       … モデルごとに別ファイル
  distribution_all.png   **1枚にまとめた棒グラフ**（LLM + 各モデルの件数を0.1刻みで並置）
  metrics.csv            比較表（MAE・校正直線・std比・一致率 など）
  per_label_mae.csv      ラベル別のMAEと平均予測
  models/<名前>/         学習した重み・スケーラ・マニフェスト（本番とは別置き）

使い方:
    uv run python compare_reward_models_ymulti.py                 # 5モデルすべて
    uv run python compare_reward_models_ymulti.py --variants lds sigma
    uv run python compare_reward_models_ymulti.py --retrain-current
    uv run python compare_reward_models_ymulti.py --alt-sigma-ratio 0.4 --lds-sigma 1.5
    uv run python compare_reward_models_ymulti.py --reuse           # 既に学習済みの派生モデルは再利用
"""
import os
import json
import argparse

import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config_ymulti as CFG
import reward_features_ymulti as rf
import histogram_loss as hl
import train_reward_network_ymulti as trnn   # ← 読み取り専用。既存ファイルは変更しない

np.random.seed(42)
tf.random.set_seed(42)

OUT_DIR = "reward_model_compare_ymulti"
GRID = trnn.GRID                       # 0.0, 0.1, ..., 1.0
ZERO_THRESHOLD = trnn.ZERO_THRESHOLD
GATE_MAX_PROB = trnn.GATE_MAX_PROB

# 棒グラフの配色（LLMラベルはグレー、各モデルは彩度のある色）
VARIANT_COLORS = {
    "current":   "#1f77b4",
    "apex2":     "#d62728",
    "lds":       "#2ca02c",
    "sigma":     "#ff7f0e",
    "lds_sigma": "#9467bd",
    "huber":     "#8c564b",
    "huber_lds": "#e377c2",
}


# =====================================================================
# 比較モデルの定義
# =====================================================================
def variant_specs(alt_sigma_ratio):
    """比較する5モデルの設定。sigma_ratio=None は既定（0.75）を使う。"""
    return {
        "current": dict(
            label="現行モデル",
            dwell_weight=trnn.DWELL_WEIGHT,      # 4.0
            gate_weight="base",                  # base_w をゲートにも使う
            lds=False,
            sigma_ratio=hl.DEFAULT_SIGMA_RATIO,
        ),
        "apex2": dict(
            label="apex2相当（停車重みなし）",
            dwell_weight=1.0,                    # ← DWELL_WEIGHT を掛けない
            gate_weight="stop_only",             # ← 停車完了フェーズのみ3.0
            lds=False,
            sigma_ratio=hl.DEFAULT_SIGMA_RATIO,
        ),
        "lds": dict(
            label="現行＋LDS",
            dwell_weight=trnn.DWELL_WEIGHT,
            gate_weight="base",
            lds=True,
            sigma_ratio=hl.DEFAULT_SIGMA_RATIO,
        ),
        "sigma": dict(
            label=f"σ変更のみ（比{alt_sigma_ratio:g}）",
            dwell_weight=trnn.DWELL_WEIGHT,
            gate_weight="base",
            lds=False,
            sigma_ratio=alt_sigma_ratio,
        ),
        "lds_sigma": dict(
            label=f"LDS＋σ変更（比{alt_sigma_ratio:g}）",
            dwell_weight=trnn.DWELL_WEIGHT,
            gate_weight="base",
            lds=True,
            sigma_ratio=alt_sigma_ratio,
        ),
        # 回帰器の損失を 2026-08-17 以前の Huber（スカラー回帰）に戻したもの。
        # ゲートは同じ構成のまま学習するので「損失だけを差し替えた」比較になる。
        "huber": dict(
            label="回帰器の損失をHuberに戻す",
            dwell_weight=trnn.DWELL_WEIGHT,
            gate_weight="base",
            lds=False,
            sigma_ratio=hl.DEFAULT_SIGMA_RATIO,   # スカラーヘッドでは未使用
            head="scalar",
        ),
        "huber_lds": dict(
            label="Huber＋LDS",
            dwell_weight=trnn.DWELL_WEIGHT,
            gate_weight="base",
            lds=True,
            sigma_ratio=hl.DEFAULT_SIGMA_RATIO,
            head="scalar",
        ),
    }


# =====================================================================
# LDS（Label Distribution Smoothing）
# =====================================================================
def _gaussian_kernel(ks, sigma):
    """対称ガウス核（長さ ks・奇数）。総和1に正規化する。"""
    ks = int(ks)
    if ks % 2 == 0:
        ks += 1
    half = ks // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / k.sum()


def lds_sample_weights(y, ks=5, sigma=1.0, nbins=11):
    """LDS版のサンプル重み。

    `trnn.bin_sample_weights` は「素の件数の 1/√件数」だが、こちらは件数列を
    ガウス核で畳み込んだ **有効ラベル密度** に対して 1/√ を取る。
    ラベルは0.1刻みの離散値でも背後は連続量なので、隣接ビンの情報が効く。

    戻り値は (重み(平均1に正規化), ビン番号) で `bin_sample_weights` と同じ形。
    """
    idx = np.clip(np.round(np.asarray(y).flatten() * 10).astype(np.int32), 0, nbins - 1)
    counts = np.bincount(idx, minlength=nbins).astype(np.float64)
    k = _gaussian_kernel(ks, sigma)
    # 端は「外側に質量が無い」扱い（'same' 畳み込み）。件数0のビンは1に持ち上げて0除算を避ける
    eff = np.convolve(counts, k, mode="same")
    eff[eff <= 0] = 1.0
    w = (1.0 / np.sqrt(eff))[idx]
    return (w / w.mean()).astype(np.float32), idx


# =====================================================================
# 学習・評価
# =====================================================================
def _model_dir(name):
    return os.path.join(OUT_DIR, "models", name)


def fit_variant(name, spec, data, epochs, lds_ks, lds_sigma, batch_size=64):
    """1モデルを学習して、学習済みの (gate, regressor, centers, history) を返す。"""
    Xtr, Xte, y_tr, y_te, is_stop, is_dwell = (
        data["Xtr"], data["Xte"], data["y_tr"], data["y_te"],
        data["is_stop"], data["is_dwell"])

    print(f"\n{'='*70}\n[{name}] {spec['label']}\n{'='*70}")

    # --- サンプル重みの土台 ---
    base_w = np.ones(len(Xtr), dtype=np.float32)
    base_w = np.where(is_stop, base_w * trnn.STOP_PHASE_WEIGHT, base_w)
    if spec["dwell_weight"] != 1.0:
        base_w = np.where(is_dwell, base_w * spec["dwell_weight"], base_w)
    _h = spec.get("head", "hl_gauss")
    print(f"  サンプル重み: 停車完了×{trnn.STOP_PHASE_WEIGHT} / 駅停車中×{spec['dwell_weight']} / "
          f"ラベル重み={'LDS' if spec['lds'] else '1/√件数'} / "
          + (f"σ比={spec['sigma_ratio']:g}" if _h == "hl_gauss" else "ヘッド=スカラー(Huber)"))

    # --- 1段目: ゲート分類器 ---
    ytr_zero = (y_tr.flatten() <= ZERO_THRESHOLD).astype(np.float32).reshape(-1, 1)
    yte_zero = (y_te.flatten() <= ZERO_THRESHOLD).astype(np.float32).reshape(-1, 1)
    if spec["gate_weight"] == "base":
        gw = base_w / base_w.mean()
    else:   # apex2式: 停車完了フェーズのみ
        gw = np.where(is_stop, trnn.STOP_PHASE_WEIGHT, 1.0).astype(np.float32)
        gw = gw / gw.mean()
    gate = trnn.build_gate(Xtr.shape[1])
    gate.fit(Xtr, ytr_zero, sample_weight=gw, validation_data=(Xte, yte_zero),
             epochs=epochs, batch_size=batch_size, verbose=2,
             callbacks=[EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True),
                        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6)])

    # --- 2段目: 非0.0のみの回帰器 ---
    nz_tr = y_tr.flatten() > ZERO_THRESHOLD
    nz_te = y_te.flatten() > ZERO_THRESHOLD
    Xtr_nz, ytr_nz = Xtr[nz_tr], y_tr[nz_tr]
    Xte_nz, yte_nz = Xte[nz_te], y_te[nz_te]

    if spec["lds"]:
        w_nz, _ = lds_sample_weights(ytr_nz, ks=lds_ks, sigma=lds_sigma)
    else:
        w_nz, _ = trnn.bin_sample_weights(ytr_nz)
    w_nz = w_nz * base_w[nz_tr]
    ceiling = (ytr_nz.flatten() >= trnn.CEILING_LABEL_THRESHOLD) & is_stop[nz_tr]
    w_nz = w_nz * np.where(ceiling, trnn.CEILING_LABEL_WEIGHT, 1.0).astype(np.float32)
    w_nz = (w_nz / w_nz.mean()).astype(np.float32)

    head = spec.get("head", "hl_gauss")
    if head == "hl_gauss":
        centers, width = hl.make_centers(hl.DEFAULT_BINS, hl.DEFAULT_GUARD)
        sigma = spec["sigma_ratio"] * width
        t_tr = hl.gaussian_bin_targets(ytr_nz.flatten(), centers, width, sigma)
        t_te = hl.gaussian_bin_targets(yte_nz.flatten(), centers, width, sigma)
        monitor = "val_expected_mae"
        print(f"  HL-Gaussian: ビン{len(centers)}個 幅={width:.4f} σ={sigma:.4f}"
              f" / 回帰器 学習{len(Xtr_nz)}行・テスト{len(Xte_nz)}行")
    else:
        # 旧構成（2026-08-17以前）のスカラー回帰ヘッド。損失は Huber(δ=1.0)
        centers, t_tr, t_te, monitor = None, ytr_nz, yte_nz, "val_loss"
        print(f"  スカラー回帰ヘッド（Huber δ=1.0）"
              f" / 回帰器 学習{len(Xtr_nz)}行・テスト{len(Xte_nz)}行")

    model = trnn.build_regressor(Xtr_nz.shape[1], head, centers)
    hist = model.fit(Xtr_nz, t_tr, sample_weight=w_nz, validation_data=(Xte_nz, t_te),
                     epochs=epochs, batch_size=batch_size, verbose=2,
                     callbacks=[EarlyStopping(monitor=monitor, patience=30,
                                              restore_best_weights=True),
                                ReduceLROnPlateau(monitor=monitor, factor=0.5,
                                                  patience=10, min_lr=1e-6)])

    # --- 保存（本番とは別置き）---
    d = _model_dir(name)
    os.makedirs(d, exist_ok=True)
    model.save(os.path.join(d, "regressor.h5"))
    gate.save(os.path.join(d, "gate.h5"))
    joblib.dump(data["scaler"], os.path.join(d, "scaler.pkl"))
    with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "variant": name,
            "label": spec["label"],
            "state_feature_cols": data["state_cols"],
            "mode_classes_onehot": rf.MODE_CLASSES,
            "state_dim": data["state_dim"],
            "input_dim": data["state_dim"] + rf.MODE_DIM,
            "dwell_weight": spec["dwell_weight"],
            "gate_weight": spec["gate_weight"],
            "lds": spec["lds"],
            "lds_ks": lds_ks if spec["lds"] else None,
            "lds_sigma": lds_sigma if spec["lds"] else None,
            "regressor_head": (hl.head_manifest(hl.DEFAULT_BINS, hl.DEFAULT_GUARD,
                                                spec["sigma_ratio"])
                               if head == "hl_gauss" else hl.scalar_head_manifest()),
        }, f, ensure_ascii=False, indent=2)
    print(f"  [保存] {d}/")
    return gate, model, centers, hist


def load_saved_variant(name):
    """派生モデル（reward_model_compare_ymulti/models/<name>）を読み込む。"""
    d = _model_dir(name)
    mf = os.path.join(d, "manifest.json")
    if not os.path.exists(mf):
        return None
    with open(mf, encoding="utf-8") as f:
        info = json.load(f)
    gate = tf.keras.models.load_model(os.path.join(d, "gate.h5"), compile=False)
    model = tf.keras.models.load_model(os.path.join(d, "regressor.h5"), compile=False)
    head = info["regressor_head"]
    centers = (np.asarray(head["centers"], dtype=np.float64)
               if head.get("head") == "hl_gauss" else None)
    return gate, model, centers, None


def load_production_model(data):
    """本番の現行モデルを読み込む。テスト分割が同一かを検証する。"""
    for p in (CFG.REWARD_MODEL_PATH, CFG.REWARD_GATE_PATH,
              CFG.REWARD_SCALER_PATH, CFG.REWARD_MANIFEST_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(f"本番モデルが見つかりません: {p}")
    with open(CFG.REWARD_MANIFEST_PATH, encoding="utf-8") as f:
        info = json.load(f)
    if info.get("state_feature_cols") != data["state_cols"]:
        raise ValueError("本番マニフェストの状態特徴量列が現在のデータと一致しません。"
                         "--retrain-current を付けて学習し直してください。")
    scaler = joblib.load(CFG.REWARD_SCALER_PATH)
    seen = int(getattr(scaler, "n_samples_seen_", -1))
    if seen != len(data["y_tr"]):
        print(f"  [警告] 本番モデルの学習行数 {seen} が今回の学習分割 {len(data['y_tr'])} と違います。")
        print(f"         → 本番モデルはこのテスト分割の一部を学習に見ている可能性があり、"
              f"他モデルと同条件の比較になりません。--retrain-current を推奨します。")
    head = info["regressor_head"]
    centers = np.asarray(head["centers"], dtype=np.float64)
    gate = tf.keras.models.load_model(CFG.REWARD_GATE_PATH, compile=False)
    model = tf.keras.models.load_model(CFG.REWARD_MODEL_PATH, compile=False)
    # 本番スケーラで作り直した入力（比較の公平性のため学習時と同じ正規化を使う）
    Xte = np.hstack([scaler.transform(data["Xs_te"]), data["mo_te"]]).astype(np.float32)
    return gate, model, centers, Xte


def predict_combined(gate, model, centers, X):
    """推論側（direct_reward_predictor_ymulti）と同一の合成。

    centers=None はスカラー回帰ヘッド（Huber）。生出力が値域外に出るので
    `direct_reward_predictor2` と同じく [0,1] に丸めてから合成する。
    """
    gate_prob = gate.predict(X, verbose=0, batch_size=8192).flatten()
    raw = model.predict(X, verbose=0, batch_size=8192)
    reg = hl.expectation(raw, centers) if centers is not None else np.clip(raw.flatten(), 0.0, 1.0)
    return (1.0 - np.minimum(gate_prob, GATE_MAX_PROB)) * reg, gate_prob, reg


# =====================================================================
# 指標
# =====================================================================
def evaluate(name, spec, y_true, pred, reg, is_dwell_te):
    """比較表の1行分の指標を作る。"""
    y = np.asarray(y_true, dtype=np.float64).flatten()
    p = np.asarray(pred, dtype=np.float64).flatten()
    ti = trnn._to_grid_index(y)
    pi = trnn._to_grid_index(p)
    zm = y <= ZERO_THRESHOLD
    slope, intercept = np.polyfit(y, p, 1)
    r = float(np.corrcoef(y, p)[0, 1])
    top = y >= 0.95
    row = {
        "variant": name,
        "label": spec["label"],
        "n_test": len(y),
        "MAE": float(np.abs(p - y).mean()),
        "MAE_非0.0": float(np.abs(p[~zm] - y[~zm]).mean()) if (~zm).any() else np.nan,
        "MAE_駅停車中": (float(np.abs(p[is_dwell_te] - y[is_dwell_te]).mean())
                     if is_dwell_te.any() else np.nan),
        "一致率_同一ビン%": float((ti == pi).mean() * 100.0),
        "一致率_±0.1以内%": float((np.abs(ti - pi) <= 1).mean() * 100.0),
        "校正_傾き": float(slope),
        "校正_切片": float(intercept),
        "std比_予測/ラベル": float(p.std() / y.std()),
        "相関r": r,
        "ラベル0.0_平均予測": float(p[zm].mean()) if zm.any() else np.nan,
        "ラベル0.0_リーク率%": float((p[zm] > 0.25).mean() * 100.0) if zm.any() else np.nan,
        "ラベル1.0_平均予測": float(p[top].mean()) if top.any() else np.nan,
        "ラベル1.0_回帰器のみ": float(np.asarray(reg).flatten()[top].mean()) if top.any() else np.nan,
        "出力0.0件数": int((pi == 0).sum()),
        "出力1.0件数": int((pi == 10).sum()),
    }
    return row


def per_label_table(name, y_true, pred):
    """ラベル別（0.1刻み）のMAE・平均予測・再現率。"""
    y = np.asarray(y_true, dtype=np.float64).flatten()
    p = np.asarray(pred, dtype=np.float64).flatten()
    ti = trnn._to_grid_index(y)
    pi = trnn._to_grid_index(p)
    rows = []
    for b in range(11):
        m = ti == b
        if not m.any():
            continue
        rows.append({
            "variant": name,
            "ラベル": float(GRID[b]),
            "件数": int(m.sum()),
            "平均予測": float(p[m].mean()),
            "MAE": float(np.abs(p[m] - y[m]).mean()),
            "同一ビン再現率%": float((pi[m] == b).mean() * 100.0),
        })
    return rows


# =====================================================================
# まとめた棒グラフ
# =====================================================================
def plot_distribution_all(y_true, preds, specs, path):
    """LLMラベル + 各モデルの出力件数を0.1刻みで **1枚に** 並べた棒グラフ。"""
    jp = trnn._jp_font()
    names = list(preds.keys())
    tc = np.bincount(trnn._to_grid_index(y_true), minlength=11)
    counts = {n: np.bincount(trnn._to_grid_index(preds[n]), minlength=11) for n in names}

    nbar = 1 + len(names)
    x = np.arange(11)
    total_w = 0.86
    w = total_w / nbar
    fig, ax = plt.subplots(figsize=(max(13, 1.15 * nbar + 9), 6.2), dpi=160)
    off = -total_w / 2 + w / 2
    ax.bar(x + off, tc, width=w, label="LLMの評価ラベル" if jp else "LLM label",
           color="0.45", edgecolor="black", linewidth=0.4)
    for i, n in enumerate(names):
        off = -total_w / 2 + w / 2 + (i + 1) * w
        lab = specs[n]["label"] if jp else n
        ax.bar(x + off, counts[n], width=w, label=lab,
               color=VARIANT_COLORS.get(n, None), edgecolor="black", linewidth=0.4, alpha=0.92)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:.1f}" for v in GRID])
    ax.set_xlabel("報酬の値（0.1刻み）" if jp else "Reward value (0.1 step)")
    ax.set_ylabel("件数" if jp else "Count")
    ax.set_title(("報酬の分布の比較: LLMラベル vs 各モデルの出力（同一テスト分割 %d 行）" % len(y_true))
                 if jp else "Reward distribution: LLM label vs models (n=%d)" % len(y_true),
                 fontsize=12)
    ax.legend(ncol=2, fontsize=9)
    ax.grid(axis="y", ls="--", alpha=0.6)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)
    print(f"[保存] {path}")

    # 端末にも件数表を出す
    print("\n=== 報酬の分布（テスト分割・0.1刻み・件数）===")
    hdr = "   値  |    LLM " + "".join(f"| {n[:9]:>9} " for n in names)
    print(hdr); print("-" * len(hdr))
    for b in range(11):
        line = f"  {GRID[b]:.1f} | {tc[b]:6d} " + "".join(f"| {counts[n][b]:9d} " for n in names)
        print(line)


# =====================================================================
# main
# =====================================================================
def main(csv_dir=CFG.TRAIN_CSV_DIR, variants=None, epochs=500,
         alt_sigma_ratio=0.5, lds_ks=5, lds_sigma=1.0,
         retrain_current=False, reuse=False, out_dir=OUT_DIR, batch_size=64):
    global OUT_DIR
    OUT_DIR = out_dir
    os.makedirs(OUT_DIR, exist_ok=True)

    specs = variant_specs(alt_sigma_ratio)
    names = variants or list(specs.keys())
    for n in names:
        if n not in specs:
            raise ValueError(f"未知のモデル名: {n}（選べるのは {list(specs)}）")

    # ---- データ（全モデルで完全に同一の分割を使う）----
    X_state, mode_oh, y, state_cols = trnn.load_data(csv_dir)
    state_dim = X_state.shape[1]
    _, bin_idx = trnn.bin_sample_weights(y)
    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, random_state=42, stratify=bin_idx)
    Xs_tr, Xs_te = X_state[idx_tr], X_state[idx_te]
    mo_tr, mo_te = mode_oh[idx_tr], mode_oh[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]
    print(f"学習 {len(idx_tr)} 行 / テスト {len(idx_te)} 行（全モデル共通の分割 random_state=42）")

    scaler = StandardScaler()
    Xtr = np.hstack([scaler.fit_transform(Xs_tr), mo_tr]).astype(np.float32)
    Xte = np.hstack([scaler.transform(Xs_te), mo_te]).astype(np.float32)

    stop_col = state_cols.index(trnn.STOP_PHASE_COL)
    dwell_col = state_cols.index(trnn.DWELL_COL)
    data = dict(Xtr=Xtr, Xte=Xte, Xs_te=Xs_te, mo_te=mo_te, y_tr=y_tr, y_te=y_te,
                is_stop=Xs_tr[:, stop_col] >= 0.5, is_dwell=Xs_tr[:, dwell_col] >= 0.5,
                scaler=scaler, state_cols=state_cols, state_dim=state_dim)
    is_dwell_te = Xs_te[:, dwell_col] >= 0.5
    yf = y_te.flatten()

    preds, rows, per_label = {}, [], []
    for n in names:
        spec = specs[n]
        hist = None
        if n == "current" and not retrain_current:
            print(f"\n{'='*70}\n[current] {spec['label']}（学習済みの本番モデルを読み込み）\n{'='*70}")
            gate, model, centers, Xte_prod = load_production_model(data)
            X_eval = Xte_prod
        else:
            saved = load_saved_variant(n) if reuse else None
            if saved is not None:
                print(f"\n[{n}] 既存の学習結果を再利用します（--reuse）")
                gate, model, centers, hist = saved
            else:
                gate, model, centers, hist = fit_variant(
                    n, spec, data, epochs, lds_ks, lds_sigma, batch_size)
            X_eval = Xte

        combined, gate_prob, reg = predict_combined(gate, model, centers, X_eval)
        preds[n] = combined
        rows.append(evaluate(n, spec, yf, combined, reg, is_dwell_te))
        per_label += per_label_table(n, yf, combined)

        # --- モデルごとに別ファイルで出力 ---
        if hist is not None:
            cp = os.path.join(OUT_DIR, f"curve_{n}.png")
            trnn.plot_curve(hist, cp, "hl_gauss")
            print(f"[保存] {cp}")
        else:
            print(f"[注意] {n} は学習履歴が無いため学習曲線は出力しません"
                  f"（読み込んだモデルのため）。")
        trnn.plot_label_heatmap(yf, combined, os.path.join(OUT_DIR, f"heatmap_{n}.png"))

    # --- 1枚にまとめた棒グラフ ---
    plot_distribution_all(yf, preds, specs, os.path.join(OUT_DIR, "distribution_all.png"))

    # --- 比較表 ---
    import pandas as pd
    df = pd.DataFrame(rows)
    mp = os.path.join(OUT_DIR, "metrics.csv")
    df.to_csv(mp, index=False, encoding="utf-8-sig")
    pl = pd.DataFrame(per_label)
    plp = os.path.join(OUT_DIR, "per_label_mae.csv")
    pl.to_csv(plp, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print("\n=== モデル比較（同一テスト分割）===")
    print(df.drop(columns=["label"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== ラベル別の平均予測・再現率 ===")
    piv = pl.pivot(index="ラベル", columns="variant", values="平均予測")
    print(piv.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\n[保存] {mp}\n[保存] {plp}")
    print(f"\n本番モデル（{CFG.REWARD_MODEL_PATH} 等）は一切変更していません。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="報酬NNの学習設定を5モデルで比較する（本番の成果物は上書きしない）")
    ap.add_argument("--variants", nargs="+", default=None,
                    help="比較するモデル名（既定: current apex2 lds sigma lds_sigma）")
    ap.add_argument("--csv-dir", default=CFG.TRAIN_CSV_DIR)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--alt-sigma-ratio", type=float, default=0.5,
                    help="σ変更モデルの sigma_ratio（σ = これ × ビン幅0.05。既定0.5→σ=0.025）")
    ap.add_argument("--lds-ks", type=int, default=5, help="LDSのガウス核の長さ（ビン数・奇数）")
    ap.add_argument("--lds-sigma", type=float, default=1.0,
                    help="LDSのガウス核のσ（0.1刻みのビン単位。既定1.0＝報酬0.1ぶん）。"
                         "2.0まで上げると重みがほぼ一様になり、実質「重み無し」になる")
    ap.add_argument("--retrain-current", action="store_true",
                    help="現行モデルも同じ分割で学習し直す（本番ファイルは上書きしない）")
    ap.add_argument("--reuse", action="store_true",
                    help="既に reward_model_compare_ymulti/models/ にあるモデルは再学習しない")
    ap.add_argument("--out-dir", default=OUT_DIR)
    a = ap.parse_args()
    main(csv_dir=a.csv_dir, variants=a.variants, epochs=a.epochs,
         alt_sigma_ratio=a.alt_sigma_ratio, lds_ks=a.lds_ks, lds_sigma=a.lds_sigma,
         retrain_current=a.retrain_current, reuse=a.reuse, out_dir=a.out_dir,
         batch_size=a.batch_size)
