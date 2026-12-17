# -*- coding: utf-8 -*-
"""
複数駅間版（羽前成田→白兎→蚕桑）の報酬予測NN（蒸留）の学習。

既存 `train_reward_network2.py` は**一切変更しない**。成果物のファイル名も分離してあるため、
既存の `direct_reward_model2.h5` / `direct_reward_scaler2.pkl` / `direct_reward_manifest.json` を
上書きすることはない。

構成は既存の推奨構成を踏襲する。
  * 2段階（ハードルモデル）: ゲート分類器（reward=0.0か否か）＋ 非0.0のみの回帰器
  * 回帰器は **HL-Gaussian ヘッド**（ビンsoftmax＋打ち切り正規分布の教師＋交差エントロピー）
  * ビン定義は `histogram_loss.py` を学習・推論で共有する

複数駅間版で追加した点
  * **駅停車中（is_dwelling）の行にサンプル重みを与える。** 停車中のサンプルは走行中に比べて
    圧倒的に少なく、そのまま学習すると発車判断が平均に引き寄せられて潰れる
    （ラベル不均衡は蒸留NNの校正を直接壊す）。
  * モードone-hotは5次元（hold_at_station を含む）。

2026-09-17 の変更（既定値が2つ変わっている）
  * **ラベル重みの既定が LDS になった**（従来は素の `1/√件数`）。
    希薄ビン(0.7)の重みの尖りを緩め、上端(1.0)の重みを上げる。戻すには `--label-weight inv_sqrt`。
  * **推論時の合成の既定が hard になった**（従来は `soft`＋ゲート上限0.9）。
    soft では ラベル0.0 の 42.8% が 0.1 側へ丸まり、DQNの受け取るペナルティが
    −0.5 ではなく −0.426 に弱まっていた。hard なら 0.0再現率 57.2%→91.8%。
    選んだ合成はマニフェストに書き込まれ、`direct_reward_predictor_ymulti` がそれを読む。
    **注意**: hard は「ゲートが飽和した局面で3ノッチとも0.0で並ぶ」問題を連れ戻す
    （2026-09-11 に上限0.9を入れた理由そのもの）。順序を残したいときは
    `--composition hard_floor`（0.0側でも `eps×reg` を返すので0.0に丸まりつつ順序が生きる）。
  * 保存の直前に**既存の本番モデル4点を自動退避**する（`--no-backup` で無効化）。

使い方:
    python train_reward_network_ymulti.py                       # LDS × hard（既定）
    python train_reward_network_ymulti.py --composition hard_floor   # 0.0側でも順序を残す
    python train_reward_network_ymulti.py --label-weight inv_sqrt --composition soft  # 2026-09-16以前
    python train_reward_network_ymulti.py --head scalar        # 旧構成（Huber回帰）の再現
    python train_reward_network_ymulti.py --csv-dir 別のディレクトリ
"""
import os
import glob
import json
import argparse

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization, Activation
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.losses import Huber
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib
matplotlib.use("Agg")   # PNG保存のみ。既定バックエンドだとQt初期化失敗でプロセスごと落ちる環境がある
import matplotlib.pyplot as plt

import config_ymulti as CFG
import reward_features_ymulti as rf
import histogram_loss as hl

np.random.seed(42)
tf.random.set_seed(42)

ZERO_THRESHOLD = 0.05             # 「reward=0.0」とみなすラベルの閾値（丸め誤差対策）
STOP_PHASE_WEIGHT = 3.0           # 停車完了フェーズ行の損失重み（少数派＋平滑化で頂点が潰れるため）
STOP_PHASE_COL = "phase_駅停車完了（速度0km/h）"
DWELL_WEIGHT = 4.0                # 駅停車中（発車判断）行の損失重み（--dwell-weight で変更可）
# 【2026-10-05】この4倍は「停車行が走行に比べ圧倒的に少ない」旧データ向けの値。
# 第2世代の評価用CSVは停車行が約30%あり、4倍すると損失の約63%を停車行が占める。
DWELL_COL = "is_dwelling"
CEILING_LABEL_WEIGHT = 2.5        # 停車完了フェーズの満点ラベル（完璧な停止）の重み
CEILING_LABEL_THRESHOLD = 0.95

# --- ラベル重みの既定（2026-09-17 変更: 1/√件数 → LDS）------------------------
# LDS は希薄ビン(0.7)の重みの尖りを緩め、上端(1.0)の重みを上げる。実測で
# MAE 0.1065→0.1042・ラベル1.0の平均予測 0.884→0.893・std比 0.863→0.876（設計メモ §10.14.1）。
# 従来の挙動に戻すには `--label-weight inv_sqrt`。
DEFAULT_LABEL_WEIGHT = "lds"
LDS_KS = 5                        # ガウス核の長さ（0.1刻みのビン数・奇数）
LDS_SIGMA = 1.0                   # ガウス核のσ（ビン単位。1.0＝報酬0.1ぶん）

# --- 推論時の合成の既定（2026-09-17 変更: soft → hard）------------------------
# soft＋ゲート上限0.9 では ラベル0.0 の 42.8% が 0.1 側へ丸まり、DQNの受け取る
# ペナルティが −0.5 ではなく −0.426 に弱まっていた（設計メモ §10.15）。
# hard なら 0.0再現率 57.2%→91.8%。ここで選んだ値はマニフェストに書き込まれ、
# `direct_reward_predictor_ymulti` がそれを読んで同じ合成を行う。
DEFAULT_COMPOSITION = "hard"
GATE_THRESHOLD = 0.5              # hard / hard_floor のゲート閾値
HARD_FLOOR_EPS = 0.02             # hard_floor で 0.0側に倒すときに残す順序の係数

# --- HL-Gaussian の読み出しの既定（2026-09-17 追加・設計メモ §10.18）------------
# 素の期待値 Σfᵢcᵢ は **値域の端(1.0)で構造的に縮む**。ラベル1.0の行では
# softmaxの最頻ビンが1.00/1.05である割合が80.5%（最頻ビン中心の平均0.9584）なのに、
# 各ビン0.002〜0.012の「薄く広い裾」が期待値を0.9072まで引き下げていた。
# 1.0は値域の端なので分布の広がりが**下方向にしか出られない**のが原因で、
# 0.0側はゲート分類器（ハード判定）が担当するためこの非対称性は上端だけに出る。
#   readout = "expect"       … 素の期待値（2026-09-17以前の挙動）
#             "tail_clip"    … 確率が eps 未満のビンを捨てて正規化してから期待値
#             "argmax"       … 最頻ビンの中心（上端に強いが中間ラベルが壊れる）
#             "conf_argmax"  … 最頻ビンの確率が pmin 以上の行だけ argmax、他は tail_clip
# 実測（テスト12,014行）: 期待値 → conf_argmax(pmin=0.30, eps=0.02) で
#   全体MAE 0.0946→0.0880 / ラベル1.0の再現率 49.9%→70.2% / 0.9の再現率 41.3%→44.0%
#   / 校正の傾き 0.824→0.857 / std比 0.918→0.955。中間(0.3〜0.7)のMAEは 0.1187→0.1239。
# 中間を一切犠牲にしたくないなら `--readout-pmin 0.30 --readout-eps 0.0`
#   （中間MAE 0.1189・balanced-MAE 0.1066 が最良・1.0再現 65.8%）。
DEFAULT_READOUT = "conf_argmax"
READOUT_PMIN = 0.25               # conf_argmax で argmax を使う最頻ビン確率のしきい値
                                  # 2026-09-18: 0.30→0.25。21ビンの本番モデルで実測したところ
                                  # 全体MAE 0.0885→0.0870 / balanced-MAE 0.1074→0.1067 /
                                  # ラベル1.0の再現率 69.7%→74.6%（中間0.3〜0.7のMAEは
                                  # 0.1227→0.1248 とわずかに悪化）。
                                  # ※ 一様分布の pmax は 1/ビン数 なので、ビン数を変えたら測り直すこと
READOUT_EPS = 0.02                # tail_clip で捨てるビン確率のしきい値


def regressor_value(probs, centers, readout=DEFAULT_READOUT,
                    pmin=READOUT_PMIN, eps=READOUT_EPS):
    """HL-Gaussianのsoftmax出力 → スカラー予測値。
    **`direct_reward_predictor_ymulti._readout` と同一にすること。**

    probs は (N, ビン数) でも (ビン数,) でも受ける。
    """
    P = np.asarray(probs, dtype=np.float64)
    one = (P.ndim == 1)
    if one:
        P = P.reshape(1, -1)
    c = np.asarray(centers, dtype=np.float64)
    if readout == "argmax":
        v = c[P.argmax(1)]
    else:
        if readout in ("tail_clip", "conf_argmax") and eps > 0.0:
            Q = np.where(P >= eps, P, 0.0)
            ssum = Q.sum(1, keepdims=True)
            Q = np.where(ssum > 0.0, Q / np.maximum(ssum, 1e-12), P)
        else:
            Q = P
        v = Q @ c
        if readout == "conf_argmax":
            v = np.where(P.max(1) >= pmin, c[P.argmax(1)], v)
    return float(v[0]) if one else v


def expected_mae_metric(centers):
    return hl.make_expected_mae(centers)


def custom_accuracy(y_true, y_pred):
    """LLMの評価値とのズレが0.15以内なら正解とみなす指標（スカラー回帰用）"""
    return tf.reduce_mean(tf.cast(tf.abs(y_true - y_pred) <= 0.15, tf.float32))


def load_data(csv_dir, mode_encoding="onehot", return_df=False):
    """学習データを読む。return_df=True なら元の行（局面の判定に使う）も返す（行の並びは X と同じ）。"""
    files = glob.glob(os.path.join(csv_dir, "*.csv"))
    if not files:
        raise FileNotFoundError(
            f"ディレクトリ '{csv_dir}' にCSVがありません。"
            f"evaluate_csv_with_llm_ymulti.py の出力を配置してください。")
    print(f"{len(files)} 個のCSVを読み込みます...")
    dfs = []
    for p in files:
        d = pd.read_csv(p, encoding="utf-8-sig")
        if "reward" not in d.columns:
            print(f"  [除外] reward列が無い: {os.path.basename(p)}")
            continue
        d = d[d["reward"].notna() & (d["reward"].astype(str) != "")]
        if len(d):
            dfs.append(d)
    if not dfs:
        raise ValueError(f"'{csv_dir}' に評価済み（reward列あり）のCSVがありません。")
    df = pd.concat(dfs, ignore_index=True)
    print(f"合計データ数: {len(df)} 行")

    if "mode" not in df.columns:
        df["mode"] = "normal"
    df["mode"] = df["mode"].fillna("normal").replace("", "normal")
    dist = {c: int((df["mode"] == c).sum()) for c in rf.MODE_CLASSES if (df["mode"] == c).any()}
    print("モード分布:", dist)
    if "is_dwelling" in df.columns:
        n_dwell = int((df["is_dwelling"].astype(float) >= 0.5).sum())
        print(f"駅停車中の行: {n_dwell} 行（{n_dwell/len(df)*100:.1f}%）")

    X_state, state_cols = rf.build_state_matrix(df)
    mode_onehot = np.stack([rf.mode_vector(r, mode_encoding)
                            for r in df.to_dict("records")]).astype(np.float32)
    if mode_encoding == "multihot":
        n_multi = int((mode_onehot.sum(axis=1) > 1).sum())
        print(f"モード符号化: multihot（重複して複数に1が立つ行 {n_multi} 行）")
    y = df["reward"].astype(np.float32).values.reshape(-1, 1)
    if return_df:
        return X_state, mode_onehot, y, state_cols, df
    return X_state, mode_onehot, y, state_cols


def build_trunk(input_dim, units, activation):
    reg = l2(1e-4)
    return Sequential([
        Input(shape=(input_dim,)),
        Dense(128, kernel_regularizer=reg), BatchNormalization(), Activation("relu"), Dropout(0.3),
        Dense(64, kernel_regularizer=reg), BatchNormalization(), Activation("relu"), Dropout(0.2),
        Dense(32, kernel_regularizer=reg), BatchNormalization(), Activation("relu"), Dropout(0.1),
        Dense(units, activation=activation),
    ])


def build_regressor(input_dim, head, centers):
    if head == "hl_gauss":
        m = build_trunk(input_dim, len(centers), "softmax")
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0),
                  loss="categorical_crossentropy", metrics=[expected_mae_metric(centers)])
    else:
        m = build_trunk(input_dim, 1, "linear")
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0),
                  loss=Huber(delta=1.0), metrics=["mae", custom_accuracy])
    return m


def build_gate(input_dim):
    m = build_trunk(input_dim, 1, "sigmoid")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0),
              loss="binary_crossentropy", metrics=["accuracy"])
    return m


def bin_sample_weights(y):
    """0.1刻みのラベル区間の出現頻度の逆数（sqrt緩和）。少数区間が損失で埋もれるのを防ぐ。"""
    idx = np.clip(np.round(y.flatten() * 10).astype(np.int32), 0, 10)
    counts = np.bincount(idx, minlength=11).astype(np.float32)
    counts[counts == 0] = 1.0
    w = (1.0 / np.sqrt(counts))[idx]
    return (w / w.mean()).astype(np.float32), idx


def _gaussian_kernel(ks, sigma):
    """対称ガウス核（長さ ks・奇数）。総和1に正規化する。"""
    ks = int(ks)
    if ks % 2 == 0:
        ks += 1
    half = ks // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / k.sum()


def lds_sample_weights(y, ks=LDS_KS, sigma=LDS_SIGMA, nbins=11):
    """LDS版のサンプル重み（Yang et al., "Delving into Deep Imbalanced Regression", ICML 2021）。

    `bin_sample_weights` は「素の件数の 1/√件数」だが、こちらは件数列をガウス核で
    畳み込んだ **有効ラベル密度** に対して 1/√ を取る。ラベルは0.1刻みの離散値でも
    背後は連続量なので、隣接ビンの情報が効いて希薄ビンの重みが尖りすぎない。

    本データでの実測（核長5・σ=1.0ビン・設計メモ §10.14）:
      ラベル0.7の重み 1.91 → 1.37（希薄ビンの尖りが緩む）
      ラベル1.0の重み 0.51 → 0.73（上端が出し切れない問題に効く方向）
    ※ σ=2.0 まで広げると全ビンが 0.83〜1.28 に均され実質「重み無し」になるので注意。

    戻り値は (重み(平均1に正規化), ビン番号) で `bin_sample_weights` と同じ形。
    """
    idx = np.clip(np.round(np.asarray(y).flatten() * 10).astype(np.int32), 0, nbins - 1)
    counts = np.bincount(idx, minlength=nbins).astype(np.float64)
    eff = np.convolve(counts, _gaussian_kernel(ks, sigma), mode="same")
    eff[eff <= 0] = 1.0
    w = (1.0 / np.sqrt(eff))[idx]
    return (w / w.mean()).astype(np.float32), idx


def label_sample_weights(y, kind, ks=LDS_KS, sigma=LDS_SIGMA):
    """ラベル重みの切替口。`inv_sqrt`（従来）か `lds`。"""
    if kind == "lds":
        return lds_sample_weights(y, ks=ks, sigma=sigma)
    return bin_sample_weights(y)


# 推論側（direct_reward_predictor_ymulti）と同じゲート上限を使う。
# ここを揃えないと「学習時に表示したMAE」と「DQNが実際に受け取る報酬」がずれる。
try:
    from direct_reward_predictor_ymulti import GATE_MAX_PROB
except Exception:
    GATE_MAX_PROB = 0.9


def compose_reward(reg, gate_prob, composition,
                   gate_threshold=GATE_THRESHOLD, floor_eps=HARD_FLOOR_EPS):
    """推論側と同一の合成。**ここを変えたら `direct_reward_predictor_ymulti` も直すこと。**

    soft        (1 − min(gate, GATE_MAX_PROB)) × reg
                上限を掛ける理由は「ゲートが飽和すると3ノッチの合成が全部0.0になり
                行動の区別が消える」のを防ぐため（設計メモ §10.14 の蚕桑通過の直接原因）。
                代償として ゲート≥0.9 かつ reg≥0.5 の行は 0.05以上になり **0.0を出せない**。
    hard        gate ≥ 閾値 なら 0.0、そうでなければ reg
                0.0 は厳密に出るが、**ゲートが飽和した局面では3ノッチとも0.0で並ぶ**。
    hard_floor  gate ≥ 閾値 なら floor_eps × reg、そうでなければ reg
                floor_eps=0.02 なら出力は最大0.021＝0.1刻みでは 0.0 に丸まるので
                hard と同じ 0.0 再現率を保ちつつ、**回帰器の順序が生き残る**。
    """
    reg = np.asarray(reg, dtype=np.float64)
    if gate_prob is None:
        return np.clip(reg, 0.0, 1.0)
    g = np.asarray(gate_prob, dtype=np.float64)
    if composition == "soft":
        v = (1.0 - np.minimum(g, GATE_MAX_PROB)) * reg
    elif composition == "hard":
        v = np.where(g >= gate_threshold, 0.0, reg)
    elif composition == "hard_floor":
        v = np.where(g >= gate_threshold, floor_eps * reg, reg)
    else:
        raise ValueError(f"未知の合成方式: {composition}")
    return np.clip(v, 0.0, 1.0)

GRID = np.round(np.arange(0.0, 1.01, 0.1), 1)   # LLMラベルは0.1刻み


def _jp_font():
    """日本語フォントを設定する（runcurve_plot_ymulti と同じ探索）。"""
    try:
        import runcurve_plot_ymulti as rcp
        return rcp.setup_japanese_font()
    except Exception:
        return False


def _to_grid_index(v):
    """0.0〜1.0 の値を 0.1刻みのビン番号（0〜10）に落とす。"""
    return np.clip(np.round(np.asarray(v, dtype=float) * 10.0), 0, 10).astype(int)


def plot_label_heatmap(y_true, y_pred, path):
    """縦軸=LLMラベル・横軸=NN出力 のヒートマップ（0.1刻み・件数）。"""
    from matplotlib.colors import LogNorm
    jp = _jp_font()
    ti = _to_grid_index(y_true)
    pi = _to_grid_index(y_pred)
    cm = np.zeros((11, 11), dtype=np.int64)
    for a, b in zip(ti, pi):
        cm[a, b] += 1
    fig, ax = plt.subplots(figsize=(8.2, 7.0), dpi=160)
    im = ax.imshow(np.where(cm > 0, cm, np.nan), cmap="Blues", origin="lower",
                   aspect="auto", norm=LogNorm(vmin=1, vmax=max(cm.max(), 2)))
    ax.plot([-0.5, 10.5], [-0.5, 10.5], color="0.45", lw=1.0, ls="--")   # 一致線
    ax.set_xticks(range(11)); ax.set_xticklabels([f"{v:.1f}" for v in GRID])
    ax.set_yticks(range(11)); ax.set_yticklabels([f"{v:.1f}" for v in GRID])
    ax.set_xlabel("報酬NNの出力" if jp else "NN output")
    ax.set_ylabel("LLMの評価ラベル" if jp else "LLM label")
    mae = float(np.abs(np.asarray(y_pred) - np.asarray(y_true)).mean())
    agree = float((ti == pi).mean()) * 100.0
    within1 = float((np.abs(ti - pi) <= 1).mean()) * 100.0
    ax.set_title(("LLMラベル vs 報酬NN出力（テスト分割 %d 行）\n"
                  "MAE %.4f ／ 同一ビン一致 %.1f%% ／ ±0.1以内 %.1f%%")
                 % (len(ti), mae, agree, within1) if jp else
                 "LLM label vs NN output (n=%d, MAE %.4f)" % (len(ti), mae), fontsize=11)
    vmax = cm.max() if cm.max() > 0 else 1
    for i in range(11):
        for j in range(11):
            if cm[i, j] == 0:
                continue
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7.5,
                    color="white" if cm[i, j] > vmax * 0.25 else "0.15")
    fig.colorbar(im, ax=ax).set_label("件数" if jp else "Count")
    ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.5, 10.5)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)
    print(f"[保存] {path}")


def plot_label_distribution(y_true, y_pred, path):
    """LLMラベルと報酬NN出力の件数を0.1刻みで並べた棒グラフ。"""
    jp = _jp_font()
    tc = np.bincount(_to_grid_index(y_true), minlength=11)
    pc = np.bincount(_to_grid_index(y_pred), minlength=11)
    x = np.arange(11); w = 0.4
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=160)
    ax.bar(x - w / 2, tc, width=w, label="LLMの評価ラベル" if jp else "LLM label",
           color="tab:gray", edgecolor="black", alpha=0.85)
    ax.bar(x + w / 2, pc, width=w, label="報酬NNの出力" if jp else "NN output",
           color="tab:blue", edgecolor="black", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:.1f}" for v in GRID])
    ax.set_xlabel("報酬の値（0.1刻み）" if jp else "Reward value (0.1 step)")
    ax.set_ylabel("件数" if jp else "Count")
    ax.set_title(("報酬の分布: LLMラベル vs 報酬NN出力（テスト分割 %d 行）" % len(y_true))
                 if jp else "Reward distribution: LLM label vs NN output", fontsize=11)
    ax.legend(); ax.grid(axis="y", ls="--", alpha=0.6)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)
    print(f"[保存] {path}")
    print("\n=== 報酬の分布（テスト分割・0.1刻み）===")
    print("   値  |    LLM |     NN |     差")
    for i in range(11):
        print(f"  {GRID[i]:.1f} | {tc[i]:6d} | {pc[i]:6d} | {pc[i]-tc[i]:+6d}")


# =============================================================================
# LLMラベルと報酬NN出力の値の比較（2026-10-22 利用者の依頼）
# 分布の棒グラフ（plot_label_distribution）は件数しか比べないので、局面ごとに平均の値を並べる。
# 局面の判定はルール報酬（rule_reward_ymulti）と同じ関数を使う（プロンプトの算出済みの規則とも同じ）
# =============================================================================
PHASE_SHORT = [("駅出発直後", "出発直後"), ("巡航", "巡航"), ("次駅への減速", "減速（駅手前400m）"),
               ("駅停車完了", "停車完了"), ("駅停車中", "駅停車中"), ("制限速度区間", "制限接近")]
MODE_JP = {"normal": "通常運転", "delay_recovery": "遅延回復", "anti_mid_stop": "駅間停車防止",
           "spacing": "間隔調整", "hold_at_station": "駅停車中"}
RUN_SITUATIONS = ["失敗で終わる操作", "先行待ち", "信号開通後の再加速", "先行の停車延長中（這う）", "停車延長後の発車直後",
                  "標準運転曲線の加速区間", "後続がいる遅延回復", "遅延回復（張り付き）"]
DWELL_SITUATIONS = ["失敗で終わる操作", "最低停車前", "指令で運転再開まで待つ", "状況③（発車してはいけない）", "早着中",
                    "状況②（際どい）", "状況①（発車してよい）"]
COMPARE_MIN_ROWS = 5              # これより行数の少ないグループは描かない（表には出す）


def _notch_short(raw):
    n = str(raw.get("current_notch", ""))[:2]
    n = {"ブレ": "制動"}.get(n, n)
    if float(raw.get("is_dwelling") or 0.0) >= 0.5:
        return {"力行": "発車", "制動": "待機"}.get(n, n)
    return n


def _phase_short(raw):
    p = str(raw.get("phase", ""))
    for key, short in PHASE_SHORT:
        if p.startswith(key):
            return short
    return "その他"


def _situation(raw):
    """規則で値が決まっている局面の名前（当たらなければ None）。順序はルール報酬の分岐の順。"""
    import rule_reward_ymulti as RR
    if RR.failed_end(raw):
        return "失敗で終わる操作"                    # 2026-10-23 v12（LLM が評価する）
    if rf._f(raw, "is_dwelling") >= 0.5:
        clear, reach = rf._f(raw, "forward_clear_remaining_time"), rf._f(raw, "time_to_stop_limit")
        if rf._f(raw, "dwell_elapsed") < rf._f(raw, "dwell_min", CFG.DWELL_MIN):
            return "最低停車前"
        if RR.dispatch_hold_waiting(raw):
            return "指令で運転再開まで待つ"
        if clear > reach:
            return "状況③（発車してはいけない）"
        if rf.before_sched_dep(raw):
            return "早着中"
        if clear > reach - 30.0:
            return "状況②（際どい）"
        return "状況①（発車してよい）"
    if RR.waiting_at_limit(raw):
        return "先行待ち"
    if RR.restart_after_clear(raw):
        return "信号開通後の再加速"
    if RR.overstay_crawl_case(raw) is not None:
        return "先行の停車延長中（這う）"
    if RR.after_overstay_reaccel_case(raw) is not None:
        return "停車延長後の発車直後"                # 2026-10-26 v13（目安の速度 40〜50km/h 程度まで加速。確定値）
    mode = str(raw.get("mode") or "normal")
    if RR.std_accel_case(raw, mode) is not None:
        return "標準運転曲線の加速区間"
    if RR.backward_recovery_choice(raw):
        return "後続がいる遅延回復"                  # 2026-10-23 v12（遅れを取り戻す必要があるかを LLM が判断する）
    if mode == "delay_recovery" and "張り付き" in RR.delay_recovery_case(raw)[0]:
        return "遅延回復（張り付き）"
    return None


def _group_stats(keys, y_true, y_pred, order):
    """keys（(局面, ノッチ) の並び）ごとの行数・平均・MAE を order の順で返す。"""
    out = []
    for g in order:
        m = np.array([k == g for k in keys])
        if not m.any():
            continue
        t, p = y_true[m], y_pred[m]
        out.append({"局面": g[0], "ノッチ": g[1], "行数": int(m.sum()), "LLM平均": float(t.mean()),
                    "NN平均": float(p.mean()), "差(NN−LLM)": float(p.mean() - t.mean()),
                    "MAE": float(np.abs(p - t).mean())})
    return out


def _draw_value_panel(ax, stats, title, legend=True):
    """局面ごとにノッチの棒（LLM＝灰・NN＝青）を並べ、局面の名前を下に書く。"""
    stats = [s for s in stats if s["行数"] >= COMPARE_MIN_ROWS]
    ax.set_title(title, fontsize=11, loc="left")
    if not stats:
        ax.text(0.5, 0.5, f"該当する行がありません（{COMPARE_MIN_ROWS}行以上のグループなし）",
                transform=ax.transAxes, ha="center", va="center", color="0.4")
        ax.set_xticks([]); ax.set_ylim(0, 1.12)
        return
    xs, x, prev, centers = [], 0.0, None, {}
    for s in stats:
        if prev is not None and s["局面"] != prev:
            x += 0.6                                  # 局面の間をあける
        xs.append(x)
        centers.setdefault(s["局面"], []).append(x)
        prev = s["局面"]
        x += 1.0
    xs = np.array(xs); w = 0.38
    llm = np.array([s["LLM平均"] for s in stats]); nn = np.array([s["NN平均"] for s in stats])
    ax.bar(xs - w / 2, llm, width=w, color="#8a8f98", edgecolor="white", linewidth=0.8, label="LLMの評価ラベル（平均）")
    ax.bar(xs + w / 2, nn, width=w, color="#2a6fdb", edgecolor="white", linewidth=0.8, label="報酬NNの出力（平均）")
    for xi, a, b in zip(xs, llm, nn):
        ax.text(xi - w / 2, a + 0.015, f"{a:.2f}", ha="center", va="bottom", fontsize=6.5, color="0.25")
        ax.text(xi + w / 2, b + 0.015, f"{b:.2f}", ha="center", va="bottom", fontsize=6.5, color="0.25")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{s['ノッチ']}\nn={s['行数']}\nMAE {s['MAE']:.2f}" for s in stats], fontsize=7.5)
    for name, cx in centers.items():
        ax.text(float(np.mean(cx)), -0.215, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 1.12); ax.set_xlim(xs[0] - 0.7, xs[-1] + 0.7)
    ax.set_ylabel("報酬の値（0〜1）")
    ax.grid(axis="y", ls="--", alpha=0.45); ax.set_axisbelow(True)
    if legend:
        ax.legend(loc="upper right", fontsize=9, ncol=2, frameon=False, bbox_to_anchor=(1.0, 1.14))


def plot_value_comparison(df_te, y_true, y_pred, path):
    """LLMラベルと報酬NN出力の値を局面ごとに平均で並べた棒グラフ（テスト分割）と、同じ値の表（CSV）。

    4段: ①走行フェーズ×ノッチ ②モード×ノッチ ③規則で値が決まっている走行の局面×ノッチ ④駅停車中の状況×発車/待機。
    平均が近くても1行ずつずれていることがあるので、各棒の下に行数と MAE（1行ずつの差の平均）を添える。
    """
    jp = _jp_font()
    if not jp:
        print("[注意] 日本語フォントが見つからないため、比較の棒グラフの文字が表示されない可能性があります")
    y_true = np.asarray(y_true, dtype=float).ravel(); y_pred = np.asarray(y_pred, dtype=float).ravel()
    recs = df_te.to_dict("records")
    notch = [_notch_short(r) for r in recs]
    phase = [_phase_short(r) for r in recs]
    mode = [MODE_JP.get(str(r.get("mode") or "normal"), str(r.get("mode"))) for r in recs]
    sit = []
    for r in recs:
        try:
            sit.append(_situation(r))
        except Exception as e:                      # 古い行に列が無いなど。グラフ全体は止めない
            sit.append(None)
            if not getattr(plot_value_comparison, "_warned", False):
                print(f"[注意] 局面の判定に失敗した行があります（その行は③④に入れない）: {e}")
                plot_value_comparison._warned = True
    run_notch = ["力行", "惰行", "制動"]; dwell_notch = ["発車", "待機"]
    panels = []
    order = [(p, n) for _k, p in PHASE_SHORT if p != "駅停車中" for n in run_notch] + \
            [("駅停車中", n) for n in dwell_notch]
    panels.append(("① 走行フェーズ × ノッチ", "フェーズ", _group_stats(list(zip(phase, notch)), y_true, y_pred, order)))
    order = [(MODE_JP[m], n) for m in ("normal", "delay_recovery", "anti_mid_stop", "spacing") for n in run_notch] + \
            [("駅停車中", n) for n in dwell_notch]
    panels.append(("② モード × ノッチ（駅停車中のモードは hold_at_station）", "モード",
                   _group_stats(list(zip(mode, notch)), y_true, y_pred, order)))
    order = [(s, n) for s in RUN_SITUATIONS for n in run_notch]
    panels.append(("③ 規則で値が決まっている走行の局面 × ノッチ（ルール報酬と同じ判定。停車延長後の発車直後は v13 から確定値）",
                   "走行の局面", _group_stats(list(zip(sit, notch)), y_true, y_pred, order)))
    order = [(s, n) for s in DWELL_SITUATIONS for n in dwell_notch]
    panels.append(("④ 駅停車中の状況 × 発車／待機（ルール報酬の分岐の順に判定）", "駅停車中の状況",
                   _group_stats(list(zip(sit, notch)), y_true, y_pred, order)))

    fig, axes = plt.subplots(len(panels), 1, figsize=(18, 5.2 * len(panels)), dpi=130)
    mae = float(np.abs(y_pred - y_true).mean())
    fig.suptitle(f"LLMの評価ラベルと報酬NNの出力の比較（テスト分割 {len(y_true)} 行・各グループの平均・全体MAE {mae:.4f}）",
                 fontsize=13, y=0.995)
    for i, (ax, (title, _kind, stats)) in enumerate(zip(axes, panels)):
        _draw_value_panel(ax, stats, title, legend=(i == 0))
    plt.tight_layout(rect=(0, 0, 1, 0.985), h_pad=3.0)
    plt.savefig(path); plt.close(fig)
    print(f"[保存] {path}")

    rows = [{"区分": kind, **s} for _t, kind, stats in panels for s in stats]
    table = pd.DataFrame(rows)
    csv_path = os.path.splitext(path)[0] + ".csv"
    table.round(4).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[保存] {csv_path}")
    print("\n=== LLMラベルと報酬NN出力の平均（テスト分割。差が0.10以上の行に * ）===")
    for kind in dict.fromkeys(table["区分"]):
        print(f"--- {kind} ---")
        for s in table[table["区分"] == kind].to_dict("records"):
            mark = " *" if abs(s["差(NN−LLM)"]) >= 0.10 and s["行数"] >= COMPARE_MIN_ROWS else ""
            print(f"  {s['局面']:<22s} {s['ノッチ']:<3s} {s['行数']:5d}行  LLM {s['LLM平均']:.3f}  NN {s['NN平均']:.3f}"
                  f"  差 {s['差(NN−LLM)']:+.3f}  MAE {s['MAE']:.3f}{mark}")


def plot_curve(history, path, head):
    loss_name = "Cross-Entropy (HL-Gaussian)" if head == "hl_gauss" else "Huber"
    mae_key = "expected_mae" if head == "hl_gauss" else "mae"
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.title(f"Loss ({loss_name})"); plt.xlabel("Epoch"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history[mae_key], label="Train")
    plt.plot(history.history[f"val_{mae_key}"], label="Validation")
    plt.title("Mean Absolute Error"); plt.xlabel("Epoch"); plt.legend()
    plt.tight_layout(); plt.savefig(path)
    plt.close()


def backup_production_models():
    """本番の成果物4点を `direct_reward_ymulti_backup_<日時>/` へ退避する。

    報酬NNを入れ替えるとDQNの報酬関数が丸ごと変わるため、
    「前のモデルに戻す」を常に選べるようにしてから上書きする。
    """
    import shutil
    import datetime
    paths = [CFG.REWARD_MODEL_PATH, CFG.REWARD_GATE_PATH,
             CFG.REWARD_SCALER_PATH, CFG.REWARD_MANIFEST_PATH]
    if not any(os.path.exists(p) for p in paths):
        print("[退避] 既存の本番モデルが無いので退避はしません。")
        return None
    d = "direct_reward_ymulti_backup_" + datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    os.makedirs(d, exist_ok=True)
    for p in paths:
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(d, os.path.basename(p)))
    with open(os.path.join(d, "README.txt"), "w", encoding="utf-8") as f:
        f.write(f"退避日時: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
                f"train_reward_network_ymulti.py が上書きする直前の本番モデル一式。\n\n戻し方:\n"
                + "".join(f"  cp {d}/{os.path.basename(p)} {p}\n" for p in paths))
    print(f"[退避] 既存の本番モデルを {d}/ へ退避しました")
    return d


def main(csv_dir=CFG.TRAIN_CSV_DIR, epochs=500, head="hl_gauss",
         bins=hl.DEFAULT_BINS, guard_bins=hl.DEFAULT_GUARD, sigma_ratio=hl.DEFAULT_SIGMA_RATIO,
         label_weight=DEFAULT_LABEL_WEIGHT, composition=DEFAULT_COMPOSITION,
         lds_ks=LDS_KS, lds_sigma=LDS_SIGMA, gate_threshold=GATE_THRESHOLD,
         floor_eps=HARD_FLOOR_EPS, backup=True,
         readout=DEFAULT_READOUT, readout_pmin=READOUT_PMIN, readout_eps=READOUT_EPS,
         plot_path="learning_curve_ymulti.png",
         heatmap_path="reward_nn_heatmap_ymulti.png",
         dist_path="reward_nn_distribution_ymulti.png",
         compare_path="reward_nn_value_compare_ymulti.png",
         dwell_weight=DWELL_WEIGHT, mode_encoding="onehot"):
    print("=" * 74)
    print(f"ラベル重み : {label_weight}"
          + (f"（ガウス核 長さ{lds_ks}・σ{lds_sigma:g}ビン）" if label_weight == "lds"
             else "（1/√件数）"))
    print(f"推論の合成 : {composition}"
          + (f"（ゲート閾値 {gate_threshold:g}）" if composition.startswith("hard") else
             f"（ゲート上限 {GATE_MAX_PROB:g}）")
          + (f" ／ 順序保存の係数 {floor_eps:g}" if composition == "hard_floor" else ""))
    print(f"読み出し   : {readout}"
          + (f"（最頻ビン確率 ≥{readout_pmin:g} なら最頻ビン／他は裾切り期待値 eps={readout_eps:g}）"
             if readout == "conf_argmax" else
             f"（eps={readout_eps:g}）" if readout == "tail_clip" else ""))
    print("=" * 74)
    X_state, mode_oh, y, state_cols, df_all = load_data(csv_dir, mode_encoding, return_df=True)
    state_dim = X_state.shape[1]
    print(f"状態特徴量 {state_dim} 次元 + モード {rf.MODE_DIM} 次元 → 入力 {state_dim + rf.MODE_DIM} 次元")

    _, bin_idx = bin_sample_weights(y)
    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(idx, test_size=0.2, random_state=42, stratify=bin_idx)
    Xs_tr, Xs_te = X_state[idx_tr], X_state[idx_te]
    mo_tr, mo_te = mode_oh[idx_tr], mode_oh[idx_te]
    y_tr, y_te = y[idx_tr], y[idx_te]
    print(f"学習 {len(idx_tr)} 行 / テスト {len(idx_te)} 行")

    scaler = StandardScaler()
    Xtr = np.hstack([scaler.fit_transform(Xs_tr), mo_tr]).astype(np.float32)
    Xte = np.hstack([scaler.transform(Xs_te), mo_te]).astype(np.float32)

    stop_col = state_cols.index(STOP_PHASE_COL)
    dwell_col = state_cols.index(DWELL_COL)
    is_stop = Xs_tr[:, stop_col] >= 0.5
    is_dwell = Xs_tr[:, dwell_col] >= 0.5
    print(f"[サンプル重み] 停車完了フェーズ {int(is_stop.sum())} 行 ×{STOP_PHASE_WEIGHT} / "
          f"駅停車中 {int(is_dwell.sum())} 行 ×{dwell_weight}")

    base_w = np.ones(len(Xs_tr), dtype=np.float32)
    base_w = np.where(is_stop, base_w * STOP_PHASE_WEIGHT, base_w)
    base_w = np.where(is_dwell, base_w * dwell_weight, base_w)

    # --- 1段目: ゲート分類器 ---
    ytr_zero = (y_tr.flatten() <= ZERO_THRESHOLD).astype(np.float32).reshape(-1, 1)
    yte_zero = (y_te.flatten() <= ZERO_THRESHOLD).astype(np.float32).reshape(-1, 1)
    print(f"[ゲート] 0.0ラベル {int(ytr_zero.sum())} 行 / 非0.0 {int(len(ytr_zero)-ytr_zero.sum())} 行")
    gate = build_gate(Xtr.shape[1])
    gw = base_w / base_w.mean()
    gate.fit(Xtr, ytr_zero, sample_weight=gw, validation_data=(Xte, yte_zero),
             epochs=epochs, batch_size=64, verbose=1,
             callbacks=[EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True),
                        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6)])

    # --- 2段目: 非0.0のみの回帰器 ---
    nz_tr = y_tr.flatten() > ZERO_THRESHOLD
    nz_te = y_te.flatten() > ZERO_THRESHOLD
    Xtr_nz, ytr_nz = Xtr[nz_tr], y_tr[nz_tr]
    Xte_nz, yte_nz = Xte[nz_te], y_te[nz_te]
    print(f"\n[回帰器] 学習 {len(Xtr_nz)} 行 / テスト {len(Xte_nz)} 行（非0.0のみ）")

    w_nz, _ = label_sample_weights(ytr_nz, label_weight, lds_ks, lds_sigma)
    w_nz = w_nz * base_w[nz_tr]
    ceiling = (ytr_nz.flatten() >= CEILING_LABEL_THRESHOLD) & is_stop[nz_tr]
    w_nz = w_nz * np.where(ceiling, CEILING_LABEL_WEIGHT, 1.0).astype(np.float32)
    w_nz = (w_nz / w_nz.mean()).astype(np.float32)

    if head == "hl_gauss":
        centers, width = hl.make_centers(bins, guard_bins)
        sigma = sigma_ratio * width
        print(f"[回帰器] HL-Gaussian: ビン{len(centers)}個 "
              f"[{centers[0]:.3f}, {centers[-1]:.3f}] 幅={width:.4f} σ={sigma:.4f}")
        t_tr = hl.gaussian_bin_targets(ytr_nz.flatten(), centers, width, sigma)
        t_te = hl.gaussian_bin_targets(yte_nz.flatten(), centers, width, sigma)
        monitor = "val_expected_mae"
    else:
        print("[回帰器] スカラー回帰ヘッド（Huber）")
        centers, t_tr, t_te, monitor = None, ytr_nz, yte_nz, "val_loss"

    model = build_regressor(Xtr_nz.shape[1], head, centers)
    hist = model.fit(Xtr_nz, t_tr, sample_weight=w_nz, validation_data=(Xte_nz, t_te),
                     epochs=epochs, batch_size=64, verbose=1,
                     callbacks=[EarlyStopping(monitor=monitor, patience=30, restore_best_weights=True),
                                ReduceLROnPlateau(monitor=monitor, factor=0.5, patience=10, min_lr=1e-6)])
    plot_curve(hist, plot_path, head)

    # --- 合成モデルの評価（推論時と同一の合成ロジック）---
    gate_prob = gate.predict(Xte, verbose=0).flatten()
    raw = model.predict(Xte, verbose=0)
    reg = (regressor_value(raw, centers, readout, readout_pmin, readout_eps)
           if head == "hl_gauss" else np.clip(raw.flatten(), 0.0, 1.0))
    combined = compose_reward(reg, gate_prob, composition,
                              gate_threshold=gate_threshold, floor_eps=floor_eps)
    # 0.0 をどれだけ出せているか（DQNが受け取るペナルティの強さに直結する）
    _z = y_te.flatten() <= ZERO_THRESHOLD
    if _z.any():
        _p0 = (np.clip(np.round(combined * 10).astype(int), 0, 10) == 0)
        print(f"\n[合成: {composition}] ラベル0.0 {int(_z.sum())} 行のうち "
              f"0.0 と出せたのは {int(_p0[_z].sum())} 行（{_p0[_z].mean():.1%}）")
    yf = y_te.flatten()
    print(f"\n[合成モデル] テストMAE: {np.abs(combined - yf).mean():.4f}")
    zm = yf <= ZERO_THRESHOLD
    if zm.any():
        print(f"[合成モデル] ラベル0.0のうち予測0.25超（報酬リーク）: "
              f"{(combined[zm] > 0.25).mean():.1%}（平均予測 {combined[zm].mean():.3f}）")
    if (~zm).any():
        print(f"[合成モデル] 非0.0ラベルのMAE: {np.abs(combined[~zm] - yf[~zm]).mean():.4f}")
    # 駅停車中の行だけのMAE（発車判断が学習できているかの確認）
    dwell_te = Xs_te[:, dwell_col] >= 0.5
    if dwell_te.any():
        print(f"[合成モデル] 駅停車中の行のMAE: {np.abs(combined[dwell_te] - yf[dwell_te]).mean():.4f}"
              f"（{int(dwell_te.sum())} 行）")

    plot_label_heatmap(yf, combined, heatmap_path)
    plot_label_distribution(yf, combined, dist_path)
    if compare_path:
        plot_value_comparison(df_all.iloc[idx_te].reset_index(drop=True), yf, combined, compare_path)

    if backup:
        backup_production_models()
    model.save(CFG.REWARD_MODEL_PATH)
    gate.save(CFG.REWARD_GATE_PATH)
    joblib.dump(scaler, CFG.REWARD_SCALER_PATH)
    manifest = {
        "state_feature_cols": state_cols,
        "mode_classes_onehot": rf.MODE_CLASSES,
        "state_dim": state_dim,
        "input_dim": state_dim + rf.MODE_DIM,
        "regressor_head": (hl.head_manifest(bins, guard_bins, sigma_ratio)
                           if head == "hl_gauss" else hl.scalar_head_manifest()),
        "label_weight": label_weight,
        # 推論側はこのキーでモードの渡し方を決める（キーが無い旧世代は onehot）
        "mode_encoding": mode_encoding,
        "lds_ks": lds_ks if label_weight == "lds" else None,
        "lds_sigma": lds_sigma if label_weight == "lds" else None,
    }
    # 推論側はここを読んで合成を決める。head_manifest() の既定は 'soft' なので必ず上書きする。
    manifest["regressor_head"]["composition"] = composition
    manifest["regressor_head"]["gate_threshold"] = gate_threshold
    manifest["regressor_head"]["hard_floor_eps"] = floor_eps
    manifest["regressor_head"]["readout"] = readout
    manifest["regressor_head"]["readout_pmin"] = readout_pmin
    manifest["regressor_head"]["readout_eps"] = readout_eps
    with open(CFG.REWARD_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n保存: {CFG.REWARD_MODEL_PATH} / {CFG.REWARD_GATE_PATH} / "
          f"{CFG.REWARD_SCALER_PATH} / {CFG.REWARD_MANIFEST_PATH}")
    print(f"  → 回帰器ヘッド: {manifest['regressor_head']['head']} / "
          f"合成: {manifest['regressor_head']['composition']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="複数駅間版の報酬予測NN（蒸留）を学習する")
    ap.add_argument("--head", choices=["hl_gauss", "scalar"], default="hl_gauss")
    ap.add_argument("--bins", type=int, default=hl.DEFAULT_BINS)
    ap.add_argument("--guard-bins", type=int, default=hl.DEFAULT_GUARD)
    ap.add_argument("--sigma-ratio", type=float, default=hl.DEFAULT_SIGMA_RATIO)
    ap.add_argument("--csv-dir", default=CFG.TRAIN_CSV_DIR)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--mode-encoding", choices=["onehot", "multihot"], default="onehot",
                    help="報酬NNへのモードの渡し方（multihot＝重複する全モードに1を立てる）")
    ap.add_argument("--dwell-weight", type=float, default=DWELL_WEIGHT,
                    help=f"駅停車中の行の損失重み（既定{DWELL_WEIGHT}。停車行が多いデータでは1.0を検討）")
    ap.add_argument("--plot-curve", default="learning_curve_ymulti.png",
                    help="学習曲線の出力先")
    ap.add_argument("--plot-heatmap", default="reward_nn_heatmap_ymulti.png",
                    help="縦=LLMラベル・横=NN出力 のヒートマップの出力先")
    ap.add_argument("--plot-dist", default="reward_nn_distribution_ymulti.png",
                    help="ラベル/出力の件数を並べた棒グラフの出力先")
    ap.add_argument("--plot-compare", default="reward_nn_value_compare_ymulti.png",
                    help="LLMラベルと報酬NN出力の値を局面ごとの平均で並べた棒グラフの出力先"
                         "（同じ名前の .csv に表も書く。空文字で出さない）")
    ap.add_argument("--label-weight", choices=["lds", "inv_sqrt"], default=DEFAULT_LABEL_WEIGHT,
                    help="ラベル重み。lds=ガウス核で平滑化した密度の逆数（既定）／"
                         "inv_sqrt=素の1/√件数（2026-09-16以前の挙動）")
    ap.add_argument("--lds-ks", type=int, default=LDS_KS, help="LDSのガウス核の長さ（奇数）")
    ap.add_argument("--lds-sigma", type=float, default=LDS_SIGMA,
                    help="LDSのガウス核のσ（0.1刻みのビン単位。2.0まで上げると実質「重み無し」）")
    ap.add_argument("--composition", choices=["hard", "hard_floor", "soft"],
                    default=DEFAULT_COMPOSITION,
                    help="推論時の合成。hard=ゲート閾値超えは厳密に0.0（既定）／"
                         "hard_floor=0.0側でも回帰器の順序を係数で残す／"
                         "soft=(1−min(gate,0.9))×reg（2026-09-16以前の挙動）")
    ap.add_argument("--gate-threshold", type=float, default=GATE_THRESHOLD,
                    help="hard / hard_floor のゲート閾値")
    ap.add_argument("--floor-eps", type=float, default=HARD_FLOOR_EPS,
                    help="hard_floor で 0.0側に残す順序の係数（0.02なら出力は最大0.021）")
    ap.add_argument("--no-backup", action="store_true",
                    help="既存の本番モデルを退避せずに上書きする（既定は退避する）")
    ap.add_argument("--readout", choices=["conf_argmax", "tail_clip", "expect", "argmax"],
                    default=DEFAULT_READOUT,
                    help="HL-Gaussianの読み出し。conf_argmax=最頻ビン確率がpmin以上なら最頻ビン・"
                         "他は裾切り期待値（既定）／tail_clip=裾切り期待値／"
                         "expect=素の期待値（2026-09-17以前）／argmax=常に最頻ビン")
    ap.add_argument("--readout-pmin", type=float, default=READOUT_PMIN,
                    help="conf_argmax で最頻ビンを採用する確率しきい値（既定0.30）")
    ap.add_argument("--readout-eps", type=float, default=READOUT_EPS,
                    help="裾切りで捨てるビン確率のしきい値（0にすると裾切りをしない）")
    # 【写し v19_staging・2026-11-05】重みの初期値と学習の順の乱数の種（学習とテストの分け方は random_state=42 のまま）。
    # 健全性チェックの僅差の項目が学習ごとの揺らぎかを確かめるため。既定は今までと同じ42
    ap.add_argument("--seed", type=int, default=42, help="重みの初期値と学習の順の乱数の種（既定42）")
    a = ap.parse_args()
    np.random.seed(a.seed)
    tf.random.set_seed(a.seed)
    print(f"乱数の種: {a.seed}")
    main(csv_dir=a.csv_dir, epochs=a.epochs, head=a.head,
         bins=a.bins, guard_bins=a.guard_bins, sigma_ratio=a.sigma_ratio,
         label_weight=a.label_weight, composition=a.composition,
         lds_ks=a.lds_ks, lds_sigma=a.lds_sigma, gate_threshold=a.gate_threshold,
         floor_eps=a.floor_eps, backup=not a.no_backup,
         readout=a.readout, readout_pmin=a.readout_pmin, readout_eps=a.readout_eps,
         plot_path=a.plot_curve, heatmap_path=a.plot_heatmap, dist_path=a.plot_dist,
         compare_path=a.plot_compare,
         dwell_weight=a.dwell_weight, mode_encoding=a.mode_encoding)
