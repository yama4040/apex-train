# -*- coding: utf-8 -*-
"""
東西線の報酬NN（T7・2026-11-23）。山形のラベル（5駅の学習データ置き場）と東西線のラベルをつないで学ぶ。

報酬NN の入力の特徴量には、標準運転曲線・物理・運転時分などを路線の設定から読んで作るものがある。そのため
**行の路線の設定で**特徴量を作る（山形の行は YMULTI_ROUTE=ext5、東西線の行は YMULTI_ROUTE=tozai の別の工程で計算する）。
出どころごとの特徴量は reward_feature_cache_tozai_ymulti/ に控え、学習データ置き場の CSV と特徴量を作るモジュールが
変わっていなければ使い回す。学習そのもの（ゲート・回帰器・合成・保存）は train_reward_network_ymulti.main をそのまま使う
（読み込みの load_data だけを、つないだ特徴量を返すものに差し替える）。状態の特徴量の並び（STATE_FEATURE_COLS）は路線で同じ。

保存先は東西線の設定の報酬NN のフォルダ（既定 reward_nn_tozai_ymulti/。--nn-dir で変えられる）。DQN の入口
apex_tozai_ymulti.py はこのフォルダを読む。

  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai uv run python refresh_train_data_ymulti.py          # 先に東西線の学習データ置き場を作る
  uv run python train_reward_network_tozai_ymulti.py                      # reward_nn_tozai_ymulti/ に保存（種42）
  uv run python train_reward_network_tozai_ymulti.py --seed 3 --nn-dir reward_nn_tozai_ymulti_seed3
  uv run python train_reward_network_tozai_ymulti.py --features-only      # 特徴量の控えだけ作る
"""
import os
import sys
import json
import glob
import pickle
import hashlib
import argparse
import subprocess

ROOT = os.path.abspath(os.path.dirname(__file__))
# (控えの名前, YMULTI_ROUTE, 学習データ置き場, 名前, そのほかの環境変数, 無くてもよいか)
# 【2026-12-17】東西線の7時台（YMULTI_TOZAI_TT=7）の置き場を足した。7時台の行は7時台の設定で特徴量を作る（8時台の工程は YMULTI_TOZAI_TT=8 を明示）。
# 7時台の置き場は、7時台の評価が終わって refresh_train_data_ymulti を YMULTI_TOZAI_TT=7 で動かすまで無いので、無ければ外して学ぶ
PARTS = [
    ("ext5", "ext5", "train_reward_csv_direct_Yamagata_ext5", "山形", {}, False),
    ("tozai", "tozai", "train_reward_csv_direct_Tozai_ymulti", "東西線", {"YMULTI_TOZAI_TT": "8"}, False),
    ("tozai7", "tozai", "train_reward_csv_direct_Tozai7_ymulti", "東西線7時台", {"YMULTI_TOZAI_TT": "7"}, True),
]


def active_parts():
    """学習に使う工程（無くてもよい置き場が空なら外す）。"""
    out = []
    for key, route, csv_dir, name, env, optional in PARTS:
        if optional and not glob.glob(os.path.join(csv_dir, "*.csv")):
            print(f"[学習データ] {name}の置き場 {csv_dir}/ がまだ無いので外します")
            continue
        out.append((key, route, csv_dir, name, env, optional))
    return out
CACHE_DIR = "reward_feature_cache_tozai_ymulti"
LINE_COL = "_路線"


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _csv_sig(csv_dir):
    return sorted((os.path.basename(p), os.path.getsize(p), int(os.path.getmtime(p)))
                  for p in glob.glob(os.path.join(csv_dir, "*.csv")))


def _cache_paths(key, mode_encoding):
    base = os.path.join(CACHE_DIR, f"{key}_{mode_encoding}")
    return base + ".npz", base + "_rows.pkl", base + "_meta.json"


def _cache_ok(key, csv_dir, mode_encoding):
    npz, pkl, meta = _cache_paths(key, mode_encoding)
    if not all(os.path.exists(p) for p in (npz, pkl, meta)):
        return False, "控えが無い"
    m = json.load(open(meta, encoding="utf-8"))
    if [list(x) for x in _csv_sig(csv_dir)] != m["csv_sig"]:
        return False, "学習データ置き場の CSV が変わった"
    for p, h in m["module_sha1"].items():
        if not os.path.exists(p) or _sha1(p) != h:
            return False, f"特徴量を作るモジュールが変わった（{os.path.basename(p)}）"
    return True, ""


def extract(key, route, csv_dir, mode_encoding):
    """（別の工程・YMULTI_ROUTE=route で呼ぶ）学習データ置き場を読み、その路線の設定で特徴量を作って控える。"""
    import config_ymulti as CFG
    assert CFG.ROUTE == route, (CFG.ROUTE, route)
    if key == "tozai7":
        assert CFG.TOZAI_TT == "7", CFG.TOZAI_TT
    elif route == "tozai":
        assert CFG.TOZAI_TT == "8", CFG.TOZAI_TT
    import train_reward_network_ymulti as T
    X, mo, y, cols, df = T.load_data(csv_dir, mode_encoding, return_df=True)
    npz, pkl, meta = _cache_paths(key, mode_encoding)
    os.makedirs(CACHE_DIR, exist_ok=True)
    import numpy as np
    np.savez_compressed(npz, X=X, mo=mo, y=y)
    df.reset_index(drop=True).to_pickle(pkl)
    mods = {}
    for mod in list(sys.modules.values()):
        p = getattr(mod, "__file__", None)
        if p and os.path.abspath(p).startswith(ROOT + os.sep) and ".venv" not in p and p.endswith(".py"):
            mods[os.path.relpath(os.path.abspath(p), ROOT)] = _sha1(p)
    json.dump({"key": key, "route": route, "csv_dir": csv_dir, "tozai_tt": getattr(CFG, "TOZAI_TT", None), "rows": int(len(y)), "state_cols": list(cols),
               "csv_sig": [list(x) for x in _csv_sig(csv_dir)], "module_sha1": mods},
              open(meta, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[特徴量の控え] {key}: {len(y):,} 行・{X.shape[1]} 次元 → {npz}")


def ensure_features(mode_encoding, rebuild=False):
    for key, route, csv_dir, name, envx, _opt in active_parts():
        if not glob.glob(os.path.join(csv_dir, "*.csv")):
            raise FileNotFoundError(f"{name}の学習データ置き場 {csv_dir}/ に CSV がありません"
                                    + ("（先に YMULTI_ROUTE=tozai uv run python refresh_train_data_ymulti.py）" if route == "tozai" else ""))
        ok, why = _cache_ok(key, csv_dir, mode_encoding)
        if ok and not rebuild:
            print(f"[特徴量の控え] {name}（{key}）: 使い回す")
            continue
        print(f"[特徴量の控え] {name}（{key}）: 作り直す（{why or '指定'}）", flush=True)
        env = dict(os.environ, YMULTI_ROUTE=route, CUDA_VISIBLE_DEVICES="", TF_CPP_MIN_LOG_LEVEL="2", **envx)
        env.pop("YMULTI_REWARD_NN_DIR", None)
        subprocess.run([sys.executable, os.path.abspath(__file__), "--extract", key, route, csv_dir,
                        "--mode-encoding", mode_encoding], check=True, env=env, cwd=ROOT)


def load_joined(mode_encoding):
    import numpy as np
    import pandas as pd
    Xs, mos, ys, dfs, cols0 = [], [], [], [], None
    for key, route, csv_dir, name, _envx, _opt in active_parts():
        npz, pkl, meta = _cache_paths(key, mode_encoding)
        z = np.load(npz)
        m = json.load(open(meta, encoding="utf-8"))
        if cols0 is None:
            cols0 = m["state_cols"]
        elif m["state_cols"] != cols0:
            raise ValueError(f"{name}の特徴量の並びが山形と違います（STATE_FEATURE_COLS を確かめる）")
        d = pd.read_pickle(pkl)
        d[LINE_COL] = name
        Xs.append(z["X"]); mos.append(z["mo"]); ys.append(z["y"]); dfs.append(d)
        print(f"  {name}: {len(z['y']):,} 行")
    X, mo, y = np.vstack(Xs), np.vstack(mos), np.vstack(ys)
    df = pd.concat(dfs, ignore_index=True)
    print(f"つないだ学習データ: {len(y):,} 行")
    return X, mo, y, cols0, df


def main():
    ap = argparse.ArgumentParser(description="東西線の報酬NN（山形＋東西線のラベル・行の路線の設定で特徴量を作る）")
    ap.add_argument("--extract", nargs=3, metavar=("KEY", "ROUTE", "CSV_DIR"), help=argparse.SUPPRESS)
    ap.add_argument("--nn-dir", default="reward_nn_tozai_ymulti", help="保存先の報酬NN のフォルダ（YMULTI_REWARD_NN_DIR）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--mode-encoding", choices=["onehot", "multihot"], default="onehot")
    ap.add_argument("--rebuild-features", action="store_true", help="特徴量の控えを必ず作り直す")
    ap.add_argument("--features-only", action="store_true", help="特徴量の控えだけ作って終わる")
    ap.add_argument("--no-backup", action="store_true", help="保存先に前の報酬NN があっても退避しない")
    ap.add_argument("--plot-dir", default=None, help="図の置き場（既定は保存先のフォルダ）")
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.extract:
        extract(a.extract[0], a.extract[1], a.extract[2], a.mode_encoding)
        return 0
    ensure_features(a.mode_encoding, a.rebuild_features)
    if a.features_only:
        return 0

    os.environ["YMULTI_ROUTE"] = "tozai"                 # 保存先・推論の設定は東西線（config_ymulti を読む前）
    os.environ["YMULTI_REWARD_NN_DIR"] = a.nn_dir
    import numpy as np
    import tensorflow as tf
    import config_ymulti as CFG
    assert CFG.LINE == "tozai" and CFG.REWARD_NN_DIR == a.nn_dir, (CFG.LINE, CFG.REWARD_NN_DIR)
    import train_reward_network_ymulti as T
    os.makedirs(a.nn_dir, exist_ok=True)
    plot_dir = a.plot_dir or a.nn_dir
    os.makedirs(plot_dir, exist_ok=True)

    joined = load_joined(a.mode_encoding)

    def _load(csv_dir, mode_encoding="onehot", return_df=False):
        X, mo, y, cols, df = joined
        return (X, mo, y, cols, df) if return_df else (X, mo, y, cols)

    _orig_compare = T.plot_value_comparison

    def _compare(df_te, y_true, y_pred, path):
        # テストの行の路線ごとの当てはまり（学習とテストの分け方は train_reward_network_ymulti.main と同じ）
        err = np.abs(np.asarray(y_pred) - np.asarray(y_true))
        dw = df_te["is_dwelling"].astype(float).values >= 0.5 if "is_dwelling" in df_te.columns else np.zeros(len(df_te), bool)
        print("\n[路線ごとのテストMAE]")
        for name in df_te[LINE_COL].unique():
            m = (df_te[LINE_COL] == name).values
            print(f"  {name}: {err[m].mean():.4f}（{int(m.sum())} 行）・走行中 {err[m & ~dw].mean():.4f}・駅停車中 "
                  + (f"{err[m & dw].mean():.4f}" if (m & dw).any() else "—"))
        return _orig_compare(df_te, y_true, y_pred, path)

    T.load_data = _load
    T.plot_value_comparison = _compare
    np.random.seed(a.seed)
    tf.random.set_seed(a.seed)
    print(f"乱数の種: {a.seed}・保存先 {a.nn_dir}/")
    T.main(csv_dir="（山形の5駅＋東西線の学習データ置き場）", epochs=a.epochs, backup=not a.no_backup,
           plot_path=os.path.join(plot_dir, "学習曲線.png"), heatmap_path=os.path.join(plot_dir, "ヒートマップ.png"),
           dist_path=os.path.join(plot_dir, "分布.png"), compare_path=os.path.join(plot_dir, "値の比較.png"),
           mode_encoding=a.mode_encoding)
    with open(os.path.join(a.nn_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write("東西線の報酬NN（train_reward_network_tozai_ymulti.py）。学習データ: "
                + "・".join(f"{name} {csv_dir}/（{key} の設定で特徴量）" for key, route, csv_dir, name, _e, _o in active_parts())
                + f"。乱数の種 {a.seed}。\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
