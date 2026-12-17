# -*- coding: utf-8 -*-
"""
DQN（走行用・停車用の Q網）の観測の次元を広げた重みを作る（2026-11-26・利用者の依頼「制限速度と現在速度のマージンを入れる」・設計図 §18.8）。

観測は末尾に足していく（environment_ymulti: 59 → 63〔長い停車〕→ 65〔制限速度の余裕〕）ので、最初の層（512個）の重みの行を
足すだけで広げられる。足した行は0にするので、広げた網は**元の網と同じ出力**になる（足した観測を使い始めるのは学習が進んでから）。
ほかの層・バイアスはそのまま写す。元の run は変えない（--out に新しいフォルダを作り、run_config.json も写して num_states を書き換える）。

  cd /home/haru1/apex-train
  CUDA_VISIBLE_DEVICES="" uv run python expand_dqn_obs_ymulti.py --src data_ymulti_ext5/20261123001506_split --cycle 42800 \\
      --out data_ymulti_ext5/20261126_limitobs_init            # 63 → 65次元（--to で変えられる）
  # 【2026-12-10】東西線の時刻表の観測（75 → 85次元）。山形の75次元の重みを広げて東西線の置き場に書く
  CUDA_VISIBLE_DEVICES="" uv run python expand_dqn_obs_ymulti.py --src data_ymulti_ext5/20261204_ruleobs_init --cycle 2200 \
      --to 85 --out data_ymulti_tozai/20261210_ttobs_init
"""
import argparse
import datetime
import json
import os

import numpy as np


def _build(ns, na):
    from model_ymulti import QNetworkN
    q = QNetworkN(ns, na)
    q(np.zeros((1, ns), dtype=np.float32))
    return q


def expand(src_path, ns_from, ns_to, na, out_path):
    """1つの Q網の重みを広げて保存し、元と広げた網の出力の差（ランダムな観測で）の最大を返す。"""
    q0 = _build(ns_from, na)
    q0.load_weights(src_path)
    q1 = _build(ns_to, na)
    for l0, l1 in zip(q0.layers, q1.layers):
        w0 = l0.get_weights()
        if l0 is q0.input_layer:
            k0, b0 = w0
            k1 = np.zeros((ns_to, k0.shape[1]), dtype=k0.dtype)
            k1[:ns_from] = k0
            l1.set_weights([k1, b0])
        else:
            l1.set_weights(w0)
    q1.save_weights(out_path)
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.0, 1.5, size=(2000, ns_to)).astype(np.float32)
    d = np.abs(q0(x[:, :ns_from]).numpy() - q1(x).numpy()).max()
    return float(d)


def main():
    ap = argparse.ArgumentParser(description="DQN の観測の次元を広げた重みを作る（足した入力の重みは0）")
    ap.add_argument("--src", required=True, help="元の run（run_config.json と {cycle}.weights.h5・{cycle}_dwell.weights.h5 がある）")
    ap.add_argument("--cycle", type=int, required=True)
    ap.add_argument("--to", type=int, default=65, help="広げたあとの観測の次元（既定65＝制限速度の余裕つき・75＝さらに規則の状況つき・"
                                                       "85＝さらに時刻表の観測つき〔東西線だけ・2026-12-10〕）")
    ap.add_argument("--out", required=True, help="書き出すフォルダ（無ければ作る。元の run とは別にする）")
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    src, out = os.path.abspath(a.src), os.path.abspath(a.out)
    if src == out:
        raise SystemExit("--out は元の run と別のフォルダにしてください")
    rc = json.load(open(os.path.join(src, "run_config.json"), encoding="utf-8"))
    ns_from = int(rc.get("num_states", 63))
    if a.to <= ns_from:
        raise SystemExit(f"広げたあとの次元 {a.to} が元の {ns_from} 以下です")
    os.makedirs(out, exist_ok=True)
    diffs = {}
    for suf, na in (("", 3), ("_dwell", 2)):
        name = f"{a.cycle}{suf}.weights.h5"
        p_out = os.path.join(out, name)
        if os.path.exists(p_out):
            raise SystemExit(f"もうあります（上書きしない）: {p_out}")
        diffs[name] = expand(os.path.join(src, name), ns_from, a.to, na, p_out)
    rc2 = dict(rc)
    rc2["num_states"] = a.to
    rc2["limit_obs"] = a.to >= 65
    rc2["rule_obs"] = a.to >= 75          # 【2026-12-04】規則の状況の観測（65 → 75次元）
    rc2["tt_obs"] = a.to >= 85            # 【2026-12-10】時刻表の観測（75 → 85次元・東西線だけ）
    rc2["expanded_from"] = {"run": os.path.relpath(src, os.getcwd()), "cycle": a.cycle, "num_states": ns_from,
                            "作成": datetime.datetime.now().isoformat(timespec="seconds"),
                            "how": "最初の層の重みに行を足して0にした（元の網と同じ出力）", "max_abs_diff": diffs}
    if rc.get("expanded_from"):
        rc2["expanded_from"]["previous"] = rc["expanded_from"]      # 【2026-12-10】元もほかから広げた重みなら、その記録も残す
    json.dump(rc2, open(os.path.join(out, "run_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[広げた重み] {out}（{ns_from} → {a.to} 次元・サイクル {a.cycle}）")
    for k, v in diffs.items():
        print(f"  {k}: 元の網との出力の差の最大 {v:.2e}（ランダムな観測2,000個）")


if __name__ == "__main__":
    main()
