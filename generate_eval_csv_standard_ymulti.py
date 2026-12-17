# -*- coding: utf-8 -*-
"""
**標準運転とその前後の運転が通る巡航の状態**を選び、同じ状態で3ノッチすべてを作ってLLM評価用CSVにする
（2026-10-07・設計メモ §10.29）。

報酬の健全性チェック（check_reward_sanity_ymulti.py）は「標準運転が、速すぎ・遅すぎ・這うより得か」を見る。
プロンプト v4・v5 で、通常運転の巡航の規則（v_std を上回った分だけ段階的に下げる／定速保持の力行を高く評価する）を
変えたが、学習データには定速保持の力行が23行しかなく、NNが新しい規則を学べない恐れがある。そこで、
健全性チェックが比べる状態そのもの（標準運転・v_std＋3・＋5km/h で走ったときの巡航）を評価させる。

    走り方    標準運転（standard_policy_ymulti）と、v_std＋3・＋5km/h に沿って走る運転
    場面      先行・後続・遅延のない場面と、後続が定時の場面（どちらも通常運転になる）
    選び方    通常運転の巡航の状態を、区間ごとに半分ずつ、特徴量の空間で互いに離れた順に選ぶ
    出力      選んだ状態ごとに惰行・力行・制動を1歩進めた3行（禁止された行動は除く）

使い方:
    uv run python generate_eval_csv_standard_ymulti.py --plan
    uv run python generate_eval_csv_standard_ymulti.py            # → 評価用csv_Yamagata_reeval_hold/04_…
"""
import os
import csv
import glob
import argparse
import contextlib
import io

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config_ymulti as CFG
import reward_features_ymulti as rf
import standard_policy_ymulti as SP
from environment_ymulti import EnvironmentYMulti
from generate_eval_csv_reeval_ymulti import farthest_points

OUT_DIR_DEFAULT = "評価用csv_Yamagata_reeval_hold"
OUT_NAME = "04_標準運転の巡航_3ノッチ"
SCENARIOS = [("先行・後続なし", {}),
             ("後続が定時", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0})]
OFFSETS = [(0.0, 0.6), (3.0, 0.2), (5.0, 0.2)]      # (v_std からのずれ, 選ぶ状態の割合)
TAG = {0: "C", 1: "P", 2: "B"}


def main():
    ap = argparse.ArgumentParser(description="標準運転の前後の巡航の状態を3ノッチの組で評価用CSVにする")
    ap.add_argument("--states", type=int, default=60, help="選ぶ状態の数（1状態あたり最大3行）")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule")
    # 1. 候補（通常運転の巡航の歩）を集める。状態は「その歩を進めたあと」の生の状態で特徴量を測る
    cands = []
    for sname, kw in SCENARIOS:
        for off, _share in OFFSETS:
            st, k = {}, 0
            env.reset(**kw)
            while True:
                a_ = SP.safe(env, SP.follow_action(env, st, off))
                _, _, done = env.step(a_)
                r = env.last_raw_state
                if (not env.is_dwelling and str(r["phase"]).startswith("巡航")
                        and rf.decide_mode(r) == "normal"):
                    cands.append(dict(r, _scn=sname, _off=off, _k=k))
                k += 1
                if done or k > 20000:
                    break
    c = pd.DataFrame(cands)
    X = StandardScaler().fit_transform(rf.build_state_matrix(c)[0])
    print(f"候補（通常運転の巡航の歩）{len(c):,} 歩 / 区間 {c['section'].value_counts().sort_index().to_dict()}")

    # 2. 走り方の割合 × 区間半分ずつで、互いに離れた順に選ぶ
    chosen = []
    for off, share in OFFSETS:
        for sec in sorted(c["section"].unique()):
            ix = np.where((c["_off"] == off) & (c["section"] == sec))[0]
            q = int(round(a.states * share / c["section"].nunique()))
            if len(ix) and q > 0:
                sel = farthest_points(X[ix], min(q, len(ix)), np.zeros(len(ix)))
                chosen += [int(ix[j]) for j in sel]
    pick = c.iloc[chosen]
    print(f"選んだ状態 {len(pick)}: 走り方 {pick['_off'].value_counts().to_dict()} / 区間 {pick['section'].value_counts().sort_index().to_dict()}"
          f" / v_std との差 中央 {(pick.current_speed - pick.v_std).median():+.1f}km/h")
    print(f"書き出す行 最大 {3 * len(pick)} 行（LLMが毎時60行なら約{3*len(pick)/60:.0f}時間）")
    if a.plan:
        return

    # 3. 同じ走り方で走り直し、選んだ歩の直前を保存して3ノッチを試す
    want = {}
    for r in pick.to_dict("records"):
        want.setdefault((r["_scn"], r["_off"]), set()).add(int(r["_k"]))
    rows = []
    for (sname, off), ks in want.items():
        kw = dict(SCENARIOS)[sname]
        env.reset(**kw)
        st, k = {}, 0
        while k <= max(ks):
            a_ = SP.safe(env, SP.follow_action(env, st, off))
            if k in ks:
                snap = env.snapshot()
                # 禁止のフラグは元の状態で1回だけ取る（2026-10-20。以前はループの中で、1つ前に試したノッチを進めたあとの状態で
                # 判定しており、禁止の境目の近くで許される力行の行が抜けたり、禁止された力行の行が混ざったりした）
                forb = list(env.forbidden_action)
                for b in range(3):
                    if forb[b]:
                        continue
                    env.restore(snap)
                    env.step(b)
                    raw = dict(env.last_raw_state)
                    raw["run_id"] = f"04__standard__{sname}__off{off:+.0f}__k{k}__{TAG[b]}"
                    raw["reeval_src"] = f"standard_policy/{sname}/v_std{off:+.0f}"
                    raw["reeval_key"] = raw["run_id"]
                    rows.append(raw)
                env.restore(snap)
            env.step(a_)
            k += 1
    os.makedirs(a.out_dir, exist_ok=True)
    cols = list(rf.RAW_COLS) + ["reeval_src", "reeval_key"]
    path = os.path.join(a.out_dir, f"{OUT_NAME}.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {cc: ("" if r.get(cc) is None else r.get(cc, "")) for cc in cols}
            for cc in rf.LLM_OUTPUT_COLS:
                out[cc] = ""
            w.writerow(out)
    print(f"  → {path}  {len(rows)} 行")


if __name__ == "__main__":
    main()
