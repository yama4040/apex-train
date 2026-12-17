# -*- coding: utf-8 -*-
"""
**v7 で新しく出会う状態**を3ノッチの組でLLM評価用CSVにする（2026-10-14・設計メモ §10.33）。

    01_駅間停車防止と遅延回復の境目
        DQNのテスト走行を再生し、駅間停車防止＋遅延回復が重なる局面のうち、先行クリア残時間が 0〜60 秒の状態。
        LLM は クリア残30秒以下で遅延回復を重んじる（学習データで100%）が、該当の学習行が16行しかなく、
        報酬NNは30秒の境目で力行と惰行の順序を入れ替えられていない（DQNの走行で、クリア残0〜30秒の歩のうち
        報酬NNが力行を最良にしたのは42%）。境目の前後をクリア残時間の帯ごとに均して選ぶ。
    02_遅延回復_制限速度ぎりぎり
        遅延回復の理想（check_reward_sanity_ymulti.recover_near_limit。v7 の規則どおりに制限速度ぎりぎりまで使う）で
        遅れのあるシナリオを走らせたときに通る状態。v6 までの走り方は遅れていても v_std 付近で走っていたので、
        区間1で v_std＋10〜15km/h（制限速度の手前）を走る遅延回復の状態は学習データにほとんど無い。
        区間 × 遅延回復の局面（rule_reward_ymulti.delay_recovery_case）ごとに均して選ぶ。

出力は 評価用csv_Yamagata_v7_new/（評価は 評価済ログ_Yamagata_v7_new/ へ。refresh_train_data_ymulti の SOURCES に登録済み）。

使い方:
    uv run python generate_eval_csv_v7new_ymulti.py --plan            # 候補の数だけ表示
    uv run python generate_eval_csv_v7new_ymulti.py                   # 既定: 境目40状態＋遅延回復40状態（各3ノッチ・240行）
    uv run python generate_eval_csv_v7new_ymulti.py --run data_ymulti/<run> --border 60 --recovery 60
"""
import argparse
import contextlib
import csv
import glob
import io
import json
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

import check_reward_sanity_ymulti as CK
import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
from actions import Actions
from environment_ymulti import EnvironmentYMulti

NOTCH = {"惰行中": int(Actions.coasting), "力行（加速）中": int(Actions.acceleration), "ブレーキ（減速）中": int(Actions.deceleration)}
NOTCH_TAG = {int(Actions.coasting): "C", int(Actions.acceleration): "P", int(Actions.deceleration): "B"}
OUT_DIR_DEFAULT = "評価用csv_Yamagata_v7_new"
RUN_DEFAULT = "data_ymulti/20261012175044_split"
CLEAR_BINS = [0, 10, 20, 30, 40, 50, 60]           # 境目の前後を均すクリア残時間の帯[秒]
RECOVERY_SCENARIOS = [                             # (名前, reset引数)
    ("Sim2_EgoDelay15s", {"delay": 15.0}),
    ("Sim2_EgoDelay30s", {"delay": 30.0}),
    ("Sim2_EgoDelay60s", {"delay": 60.0}),
    ("Sim2_EgoDelay90s", {"delay": 90.0}),
    ("Sim3_v65_hw120_b30_c30_EgoDelay30s", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "delay": 30.0}),
    ("Sim5_Bwd0s_EgoDelay30s", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": 0.0,
                                "delay": 30.0}),
]


def _modes(raw):
    return [m[0] for m in rf.active_modes(raw)]


def _spread(cands, key, n, rng):
    """候補を key ごとに均して n 個選ぶ（各組から順番に1つずつ。組の中は乱数の順）。"""
    groups = defaultdict(list)
    for c in cands:
        groups[key(c)].append(c)
    for g in groups.values():
        rng.shuffle(g)
    out, ks = [], sorted(groups)
    while len(out) < n and any(groups[k] for k in ks):
        for k in ks:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def triplet(env, snap, tag, src):
    """保存した状態から、許される各ノッチを1歩ずつ試した生の状態の組。"""
    rows = []
    for b in range(3):
        env.restore(snap)
        if env.forbidden_action[b]:
            continue
        env.step(b)
        raw = dict(env.last_raw_state)
        raw["run_id"] = f"{tag}__{NOTCH_TAG[b]}"
        raw["visit_src"] = src
        rows.append(raw)
    env.restore(snap)
    return rows


# ---------------------------------------------------------------------------
# 01 駅間停車防止＋遅延回復の境目（DQNのテスト走行を再生）
# ---------------------------------------------------------------------------
def border_candidates(env, run_dir, cycles):
    cands = []
    for meta_p in sorted(glob.glob(os.path.join(run_dir, "*_meta.json"))):
        m = re.match(r".*/(\d+)_(\d+)_meta\.json$", meta_p)
        if not m or int(m.group(1)) not in cycles:
            continue
        c, ci = int(m.group(1)), int(m.group(2))
        meta = json.load(open(meta_p, encoding="utf-8"))
        kw = meta.get("kw")
        if kw is None:
            continue
        log = pd.read_csv(meta_p[:-len("_meta.json")] + ".csv", low_memory=False)
        env.reset(**kw)
        for k, row in enumerate(log.itertuples(index=False)):
            raw = env.last_raw_state
            env.step(NOTCH[row.current_notch])
            if abs(env.last_raw_state["position"] - row.position) > 1e-6:
                break
            raw = env.last_raw_state
            if raw.get("is_dwelling") or str(raw.get("phase", "")).startswith("次駅への減速"):
                continue
            if _modes(raw) != ["anti_mid_stop", "delay_recovery"]:
                continue
            clear = float(raw.get("forward_clear_remaining_time") or 0.0)
            if 0.0 <= clear <= CLEAR_BINS[-1]:
                cands.append({"c": c, "ci": ci, "k": k, "kw": kw, "clear": clear})
    return cands


def border_rows(env, run_dir, picked):
    """選んだ歩の直前の状態から3ノッチを試す（同じ操作列で再生し直す）。"""
    out = []
    by_case = defaultdict(list)
    for p in picked:
        by_case[(p["c"], p["ci"])].append(p["k"])
    runname = os.path.basename(run_dir.rstrip("/"))
    for (c, ci), ks in sorted(by_case.items()):
        log = pd.read_csv(os.path.join(run_dir, f"{c}_{ci}.csv"), low_memory=False)
        meta = json.load(open(os.path.join(run_dir, f"{c}_{ci}_meta.json"), encoding="utf-8"))
        env.reset(**meta["kw"])
        want = set(ks)
        for k, row in enumerate(log.itertuples(index=False)):
            if k > max(want):
                break
            if k in want:
                snap = env.snapshot()
                out += triplet(env, snap, f"01__{runname}__c{c}__ci{ci}__k{k}", f"{runname}/{c}_{ci}.csv#{k}")
            env.step(NOTCH[row.current_notch])
    return out


# ---------------------------------------------------------------------------
# 02 遅延回復の理想で走ったときに通る状態
# ---------------------------------------------------------------------------
def recovery_candidates(env):
    cands = []
    for sname, kw in RECOVERY_SCENARIOS:
        env.reset(**kw)
        st = {}
        for k in range(4000):
            if env.is_dwelling:
                a = CK.P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else CK.B
                st = {}
            else:
                a = CK.recover_near_limit(env, st)
            if env.forbidden_action[a]:
                a = CK.B if not env.forbidden_action[CK.B] else [i for i in range(3) if not env.forbidden_action[i]][0]
            raw_before = env.last_raw_state
            _, _r, done = env.step(a)
            raw = env.last_raw_state
            if (not raw.get("is_dwelling") and not str(raw.get("phase", "")).startswith(("次駅への減速", "駅停車完了"))
                    and "delay_recovery" in _modes(raw)):
                cands.append({"scn": sname, "kw": kw, "k": k, "sec": int(raw["section"]),
                              "case": RR.delay_recovery_case(raw)[0]})
            if done:
                break
    return cands


def recovery_rows(env, picked):
    out = []
    by_scn = defaultdict(list)
    for p in picked:
        by_scn[p["scn"]].append(p)
    for sname, ps in by_scn.items():
        kw = ps[0]["kw"]
        want = {p["k"] for p in ps}
        env.reset(**kw)
        st = {}
        for k in range(max(want) + 1):
            if env.is_dwelling:
                a = CK.P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else CK.B
                st = {}
            else:
                a = CK.recover_near_limit(env, st)
            if env.forbidden_action[a]:
                a = CK.B if not env.forbidden_action[CK.B] else [i for i in range(3) if not env.forbidden_action[i]][0]
            if k in want:
                snap = env.snapshot()
                out += triplet(env, snap, f"02__v7理想__{sname}__k{k}", f"recover_near_limit/{sname}#{k}")
            env.step(a)
    return out


def write(path, rows):
    cols = list(rf.RAW_COLS) + ["visit_src"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = {k: ("" if r.get(k) is None else r.get(k, "")) for k in cols}
            for k in rf.LLM_OUTPUT_COLS:
                r[k] = ""
            w.writerow(r)
    print(f"  → {path}  {len(rows)} 行")


def main():
    ap = argparse.ArgumentParser(description="v7 で新しく出会う状態を3ノッチの組でLLM評価用CSVにする")
    ap.add_argument("--run", default=RUN_DEFAULT, help="境目の状態を取るDQNの run ディレクトリ")
    ap.add_argument("--cycles", type=int, nargs="*", default=None, help="使うテストのサイクル（既定: 最後の10回分を1000刻み）")
    ap.add_argument("--border", type=int, default=40, help="境目の状態の数（各3ノッチ）")
    ap.add_argument("--recovery", type=int, default=40, help="遅延回復の状態の数（各3ノッチ）")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule")

    cyc_all = sorted({int(m.group(1)) for p in glob.glob(os.path.join(a.run, "*_0.csv"))
                      if (m := re.match(r".*/(\d+)_0\.csv$", p))})
    cycles = set(a.cycles) if a.cycles else set([c for c in cyc_all if c % 1000 == 0][-10:])
    bc = border_candidates(env, a.run, cycles)
    bins = pd.cut([c["clear"] for c in bc], CLEAR_BINS, include_lowest=True).value_counts().sort_index() if bc else {}
    print(f"01 境目の候補: {len(bc)} 歩（{a.run} のサイクル {sorted(cycles)}）")
    if len(bc):
        print("   クリア残時間の帯ごと:", {str(k): int(v) for k, v in bins.items()})
    rc = recovery_candidates(env)
    print(f"02 遅延回復の候補: {len(rc)} 歩")
    if rc:
        print("   区間×局面:", pd.Series([f"区間{c['sec']}・{c['case'][:24]}" for c in rc]).value_counts().to_dict())
    if a.plan:
        return
    bp = _spread(bc, lambda c: int(np.digitize(c["clear"], CLEAR_BINS[1:-1])), a.border, rng)
    rp = _spread(rc, lambda c: (c["sec"], c["case"]), a.recovery, rng)
    os.makedirs(a.out_dir, exist_ok=True)
    write(os.path.join(a.out_dir, "01_駅間停車防止と遅延回復の境目.csv"), border_rows(env, a.run, bp))
    write(os.path.join(a.out_dir, "02_遅延回復_制限速度ぎりぎり.csv"), recovery_rows(env, rp))


if __name__ == "__main__":
    main()
