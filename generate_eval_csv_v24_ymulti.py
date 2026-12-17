# -*- coding: utf-8 -*-
"""
v24 の評価用CSV（2026-11-16・利用者の判断・設計メモ §10.113。写し v23_staging から動かす）。

利用者（11/16）: 「運転調整が仮に長引いても、駅を出発させて構いません。ただし、速度調整は状況に応じて駅間停車防止モードと同じような調整が
できることが望ましい。先行との距離や出発有無に応じて、調整できるようにしてください（テストケース21などの走りのように）」。
v24 では「出発してよい」と判断した指令（運転調整など）で出発したあと、当該駅が次駅で先行がまだ当該駅を発車していないあいだは、
発車した直後から団子運転の帯で走る（stop_forecast_ymulti.dispatch_go_band）。延びを観測して惰行するのは見込みで抑えられるときだけ。

  00_試し.csv              02 の区分ごとに1状態（規則どおりのラベルが付くかを先に確かめる）
  01_基準変更_v24.csv      学習データ置き場・v23 の評価済み・v22b の評価用データのうち、v24 で基準が変わる行（changed_in_v24。元の run_id・時刻・ノッチ・位置のまま
                           書くので、作り直しで古いラベルと置き換わる）
  02_指令で出発したあとの帯.csv  運転調整 × 当該駅 × 先行の当該駅での停車 45〜210秒 × 後続（なし・定時）を、規則どおり（v24 の1歩貪欲）・
                           標準運転・標準運転のあと規則どおり・v_std より遅く走る で走らせ、当該駅へ向かう区間の状態（帯・延びを観測・抑えられる・
                           停止限界で待つ・先行の発車後）× 3ノッチ
参考/ に状態の一覧と v23・v24 の規則の値。

    cd /home/haru1/apex-train
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v23_staging/generate_eval_csv_v24_ymulti.py --plan    # 候補の数と区分だけ
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v23_staging/generate_eval_csv_v24_ymulti.py           # 書き出す
    uv run python v23_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v24 --out-dir 評価済ログ_Yamagata_v24 --dry-run
"""
import os
import re
import io
import csv
import glob
import time
import argparse
import contextlib
from collections import defaultdict

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import stop_forecast_ymulti as SF
import check_reward_sanity_ymulti as CK
import generate_eval_csv_coverage_ymulti as COV
import prompt_versions_ymulti as PV
from refresh_train_data_ymulti import state_key
from environment_ymulti import EnvironmentYMulti

assert getattr(CFG, "DISPATCH_GO_BAND", False), "v24 の写し（v23_staging）から動かすこと"
C_, P_, B_ = COV.C_, COV.P_, COV.B_
OUT_DIR = "評価用csv_Yamagata_v24"
DURS = (45, 70, 90, 120, 150, 180, 210)
POLS = (("rule",), ("std",), ("std_rule", 30.0), ("std_rule", 60.0), ("slow", -20.0))
PREFIX = re.compile(r"^(\d\d__|P\d?__|R\d\d__)+")
LABEL_COLS = set(rf.LLM_OUTPUT_COLS) | {"llm_mode", "llm_dispatch", "checks", "reason", "reward", "mode"}


def scenarios():
    out = []
    for ti in range(len(CFG.DISPATCH_TEXTS["adjust"])):
        for st in (1, 2):
            for dur in DURS:
                for bwd in (None, 0.0):
                    disp = {"type": "adjust", "station": st, "text": CFG.DISPATCH_TEXTS["adjust"][ti]}
                    kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, "adjust", st), "headway": 120.0, "dispatch": disp,
                          "forward_dwell": {st: float(dur)}}
                    if st == 1:
                        kw["start_dwell"] = True
                    if bwd is not None:
                        kw["backward_delay"] = bwd
                    out.append((f"adjust{ti}_st{st}_d{dur}_{'bwd0' if bwd is not None else 'nob'}", st, kw))
    return out


def jobs_of(scen):
    return [(name, st, kw, pol) for name, st, kw in scen for pol in POLS]


def job_tag(job):
    name, st, kw, pol = job
    return f"{name}__{pol[0]}{'' if len(pol) == 1 else int(abs(pol[1]))}"


def _make_env():
    with contextlib.redirect_stdout(io.StringIO()):
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)


def run_action(env, pol, sst, t_sec):
    """当該駅へ向かう区間の走行の操作（ほかの区間は規則の1歩貪欲）。t_sec はこの区間を走り始めてからの秒。"""
    if pol[0] == "rule":
        return CK.rule_greedy(env, sst)
    if pol[0] == "std" or (pol[0] == "std_rule" and t_sec < pol[1]):
        return CK.follow()(env, sst)
    if pol[0] == "slow":
        return CK.follow(pol[1])(env, sst)
    return CK.rule_greedy(env, sst)


def phase_of(env, raw):
    if env.forward_departed_next == "発車済み":
        return "先行の発車後（60秒以内）" if env.forward_since_departed_next <= 60.0 else None
    if RR.waiting_at_limit(raw):
        return "停止限界の手前で待つ"
    on, low, top, risk = SF.band_from_raw(raw)
    if not on:
        return None
    if risk:
        return "抑えられる（延びを観測して惰行・這う）" if RR.sudden_delay_observed(raw) else "抑えられる（上限で抑えた帯）"
    if RR.sudden_delay_observed(raw):
        return "帯（延びを観測・まだ抑えられない）"
    return "帯（延びを観測する前）"


def speed_rel(raw):
    on, low, top, _risk = SF.band_from_raw(raw)
    v = float(raw.get("current_speed") or 0.0)
    if not on or low is None:
        return "0〜15" if v < 15 else ("15〜35" if v < 35 else "35〜")
    if v < low:
        return "下端より遅い"
    return "上端以上" if v >= top else "帯の中"


def walk(env, job, on_state, max_steps=4000):
    name, st, kw, pol = job
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(**kw)
    sst = {"braking": False}
    t_sec = 0.0
    for k in range(max_steps):
        if env.is_dwelling:
            a = CK.rule_greedy(env, {"braking": False})
            sst = {"braking": False}
            t_sec = 0.0
        else:
            if env.section == st - 1:
                on_state(k)
                a = CK.apply_forbid(env, sst, run_action(env, pol, sst, t_sec))
                t_sec += env.time_step
            else:
                a = CK.apply_forbid(env, sst, CK.rule_greedy(env, sst))
            sst["last"] = a
        f = env.forbidden_action
        if f[a]:
            a = B_ if not f[B_] else [i for i in range(3) if not f[i]][0]
        _o, _r, done = env.step(a)
        if done:
            break


def _collect(items):
    env = _make_env()
    out = []
    for ji, job in items:
        name, st, kw, pol = job

        def on_state(k, ji=ji, st=st, pol=pol):
            raw = dict(env.last_raw_state) if env.last_raw_state is not None else None
            if raw is None or float(raw.get("is_dwelling") or 0) >= 0.5:
                return
            ph = phase_of(env, raw)
            if ph is None:
                return
            out.append(dict(ji=ji, k=k, st=st, pol=pol[0], phase=ph, rel=speed_rel(raw), t=float(env.t), v=float(env.speed),
                            dist=float(raw.get("dist_to_next_station") or 0.0), fdw=float(env.forward_dwell_elapsed)))
        walk(env, job, on_state)
    return out


def _variants(items):
    env = _make_env()
    out = defaultdict(list)
    for ji, job, ks in items:
        def on_state(k, ks=ks, job=job):
            if k not in ks:
                return
            fname, stratum = ks[k]
            snap = env.snapshot()
            forb = list(env.forbidden_action)
            for b in (C_, P_, B_):
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                raw["run_id"] = f"v24_{fname[:2]}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = stratum
                raw["_v24"] = float(RR.evaluate(dict(raw)))
                out[fname].append(raw)
            env.restore(snap)
        walk(env, job, on_state)
    return dict(out)


def pick_even(df, n):
    if len(df) <= n:
        return df
    idx = np.unique(np.round(np.linspace(0, len(df) - 1, n)).astype(int))
    return df.sort_values(["ji", "t"]).iloc[idx]


# =============================================================================
# 01 基準変更: 学習データ置き場・v23 の評価済み・v22b の評価用データ
# =============================================================================
def gen_of_src(src):
    from refresh_train_data_ymulti import SOURCES
    gens = dict(SOURCES)
    m = re.match(r"snap__(.+?)__\d+rows\.csv$", src)
    if m:
        return gens.get(m.group(1), "v22")
    return gens.get(src, "v22")


def changed_rows():
    frames = []
    for f in sorted(glob.glob("train_reward_csv_direct_Yamagata/*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
        d["_src"] = os.path.basename(f)
        frames.append(d)
    for p, src in ((os.path.join("評価済ログ_Yamagata_v23", "llm_evaluated_dataset_ymulti.csv"), "評価済ログ_Yamagata_v23"),):
        if os.path.exists(p):
            d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
            d["_src"] = src
            frames.append(d)
    for p in sorted(glob.glob(os.path.join("評価用csv_Yamagata_v22b", "*.csv"))):
        d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
        d["_src"] = "評価済ログ_Yamagata_v22b"
        frames.append(d)
    D = pd.concat(frames, ignore_index=True)
    run = pd.to_numeric(D.is_dwelling, errors="coerce").fillna(0) < 0.5
    cand = run & ~D.dispatch_type.astype(str).isin(["none", "nan", ""]) & (pd.to_numeric(D.dispatch_station_ahead, errors="coerce") == 1.0)
    X = D[cand].copy()
    X["_gen"] = [gen_of_src(s) for s in X["_src"]]
    keep = []
    for g, x in X.groupby("_gen"):
        with contextlib.redirect_stdout(io.StringIO()):
            m = PV.changed_in_v24(x, g if g in PV.ORDER else None)
        keep.append(x[m.values])
    Y = pd.concat(keep) if keep else X.iloc[0:0]
    # 同じ状態（作り直しの鍵）は1行に
    Y["_key"] = [state_key(r) for r in Y.to_dict("records")]
    Y = Y.drop_duplicates("_key")
    rows = []
    for src in Y.to_dict("records"):
        r = {k: v for k, v in src.items() if k not in LABEL_COLS and not str(k).startswith("_")}
        r["run_id"] = "01__" + PREFIX.sub("", str(src.get("run_id", "")))
        r["cov_stratum"] = f"基準変更_v24（{src['_src']}・{src['_gen']}）"
        r["reeval_key"] = ""
        r["_old_key"] = src["_key"]
        r["_llm_old"] = src.get("reward", np.nan)
        rows.append(r)
    return rows


def write_rows(fname, rows):
    """時刻は元の値をそのまま（repr）書く（作り直しは run_id・時刻・ノッチ・位置〔小数4桁〕で同じ状態を見分けるので、丸めると置き換わらない）。"""
    cols = list(rf.RAW_COLS) + ["cov_stratum", "reeval_key"]
    with open(os.path.join(OUT_DIR, fname), "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            o = {}
            for c in cols:
                v = r.get(c, "")
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    v = ""
                elif isinstance(v, (float, np.floating)):
                    v = repr(float(v)) if c == "time" else f"{float(v):.4f}"
                o[c] = v
            wr.writerow(o)


def check_keys(fname, rows):
    w = pd.read_csv(os.path.join(OUT_DIR, fname), low_memory=False, encoding="utf-8-sig")
    got = [state_key(r) for r in w.to_dict("records")]
    bad = sum(1 for g, r in zip(got, rows) if g != r["_old_key"])
    print(f"   作り直しの鍵の一致: {len(rows) - bad}/{len(rows)}" + ("" if not bad else "  ← 一致しない行は古いラベルと置き換わりません"), flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--n02", type=int, default=110, help="02 の状態の数")
    ap.add_argument("--reuse-candidates", action="store_true", help="coverage_ymulti/candidates_v24.pkl の候補を使う")
    a = ap.parse_args()
    t0 = time.time()
    scen = scenarios()
    jobs = jobs_of(scen)
    print(f"シナリオ {len(scen)}・走らせ方 {len(jobs)} 本 / 並列 {a.workers}", flush=True)
    from concurrent.futures import ProcessPoolExecutor
    cpath = os.path.join("coverage_ymulti", "candidates_v24.pkl")
    if a.reuse_candidates and os.path.exists(cpath):
        C = pd.read_pickle(cpath)
    else:
        chunks = [[(i, jobs[i]) for i in range(j, len(jobs), a.workers * 3)] for j in range(a.workers * 3)]
        cand = []
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(_collect, chunks):
                cand += r
        C = pd.DataFrame(cand)
        os.makedirs("coverage_ymulti", exist_ok=True)
        C.to_pickle(cpath)
    print(f"候補 {len(C):,} 状態（{time.time() - t0:.0f}秒）", flush=True)
    C["区分"] = "st" + C.st.astype(str) + "・" + C.phase + "・" + C.rel
    pd.set_option("display.width", 250)
    print(C.groupby(["st", "phase", "rel"]).size().unstack(fill_value=0).to_string())
    # 00 試し: 区分ごとに1状態（規則どおりの走り方から）
    sel = {}
    for key, g in C.groupby("区分"):
        x = g[g.pol == "rule"]
        x = x if len(x) else g
        r = x.sort_values(["ji", "t"]).iloc[len(x) // 2]
        sel[(int(r.ji), int(r.k))] = ("00_試し.csv", key)
    n00 = len(sel)
    # 02: 区分ごとに √件数で配って等間隔（00 で選んだ状態は除く）
    rest = C[~C.apply(lambda r: (int(r.ji), int(r.k)) in sel, axis=1)]
    cnt = rest.groupby("区分").size()
    w = np.sqrt(cnt)
    q = np.maximum(1, np.floor(max(a.n02 - n00, 1) * w / w.sum()).astype(int))
    n02 = 0
    for key, g in rest.groupby("区分"):
        for _, r in pick_even(g, int(q[key])).iterrows():
            sel[(int(r.ji), int(r.k))] = ("02_指令で出発したあとの帯.csv", key)
            n02 += 1
    print(f"選んだ状態: 00 試し {n00}・02 {n02}（{time.time() - t0:.0f}秒）", flush=True)
    ch = changed_rows()
    print(f"01 基準変更_v24: {len(ch)} 行（{pd.Series([r['cov_stratum'] for r in ch]).value_counts().to_dict() if ch else {}}）", flush=True)
    if a.plan:
        return
    os.makedirs(os.path.join(OUT_DIR, "参考"), exist_ok=True)
    by_job = defaultdict(dict)
    for (ji, k), v in sel.items():
        by_job[ji][k] = v
    items = [(ji, jobs[ji], ks) for ji, ks in by_job.items()]
    chunks = [items[j::a.workers * 3] for j in range(a.workers * 3)]
    rows = defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        for part in ex.map(_variants, chunks):
            for f, rs in part.items():
                rows[f] += rs
    allref = []
    for f in sorted(rows):
        df = pd.DataFrame(rows[f])
        ref = df[["run_id", "cov_stratum", "current_notch", "current_speed", "dist_to_next_station", "forward_dwell_elapsed",
                  "forward_departed_next", "fc_band_on", "fc_band_top", "fc_band_low", "_v24"]].copy()
        ref.insert(0, "ファイル", f)
        allref.append(ref)
        df = df.drop(columns=["_v24"])
        df.to_csv(os.path.join(OUT_DIR, f), index=False, encoding="utf-8-sig")
        print(f"  {f}: {len(df)} 行", flush=True)
    if ch:
        write_rows("01_基準変更_v24.csv", ch)
        print(f"  01_基準変更_v24.csv: {len(ch)} 行", flush=True)
        check_keys("01_基準変更_v24.csv", ch)
        r01 = pd.DataFrame([{"ファイル": "01_基準変更_v24.csv", "run_id": r["run_id"], "cov_stratum": r["cov_stratum"],
                             "current_notch": r.get("current_notch"), "current_speed": r.get("current_speed"),
                             "dist_to_next_station": r.get("dist_to_next_station"), "LLM（前）": r["_llm_old"]} for r in ch])
        allref.append(r01)
    pd.concat(allref).to_csv(os.path.join(OUT_DIR, "参考", "状態の一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"書き出し {sum(len(v) for v in rows.values()) + len(ch)} 行（{time.time() - t0:.0f}秒）→ {OUT_DIR}/")


if __name__ == "__main__":
    main()
