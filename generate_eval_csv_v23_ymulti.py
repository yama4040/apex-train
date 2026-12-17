# -*- coding: utf-8 -*-
"""
v23 の評価用CSV（2026-11-15・利用者の判断・設計メモ §10.112。写し v23_staging から動かす）。

利用者（11/15）: 指令交信を受信したら、内容に応じて駅に留まるか出発するかを LLM が判断する（急病人救護などは時間を要するので前駅に留まる・
車いすのお客様対応や荷物捜索などは時間をあまり要さないので出発してよい）。運転再開までの時間は分からないので、留まると判断したら先行列車の
運転再開を観測するまで待てるように学習させる。

v23 では指令の本文は内容だけ（停車時間の目安は示さない）で、環境は指令の時間を先行クリア残時間・駅間停車の見込みに使わない
（config_ymulti.DISPATCH_HIDE_DURATION）。今の学習データの指令の行は指令の時間で見込んだ状態なので、v23 の状態（見込みが A案だけ・
先行が長く止まる・運転調整の本文が3通り）を新しく評価する。

シナリオ: 指令の種類（急病人・ドア・非常停止ボタン・運転調整〔車いすのお客様のご案内・荷物捜索・運転調整〕・人身事故）× 当該駅（白兎・蚕桑）×
先行の当該駅での実際の停車（指令には示さない。130〜700秒）× 後続（なし・定時）。待つ駅の停車は 規則どおり（v23 の規則の既定の判断）・
ダイヤどおりに出る・120秒で出る・運転再開の10秒後・40秒後に出る、で走らせる（それ以外の停車と走行は規則の1歩貪欲）。
  00_試し.csv            駅で待っている状態（種類 × 当該駅 × 先行の状態）を1つずつ。LLM の「待つ／出発してよい」の判断がそろうかを先に確かめる
  01_指令の待ち_停車中.csv  駅で待っている状態（先行が当該駅に着く前・止まって60秒未満・60〜240秒・240秒以上・運転再開の直後・3秒より後）× 待機・発車
  02_先に出た走行.csv      待つ駅を先行の運転再開の前に出た走行の状態（先行が当該駅に止まっている・運転再開の直後）× 3ノッチ
各状態は許される操作を1歩ずつ進めた行（停車中は待機・発車、走行中は惰行・力行・制動）。参考/ に状態の一覧と v23 の規則の値（既定の判断）。

    cd /home/haru1/apex-train
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v23_staging/generate_eval_csv_v23_ymulti.py --plan    # 候補の数と区分だけ
    CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python v23_staging/generate_eval_csv_v23_ymulti.py           # 書き出す
    uv run python v23_staging/evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v23 --out-dir 評価済ログ_Yamagata_v23 --dry-run
"""
import os
import sys
import io
import time
import argparse
import contextlib
from collections import defaultdict

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pandas as pd

import config_ymulti as CFG
import rule_reward_ymulti as RR
import check_reward_sanity_ymulti as CK
import generate_eval_csv_coverage_ymulti as COV
from environment_ymulti import EnvironmentYMulti

assert getattr(CFG, "DISPATCH_HIDE_DURATION", False), "v23 の写し（v23_staging）から動かすこと"
C_, P_, B_ = COV.C_, COV.P_, COV.B_
OUT_DIR = "評価用csv_Yamagata_v23"
DUR = {"sick": (150, 300, 500, 700), "door": (200, 420, 650), "emergency": (130, 300, 600), "adjust": (45, 90, 150, 210),
       "accident": (None,)}
POL_LONG = (("rule",), ("early", 30.0), ("early", 120.0), ("late", 10.0), ("late", 40.0))
POL_SHORT = (("rule",), ("late", 10.0))
PHASES = ["P0 先行が当該駅に着く前", "P1 先行が止まって60秒未満", "P2 止まって60〜240秒", "P3 止まって240秒以上",
          "P4 運転再開の直後（3秒以内）", "P5 運転再開から3秒より後"]


def scenarios():
    out = []
    for dtype, durs in DUR.items():
        texts = list(range(len(CFG.DISPATCH_TEXTS.get(dtype, [None])))) if dtype == "adjust" else [0]
        for st in (2, 1):
            for dur in durs:
                for ti in texts:
                    for bwd in ((None, 0.0) if dtype in ("sick", "door", "emergency") else (None,)):
                        disp = {"type": dtype, "station": st, "text": CFG.DISPATCH_TEXTS[dtype][ti]}
                        kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, st), "headway": 120.0, "dispatch": disp}
                        if dur is not None:
                            kw["forward_dwell"] = {st: float(dur)}
                        if st == 1:
                            kw["start_dwell"] = True
                        if bwd is not None:
                            kw["backward_delay"] = bwd
                        name = f"{dtype}{ti}_st{st}_{'d' + str(dur) if dur else 'acc'}_{'bwd0' if bwd is not None else 'nob'}"
                        out.append((name, dtype, st, kw))
    return out


def jobs_of(scen):
    out = []
    for name, dtype, st, kw in scen:
        pols = POL_SHORT if dtype == "adjust" else (POL_LONG if dtype != "accident" else (("rule",), ("early", 30.0)))
        for pol in pols:
            out.append((name, dtype, st, kw, pol))
    return out


def job_tag(job):
    name, dtype, st, kw, pol = job
    return f"{name}__{pol[0]}{'' if len(pol) == 1 else int(pol[1])}"


def _make_env():
    with contextlib.redirect_stdout(io.StringIO()):
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)


def dwell_action(env, pol):
    if pol[0] == "rule":
        return CK.rule_greedy(env, {"braking": False})
    if env.dwell_elapsed + CFG.DWELL_TIME_STEP < CFG.DWELL_MIN:
        return B_
    if pol[0] == "early":
        return P_ if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= pol[1] else B_
    if env.forward_departed_next == "発車済み" and env.forward_since_departed_next >= pol[1]:
        return P_
    return B_


def phase_of(env):
    if env.forward_departed_next == "発車済み":
        return PHASES[4] if env.forward_since_departed_next <= 3.0 else PHASES[5]
    fdw = float(env.forward_dwell_elapsed)
    if fdw <= 0.0:
        return PHASES[0]
    return PHASES[1] if fdw < 60.0 else (PHASES[2] if fdw < 240.0 else PHASES[3])


def walk(env, job, on_state, max_steps=4000):
    """job を走らせ、各歩の前に on_state(k, kind) を呼ぶ（kind: 'wait'＝待つ駅に停車中・'early'＝先行の運転再開の前に出た走行・None）。"""
    name, dtype, st, kw, pol = job
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(**kw)
    sst = {"braking": False}
    left_early, waited = False, False
    for k in range(max_steps):
        if env.is_dwelling:
            at_wait = env.section == st - 1
            if at_wait:
                waited = True
                on_state(k, "wait")
                a = dwell_action(env, pol)
                if a == P_ and env.forward_departed_next != "発車済み" and env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.DWELL_MIN:
                    left_early = True
            else:
                a = CK.rule_greedy(env, {"braking": False})
            sst = {"braking": False}
        else:
            if left_early and env.section == st - 1:
                on_state(k, "early")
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
        name, dtype, st, kw, pol = job

        def on_state(k, kind, ji=ji):
            if kind == "wait":
                if env.dwell_elapsed + CFG.DWELL_TIME_STEP < CFG.DWELL_MIN:
                    return
                out.append(dict(ji=ji, k=k, kind=kind, type=dtype, st=st, pol=pol[0], phase=phase_of(env),
                                bwd="後続あり" if env.backward_train is not None else "後続なし", t=float(env.t),
                                fdw=float(env.forward_dwell_elapsed), since=float(env.forward_since_departed_next),
                                v=0.0, dist=float(env.last_raw_state.get("dist_to_next_station") or 0.0)))
            elif kind == "early":
                fs = "運転再開の前" if env.forward_departed_next != "発車済み" else "運転再開の後"
                out.append(dict(ji=ji, k=k, kind=kind, type=dtype, st=st, pol=pol[0], phase=fs,
                                bwd="後続あり" if env.backward_train is not None else "後続なし", t=float(env.t),
                                fdw=float(env.forward_dwell_elapsed), since=float(env.forward_since_departed_next),
                                v=float(env.speed), dist=float(env.last_raw_state.get("dist_to_next_station") or 0.0)))
        walk(env, job, on_state)
    return out


def _variants(items):
    env = _make_env()
    out = defaultdict(list)
    for ji, job, ks in items:
        def on_state(k, kind, ks=ks, job=job):
            if k not in ks:
                return
            fname, stratum = ks[k]
            snap = env.snapshot()
            forb = list(env.forbidden_action)
            trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
            for b in trial:
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                raw["run_id"] = f"v23_{fname[:2]}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = stratum
                raw["_v23"] = float(RR.evaluate(dict(raw)))
                raw["_既定の判断"] = RR.dispatch_judgment(dict(raw))
                out[fname].append(raw)
            env.restore(snap)
        walk(env, job, on_state)
    return dict(out)


def pick_even(df, n):
    """区分の中から、時刻（t）で互いに離れるように n 個（両端を含む等間隔）。"""
    if len(df) <= n:
        return df
    idx = np.unique(np.round(np.linspace(0, len(df) - 1, n)).astype(int))
    return df.sort_values("t").iloc[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per01", type=int, default=3, help="01 の区分ごとの状態の数")
    ap.add_argument("--n02", type=int, default=60, help="02 の状態の数")
    ap.add_argument("--reuse-candidates", action="store_true", help="coverage_ymulti/candidates_v23.pkl の候補を使う")
    a = ap.parse_args()
    t0 = time.time()
    scen = scenarios()
    jobs = jobs_of(scen)
    print(f"シナリオ {len(scen)}・走らせ方 {len(jobs)} 本 / 並列 {a.workers}", flush=True)
    from concurrent.futures import ProcessPoolExecutor
    cpath = os.path.join("coverage_ymulti", "candidates_v23.pkl")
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
    W = C[C.kind == "wait"].copy()
    E = C[C.kind == "early"].copy()
    W["区分"] = W.type + "・st" + W.st.astype(str) + "・" + W.phase + "・" + W.bwd
    print(W.groupby(["type", "st", "phase"]).size().unstack(fill_value=0).to_string())
    E["vb"] = pd.cut(E.v, [-1, 10, 30, 50, 80], labels=["0〜10", "10〜30", "30〜50", "50〜"]).astype(str)
    E["区分"] = (pd.Series(np.where(E.type == "adjust", "運転調整", "長くかかる"), index=E.index) + "・st" + E.st.astype(str)
                + "・" + E.phase + "・" + E.vb)
    print(E.groupby(["区分"]).size().to_string())
    # 00 試し: 種類 × 当該駅 × 先行の状態（P1・P3・P4）を1つずつ（無ければ近い状態）
    sel = {}
    tri = []
    for (ty, st), g in W.groupby(["type", "st"]):
        for ph in (PHASES[1], PHASES[3], PHASES[4]):
            x = g[(g.phase == ph) & (g.pol == "rule") & (g.bwd == "後続なし")]
            if not len(x):
                x = g[g.phase == ph]
            if len(x):
                r = x.iloc[len(x) // 2]
                tri.append(r)
    T = pd.DataFrame(tri)
    for _, r in T.iterrows():
        sel[(int(r.ji), int(r.k))] = ("00_試し.csv", r["区分"])
    # 01 停車中: 区分ごとに等間隔で per01（00 で選んだ状態は除く）
    W1 = W[~W.apply(lambda r: (int(r.ji), int(r.k)) in sel, axis=1)]
    n01 = 0
    for key, g in W1.groupby("区分"):
        for _, r in pick_even(g, a.per01).iterrows():
            sel[(int(r.ji), int(r.k))] = ("01_指令の待ち_停車中.csv", key)
            n01 += 1
    # 02 先に出た走行: 区分ごとに √件数で配って等間隔
    n02 = 0
    if len(E):
        cnt = E.groupby("区分").size()
        w = np.sqrt(cnt)
        q = np.maximum(1, np.floor(a.n02 * w / w.sum()).astype(int))
        for key, g in E.groupby("区分"):
            for _, r in pick_even(g, int(q[key])).iterrows():
                sel[(int(r.ji), int(r.k))] = ("02_先に出た走行.csv", key)
                n02 += 1
    print(f"選んだ状態: 00 試し {len(T)}・01 停車中 {n01}・02 先に出た走行 {n02}（{time.time() - t0:.0f}秒）", flush=True)
    if a.plan:
        return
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
    os.makedirs(os.path.join(OUT_DIR, "参考"), exist_ok=True)
    allref = []
    for f in sorted(rows):
        df = pd.DataFrame(rows[f])
        ref = df[["run_id", "cov_stratum", "current_notch", "dispatch_info", "is_dwelling", "dwell_elapsed", "forward_dwell_elapsed",
                  "forward_departed_next", "current_speed", "dist_to_next_station", "_v23", "_既定の判断"]].copy()
        ref.insert(0, "ファイル", f)
        allref.append(ref)
        df = df.drop(columns=["_v23", "_既定の判断"])
        df.to_csv(os.path.join(OUT_DIR, f), index=False, encoding="utf-8-sig")
        print(f"  {f}: {len(df)} 行", flush=True)
    pd.concat(allref).to_csv(os.path.join(OUT_DIR, "参考", "状態の一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"書き出し {sum(len(v) for v in rows.values())} 行（{time.time() - t0:.0f}秒）→ {OUT_DIR}/")


if __name__ == "__main__":
    main()
