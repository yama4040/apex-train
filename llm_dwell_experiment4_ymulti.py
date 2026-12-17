# -*- coding: utf-8 -*-
"""
停車時間の判断を LLM に任せる試し その4 — 後続列車の走りにばらつきがあるとき（2026-12-06・利用者「後続の走りにばらつきを入れた場面で比べてください」）

その3（llm_dwell_experiment3_ymulti.py）の指令を除く48状態で、後続列車の走り方を T0 から4通りに変え（同じ割合で起こるとする）、
駅に留まる秒の決め方を比べる。正解はその3 と同じ走らせ直し（その列車だけ h 秒留め、ほかは規則どおり）。

後続の走り方（T0 から。力行を惰行に替えるだけで、惰行・制動・停車中の判断・信号への備えは規則のまま。15km/h 未満では替えない）:
  A 規則どおり（遅れていれば遅延回復運転で制限速度の近くまで上げる）＝その3 の見込みの前提
  B 遅延回復運転を控えめにする（制限速度などの天井−10km/h と 標準運転曲線＋1km/h の高い方を超える力行をしない）
  C 遅延回復運転をしない（標準運転曲線＋1km/h を超える力行をしない）
  D ダイヤより遅い（標準運転曲線−5km/h を超える力行をしない）

決め方:
  1回で決める（T0 の情報だけ）: すぐ発車・均等化＋ダイヤどおりの見込み・均等化＋その3 の見込み・均等化＋4通りの平均の見込み・
                                LLM Q1・Q2（その3 の答え。ばらつきは知らない）・LLM Q3（Q2＋ばらつきの説明と4通りの着の見込み）
  毎秒見直す: 規則（v30。そのまま走らせる）・均等化（毎秒その3 の見込みを今の様子から作り直し、先行との間隔 ≧ 後続との間隔で発車）
基準: 後続の走りを前もって知っている最良（通りごとの最小の平均）・ばらつきを知って1回で決める最良（4通りの平均が最小の秒）

  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment4_ymulti.py plan
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment4_ymulti.py test --sid S00        # 1状態で4通りの走りを確かめる
  uv run python llm_dwell_experiment4_ymulti.py run --workers 3                                            # LLM Q3（東西線の評価の順番待ちを止めて聞く）
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment4_ymulti.py truth --workers 18      # 走らせ直し
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment4_ymulti.py analyze                # 表と図（足りない走らせ直しもする）
"""
import argparse
import contextlib
import io
import json
import os
import sys
import threading
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import llm_dwell_experiment3_ymulti as M  # noqa: E402  その3（状態・見込み・プロンプト・走らせ直し）

X1, X2 = M.X1, M.X2
IN_DIR = os.path.join(ROOT, "評価用csv_Yamagata_停車時間の試し4")
OUT_DIR = os.path.join(ROOT, "評価済ログ_Yamagata_停車時間の試し4")
VARS = ["A", "B", "C", "D"]
VAR_JA = {"A": "A 規則どおり回復", "B": "B 控えめに回復", "C": "C 回復しない", "D": "D ダイヤより遅い"}
GRID = [0, 20, 40, 60, 90, 120]
V_FREE_KMH = 15.0          # これより遅いときは力行を替えない（発車・停止位置の調整・信号で止まったあとの再加速）
CAP_OFF = {"B": 1.0, "C": 1.0, "D": -5.0}   # 力行してよい上限＝標準運転曲線＋これ［km/h］（B は 天井−B_CEIL_OFF との高い方）
B_CEIL_OFF = 10.0         # B の上限＝天井（制限速度・信号・現示回避速度の小さい方）−これ
D_SLOW_KMH = 5.25          # D の見込みで使う「標準運転曲線より遅い」速さ（上限−5km/h の少し下を保つ）
HOLD_CAP_CL = 180          # 毎秒見直す均等化で留まる上限［秒］
HOLD_CAP = 300
ONESHOT = ["すぐ発車", "均等化＋ダイヤどおり", "均等化＋その3の見込み", "均等化＋4通りの平均", "Q1", "Q2", "Q3"]
CLOSED = ["規則（v30）", "均等化（毎秒見直す）"]
TAG_CL = {"規則（v30）": "rule", "均等化（毎秒見直す）": "eqcl"}
_G = {}


def _mods():
    return M._mods()


def hcap(h):
    return int(min(max(int(round(float(h))), 0), HOLD_CAP))


# =============================================================================
# 後続の走り方・毎秒見直す均等化（運転者の包み）
# =============================================================================
class FollowerVariant:
    """後続列車の走り方を T0 から変える（力行を惰行に替えるだけ）。"""

    def __init__(self, base, var, T0, C_, P_):
        self.base, self.name = base, base.name
        self.var, self.T0, self.C_, self.P_ = var, float(T0), int(C_), int(P_)
        self.n_cap = 0

    def reset(self):
        self.base.reset()
        self.n_cap = 0

    def act(self, env, u, sim_):
        a = self.base.act(env, u, sim_)
        if self.var == "A" or int(a) != self.P_ or float(sim_.T) < self.T0 - 0.5 or env.is_dwelling:
            return a
        v = float(env.speed)
        if v < V_FREE_KMH:
            return a
        cap = float(env.v_std_table.v_std(env.section, env.position)) + CAP_OFF[self.var]
        if self.var == "B":
            RR = _mods()[2]
            cap = max(cap, float(RR.recovery_ceiling(env.last_raw_state or {})) - B_CEIL_OFF)
        if v >= cap and not env.forbidden_action[self.C_]:
            self.n_cap += 1
            return self.C_
        return a


def live_state(env, u, sim_, T, k, margins):
    """走らせている途中の今の様子から、その3 の見込みに渡す状態を作る（その3 と同じく ctx は T、「今」は T）。"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    L, F = u.leader, u.follower
    F2 = getattr(F, "follower", None) if F is not None else None
    ctx = {"leader": X2.unit_info(L, T, sim_), "follower": X2.unit_info(F, T, sim_), "follower2": X2.unit_info(F2, T, sim_)}
    hist = {}
    if L is not None:
        ld = L.event("dep", k + 1, T)
        if ld is not None:
            hist = {"names": {"leader": L.name}, "events": {L.name: {"dep": {str(k + 1): float(ld)}}}}
    Fi = ctx["follower"]
    mg = [float(m["margin"]) for m in margins]
    rb = X2.recoverable_before(Fi, k, mg, MS) if (Fi is not None and Fi.get("agent") and not Fi["dw"]) else None
    return {"ctx": ctx, "station": k, "T": T - 1.0, "raw": dict(env.last_raw_state or {}), "hist": hist, "rec_before": rb}


class EqClosedLoop:
    """自列車を T0+1 から毎秒、その3 の見込みを今の様子で作り直し、先行との間隔 ≧ 後続との間隔になったら発車させる。"""

    def __init__(self, base, station, T0, margins, B_, P_):
        self.base, self.name = base, base.name
        self.k, self.T0, self.margins, self.B_, self.P_ = int(station), float(T0), margins, int(B_), int(P_)
        self.done = False

    def reset(self):
        self.base.reset()
        self.done = False

    def act(self, env, u, sim_):
        T = float(sim_.T)
        if self.done or not (env.is_dwelling and int(env.dwell_station_index) == self.k and T >= self.T0 - 0.5):
            return self.base.act(env, u, sim_)
        if T < self.T0 + 0.5:
            return self.B_                      # その3 と同じく T0 は待機し、T0+1 から判断する
        can = not env.forbidden_action[self.P_]
        go = (T - (self.T0 + 1.0)) >= HOLD_CAP_CL - 0.5
        if not go:
            st = live_state(env, u, sim_, T, self.k, self.margins)
            est = M.follower_estimate(st, self.margins)
            go = True
            if est.get("ok") and M.leader_dep_here(st) is not None:
                i0 = M.intervals(st, est, 0.0)
                if i0["a"] is not None:
                    go = (i0["a"] - i0["b"]) >= 0.0
        if go and can:
            self.done = True
            return self.P_
        return self.B_


def _ev(task):
    """1本走らせ直す。tag: h<秒>（その列車を h 秒留める）・rule（規則のまま）・eqcl（毎秒見直す均等化）。"""
    sim = X2._setup()
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    B_, P_, C_ = int(Actions.deceleration), int(Actions.acceleration), int(Actions.coasting)
    scen = task["scen"]
    drivers, fv = [], None
    tag = task["tag"]
    for tr in scen["trains"]:
        d = E.make_driver("rule")
        if tr["name"] == task["train"]:
            if tag.startswith("h"):
                d = X2.ForceHold(d, task["station"], task["T0"], task["T0"] + 1.0 + float(tag[1:]), True, B_=B_, P_=P_)
            elif tag == "eqcl":
                d = EqClosedLoop(d, task["station"], task["T0"], task["margins"], B_, P_)
        elif tr["name"] == task["follower"]:
            d = fv = FollowerVariant(d, task["var"], task["T0"], C_, P_)
        drivers.append(d)
    t0 = time.time()
    sim.setup(scen, drivers)
    sim.run(until_tail=True)
    summ, _trains, _st = E.episode_metrics(sim, scen, "rule")
    pt = X2.passenger_time(sim)
    units = {u.name: u for u in sim.units if isinstance(u, MS.LifeUnit)}
    u, f = units[task["train"]], units.get(task["follower"])
    k = int(task["station"])
    now = float(task["T0"]) + 1.0
    dep = u.event("dep", k + 1, sim.T)
    fa = None if f is None else f.event("arr", k + 1, sim.T)
    fd = None if f is None else f.event("dep", k + 1, sim.T)
    return {"sid": task["sid"], "var": task["var"], "tag": tag, "W": float(summ["W_mean"]), "delay_sum": float(summ["delay_sum"]),
            "failures": int(summ["failures"]), "stop_mid_s": int(summ["stop_mid_s"]), "suspended": bool(summ["suspended"]),
            "dep_rel": None if dep is None else float(dep) - now, "f_arr": None if fa is None else float(fa) - now,
            "f_dep": None if fd is None else float(fd) - now, "n_cap": 0 if fv is None else int(fv.n_cap),
            "sec": round(time.time() - t0, 1), **pt}


# =============================================================================
# 状態・見込み・決め方の秒
# =============================================================================
def _vstd_tab(s):
    import numpy as np
    import pandas as pd
    key = ("vstd", int(s))
    if key not in _G:
        CFG = _mods()[0]
        d = pd.read_csv(os.path.join(ROOT, CFG.STANDARD_CURVE_DIR, f"v_std_{CFG.STATION_INDICES[int(s)]}.csv"))
        _G[key] = (d["position"].to_numpy(), d["v_std"].to_numpy())
    return _G[key]


def slow_extra(F, k):
    """後続が今から自列車の駅 k まで「標準運転曲線より D_SLOW_KMH 遅く」走ると、標準運転曲線どおりより何秒遅れるか（見込み）。"""
    import numpy as np
    MS = _mods()[5]
    if F["dw"]:
        s0, x0 = int(F["station"]), X2.station_km(MS, int(F["station"]))
    else:
        s0, x0 = int(F["section"]), float(F["x"])
    tot = 0.0
    for s in range(s0, int(k)):
        pos, v = _vstd_tab(s)
        a = x0 if s == s0 else X2.station_km(MS, s)
        m = pos >= a
        p, vv = pos[m], v[m]
        if len(p) < 2:
            continue
        dx = np.diff(p) * 1000.0
        vm = (vv[:-1] + vv[1:]) / 2.0
        ok = vm - D_SLOW_KMH >= V_FREE_KMH
        tot += float(np.sum(dx[ok] * 3.6 * (1.0 / (vm[ok] - D_SLOW_KMH) - 1.0 / vm[ok])))
    return tot


def variant_arrivals(st, est):
    """4通りの走り方で、後続がこの駅に着く見込み（今から何秒後）。A はその3 の見込み、B は取り戻す秒の半分（概算）、C は取り戻さない、D は C より遅い。"""
    rec = float(est.get("rec") or 0.0)
    A = float(est["arr"])
    C = A + rec
    return {"A": A, "B": A + 0.5 * rec, "C": C, "D": C + slow_extra(st["ctx"]["follower"], st["station"])}


def _with_arr(est, arr):
    e = dict(est)
    e["arr"] = float(arr)
    return e


def load_use():
    """その3 の状態のうち、指令を除き見込みが作れるもの（その3 の比べと同じ48状態）。"""
    states, margins = M.load_states()
    use = []
    for st in states:
        est = M.follower_estimate(st, margins)
        if not est.get("ok") or M.leader_dep_here(st) is None or est.get("kind") == "dispatch":
            continue
        use.append((st, est))
    return use, margins


def _load_jsonl(path, keyf):
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            out[keyf(d)] = d
    return out


def oneshot_holds(st, est):
    """1回で決める決め方の秒（T0+1 からあと何秒留まるか）。"""
    _, eh = M.est_holds(st, est)
    _, eh_s = M.est_holds(st, _with_arr(est, est["std_arr"]))
    arrs = variant_arrivals(st, est)
    _, eh_m = M.est_holds(st, _with_arr(est, sum(arrs.values()) / 4.0))
    out = {"すぐ発車": 0, "均等化＋ダイヤどおり": eh_s, "均等化＋その3の見込み": eh, "均等化＋4通りの平均": eh_m}
    old = X2._load_done(os.path.join(M.OUT_DIR, "results.jsonl"))
    new = X2._load_done(os.path.join(OUT_DIR, "results.jsonl"))
    sid = st["state_id"]
    for c, src in (("Q1", old), ("Q2", old), ("Q3", new)):
        r = src.get(f"{c}|{sid}")
        out[c] = None if (not r or r.get("error")) else r.get("hold_more_s")
    return {k: (None if v is None else hcap(v)) for k, v in out.items()}


def plan_tasks(use, margins, done):
    stops = json.load(open(os.path.join(M.IN_DIR, "stops.json"), encoding="utf-8"))
    tasks = []
    for st, est in use:
        sid = st["state_id"]
        s = stops[sid]
        hs = set(GRID) | {h for h in oneshot_holds(st, est).values() if h is not None}
        tags = [f"h{h}" for h in sorted(hs)] + ["rule", "eqcl"]
        for v in VARS:
            for tag in tags:
                if (sid, v, tag) in done:
                    continue
                tasks.append({"sid": sid, "var": v, "tag": tag, "scen": s["scen"], "train": s["train"], "station": s["station"],
                              "T0": s["T0"], "follower": st["ctx"]["follower"]["name"], "margins": margins})
    return tasks


def runs_path():
    return os.path.join(IN_DIR, "runs.jsonl")


def load_runs():
    return _load_jsonl(runs_path(), lambda d: (d["sid"], d["var"], d["tag"]))


def prefill_from_exp3(use):
    """A（規則どおり）で、その3 の走らせ直しと同じ秒のものは写す（同じ走りになることは test で確かめる）。"""
    states_all, _m = M.load_states()
    G = M.load_truth3(states_all)
    cache = {}
    for pth in (os.path.join(X2.OUT_DIR, "resim.jsonl"), os.path.join(M.OUT_DIR, "resim.jsonl"),
                os.path.join(ROOT, "logs", "dwell_exp3_20261205", "線区の余裕", "resim.jsonl")):
        cache.update(_load_jsonl(pth, lambda d: (d["sid"], int(d["h"]))))
    done = load_runs()
    add = []
    for st, est in use:
        sid = st["state_id"]
        hs = set(GRID) | {h for h in oneshot_holds(st, est).values() if h is not None}
        for h in sorted(hs):
            if (sid, "A", f"h{h}") in done:
                continue
            r = G[sid].get(h) or cache.get((sid, h))
            if not r or r.get("J") is None:
                continue
            rec = {"sid": sid, "var": "A", "tag": f"h{h}", "W": float(r["W"]), "delay_sum": float(r["delay_sum"]),
                   "failures": int(r.get("failures", 0)), "stop_mid_s": int(r.get("stop_mid_s", 0)), "suspended": bool(r.get("suspended", False)),
                   "dep_rel": None, "f_arr": None, "f_dep": None, "n_cap": 0, "src": "exp3",
                   "J": r.get("J"), "Jw": r.get("Jw"), "Jride": r.get("Jride"), "J_ok": r.get("J_ok")}
            if h == 0 and st.get("hist"):
                nx = (st["hist"].get("next") or {})
                if nx.get("f_arr_here") is not None:
                    rec["f_arr"] = float(nx["f_arr_here"]) - (float(st["T"]) + 1.0)
            add.append(rec)
    if add:
        os.makedirs(IN_DIR, exist_ok=True)
        with open(runs_path(), "a", encoding="utf-8") as fh:
            for r in add:
                fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    return len(add)


def run_tasks(tasks, workers, label):
    from concurrent.futures import ProcessPoolExecutor
    if not tasks:
        return
    os.makedirs(IN_DIR, exist_ok=True)
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')} {label}: 走らせ直す {len(tasks)} 本（並列 {workers}）", flush=True)
    with ProcessPoolExecutor(workers) as ex, open(runs_path(), "a", encoding="utf-8") as fh:
        for i, r in enumerate(ex.map(_ev, tasks, chunksize=1), 1):
            fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
            fh.flush()
            if i % 25 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"  {i}/{len(tasks)}（{el:.0f}秒・残り約 {el / i * (len(tasks) - i) / 60:.0f}分）", flush=True)


# =============================================================================
# サブコマンド
# =============================================================================
def cmd_plan(a):
    use, margins = load_use()
    done = load_runs()
    print(f"状態 {len(use)}（指令を除く）", flush=True)
    import collections
    cnt = collections.Counter()
    for st, est in use:
        oh = oneshot_holds(st, est)
        arrs = variant_arrivals(st, est)
        cnt[st["ctx"]["follower"]["dw"]] += 1
        print(f"{st['state_id']} {st['station_name']} 日中={st['day']} 後続={'停車' if st['ctx']['follower']['dw'] else '走行'} "
              f"取り戻す={est.get('rec', 0):.0f} 着 A{arrs['A']:.0f} B{arrs['B']:.0f} C{arrs['C']:.0f} D{arrs['D']:.0f} | "
              + " ".join(f"{k}:{v}" for k, v in oh.items()), flush=True)
    tasks = plan_tasks(use, margins, done)
    nA = sum(1 for t in tasks if t["var"] == "A" and t["tag"].startswith("h"))
    print(f"走らせ直しの残り {len(tasks)} 本（うち A の留める秒 {nA} 本はその3 から写せるものがある）", flush=True)


def cmd_test(a):
    """1状態で、4通りの走りを今すぐ発車（h0）で走らせ、後続の着と力行を替えた回数を見る。A の h0 はその3 と同じになるか確かめる。"""
    use, margins = load_use()
    by = {st["state_id"]: (st, est) for st, est in use}
    st, est = by[a.sid]
    stops = json.load(open(os.path.join(M.IN_DIR, "stops.json"), encoding="utf-8"))
    s = stops[a.sid]
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",")] if a.pairs else [(v, t) for v in VARS for t in ("h0", "eqcl")] + [("A", "h20")]
    tasks = [{"sid": a.sid, "var": v, "tag": t, "scen": s["scen"], "train": s["train"], "station": s["station"], "T0": s["T0"],
              "follower": st["ctx"]["follower"]["name"], "margins": margins} for v, t in pairs]
    from concurrent.futures import ProcessPoolExecutor
    states_all, _m = M.load_states()
    G = M.load_truth3(states_all)
    arrs = variant_arrivals(st, est)
    print(f"{a.sid}: 後続 {st['ctx']['follower']['name']}・見込みの着 " + " ".join(f"{v}{arrs[v]:.1f}" for v in VARS)
          + f"・その3 の h0 W {G[a.sid][0]['W']:.3f} J {G[a.sid][0]['J']:.3f}・h20 W {G[a.sid][20]['W']:.3f}", flush=True)
    with ProcessPoolExecutor(min(len(tasks), a.workers)) as ex:
        for r in ex.map(_ev, tasks):
            print(f"  {r['var']} {r['tag']:5s}: W {r['W']:.3f} J {r['J']:.3f} 発車 {r['dep_rel']} 後続の着 {r['f_arr']} 力行を替えた {r['n_cap']} "
                  f"駅間停車 {r['stop_mid_s']} 失敗 {r['failures']}（{r['sec']}秒）", flush=True)


def cmd_truth(a):
    use, margins = load_use()
    n = prefill_from_exp3(use)
    print(f"その3 から写した A の走らせ直し {n} 本", flush=True)
    tasks = plan_tasks(use, margins, load_runs())
    run_tasks(tasks, a.workers, "正解と決め方")
    print(f"{time.strftime('%H:%M:%S')} 終わり", flush=True)


# ---- LLM Q3 ----
def _variability_block(st, est):
    arrs = variant_arrivals(st, est)
    here = st["station_name"]
    rows = []
    names = {"A": "① 規則どおり遅延回復運転をする（上の見込み）", "B": "② 遅延回復運転を控えめにする（制限速度より10km/h 程度低い速度まで）",
             "C": "③ 遅延回復運転をしない（ダイヤどおりの速さで走る）", "D": "④ ダイヤより遅く走る（標準運転曲線より5km/h 程度遅い）"}
    for v in VARS:
        i0 = M.intervals(st, _with_arr(est, arrs[v]), 0.0)
        rows.append(f"| {names[v]} | 今から約 {arrs[v]:.0f} 秒後 | 約 {i0['b']:.0f} 秒 |")
    return "\n".join(["# 後続列車の走り方のばらつき（運転士によって違う）",
                      "上の到着見込みは、後続が今の規則どおりに走る（遅れていれば遅延回復運転で取り戻す）とした値です。"
                      "実際の後続の走り方は運転士によってばらつき、次の4通りが同じくらいの割合で起こります。どれになるかは今の時点では分かりません。",
                      f"| 後続の走り方 | 後続がこの駅（{here}）に着く見込み | 今すぐ発車したときの後続との間隔 |", "|---|---|---|"] + rows +
                     ["（後続に取り戻す遅れが無ければ①〜③は同じ。先行との間隔はどの通りでも同じ。上の「あと何秒留まるかごとの見込み」の表は①の場合）",
                      "この4通りを考えに入れて、あと何秒この駅に留まるのがよいかを判断してください。"])


_SYN = {"不要": "要らない", "不必要": "要らない", "必要ない": "要らない", "必要": "要る"}


def _parse3_norm(text):
    """その3 の答えの読み取り。spacing_needed が同じ意味の言葉（「不要」など）なら「要る／要らない」に読み替え、元の言葉を残す。"""
    import re
    try:
        return M._parse3(text)
    except ValueError as e:
        for k, v in _SYN.items():
            if str(e).endswith(f": {k}"):
                t2 = re.sub(r'("spacing_needed"\s*:\s*")「?' + re.escape(k) + r'」?"', lambda m: m.group(1) + v + '"', text)
                d = M._parse3(t2)
                d["spacing_needed_raw"] = k
                return d
        raise


def build_prompt_q3(st, margins):
    CFG = _mods()[0]
    est = M.follower_estimate(st, margins)
    parts = [M.HEAD, X1.POLICY, M._situation3(st, CFG), M._estimate_block(st, est, margins, table=True), _variability_block(st, est),
             M._answer3(st)]
    return "\n\n".join(parts)


def cmd_run(a):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import evaluate_csv_with_llm_ymulti as R
    os.makedirs(OUT_DIR, exist_ok=True)
    use, margins = load_use()
    by_id = {st["state_id"]: st for st, _e in use}
    if a.show:
        print(build_prompt_q3(by_id[a.show], margins))
        return 0
    res_path = os.path.join(OUT_DIR, "results.jsonl")
    done = X2._load_done(res_path)
    jobs = [sid for sid in by_id if f"Q3|{sid}" not in done]
    if a.limit:
        jobs = jobs[:a.limit]
    if not jobs:
        print("残りなし", flush=True)
        return 0
    paused = X2.pause_queue() if not a.no_pause else False
    try:
        print(f"{time.strftime('%H:%M:%S')} 始める: 残り {len(jobs)} 問（Q3・並列 {a.workers}・モデル {R.MODEL}）", flush=True)
        lock = threading.Lock()
        n_ok = [0]

        def one(sid):
            t0 = time.time()
            out = {"key": f"Q3|{sid}", "cond": "Q3", "state_id": sid}
            last = ""
            for att in range(3):
                try:
                    out.update(_parse3_norm(R._call_once(build_prompt_q3(by_id[sid], margins))))
                    last = ""
                    break
                except Exception as e:
                    last = str(e)[:300]
                    time.sleep(3 * (att + 1))
            out["error"] = last
            out["sec"] = round(time.time() - t0, 1)
            with lock:
                with open(res_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
                n_ok[0] += 1
                print(f"  [{n_ok[0]:3d}/{len(jobs)}] Q3|{sid} " + (f"誤り {last}" if last else
                      f"{out['spacing_needed']}・あと{out['hold_more_s']}秒・前{out['front_after_s']}・後{out['back_after_s']}") + f"（{out['sec']}秒）",
                      flush=True)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, jobs))
    finally:
        if paused:
            X2.resume_queue()
    left = [s for s in jobs if f"Q3|{s}" not in X2._load_done(res_path)]
    print(f"{time.strftime('%H:%M:%S')} 終わり（残り {len(left)} 問）", flush=True)
    return 0


# ---- まとめ ----
def build_frame(use, R):
    """状態ごとの表（決め方ごとに、4通りの W・J と平均、毎秒見直す決め方の留まった秒）。足りない状態は除く。"""
    import numpy as np
    import pandas as pd
    rows, miss = [], []
    for st, est in use:
        sid = st["state_id"]
        oh = oneshot_holds(st, est)
        hs = sorted(set(GRID) | {h for h in oh.values() if h is not None})
        need = [(v, f"h{h}") for v in VARS for h in hs] + [(v, t) for v in VARS for t in ("rule", "eqcl")]
        lack = [x for x in need if (sid, x[0], x[1]) not in R or R[(sid, x[0], x[1])].get("J") is None]
        if lack:
            miss.append((sid, len(lack)))
            continue
        Wv = {v: {h: R[(sid, v, f"h{h}")]["W"] for h in hs} for v in VARS}
        Jv = {v: {h: R[(sid, v, f"h{h}")]["J"] for h in hs} for v in VARS}
        # 駅間停車が増える秒（留めなかったときより駅の手前で止まる秒が増える）は最良に選ばない（W は止まった列車の中の待ちを数えないため）
        Sv = {v: {h: int(R[(sid, v, f"h{h}")]["stop_mid_s"]) - int(R[(sid, v, "h0")]["stop_mid_s"]) for h in hs} for v in VARS}
        ok = {v: [h for h in hs if Sv[v][h] <= 0] for v in VARS}
        ok_all = [h for h in hs if all(Sv[v][h] <= 0 for v in VARS)]
        Wb = {h: float(np.mean([Wv[v][h] for v in VARS])) for h in hs}
        Jb = {h: float(np.mean([Jv[v][h] for v in VARS])) for h in hs}
        hbw = min(ok_all, key=lambda h: (Wb[h], h))
        hbj = min(ok_all, key=lambda h: (Jb[h], h))
        F = st["ctx"]["follower"]
        arrs = variant_arrivals(st, est)
        row = {"状態": sid, "日中": bool(st["day"]), "駅": st["station_name"], "区分": None, "後続": "停車" if F["dw"] else "走行",
               "取り戻す秒の見込み": float(est.get("rec") or 0.0),
               "W_知って1回": Wb[hbw], "秒_知って1回_W": hbw, "J_知って1回": Jb[hbj], "秒_知って1回_J": hbj,
               "W_前もって知る": float(np.mean([min(Wv[v][h] for h in ok[v]) for v in VARS])),
               "J_前もって知る": float(np.mean([min(Jv[v][h] for h in ok[v]) for v in VARS])),
               "W最良で駅間停車が増える": int(sum(1 for v in VARS if min(hs, key=lambda h: (Wv[v][h], h)) not in ok[v]))}
        row["W幅"] = float(np.mean([max(Wv[v][h] for h in ok[v]) - min(Wv[v][h] for h in ok[v]) for v in VARS]))
        row["J幅"] = float(np.mean([max(Jv[v][h] for h in ok[v]) - min(Jv[v][h] for h in ok[v]) for v in VARS]))
        for v in VARS:
            row[f"W最良_{v}"] = min(Wv[v][h] for h in ok[v])
            row[f"J最良_{v}"] = min(Jv[v][h] for h in ok[v])
            row[f"秒最良W_{v}"] = min(ok[v], key=lambda h: (Wv[v][h], h))
            r0 = R[(sid, v, "h0")]
            row[f"後続の着_{v}"] = r0.get("f_arr")
            row[f"着の見込み_{v}"] = arrs[v]
            row[f"力行を替えた_{v}"] = r0.get("n_cap")
        for m in ONESHOT:
            h = oh.get(m)
            row[f"秒_{m}"] = h
            row[f"W_{m}"] = np.nan if h is None else Wb[h]
            row[f"J_{m}"] = np.nan if h is None else Jb[h]
            row[f"駅間停車が増えた_{m}"] = np.nan if h is None else int(sum(1 for v in VARS if Sv[v][h] > 0))
            for v in VARS:
                row[f"W_{m}_{v}"] = np.nan if h is None else Wv[v][h]
                row[f"J_{m}_{v}"] = np.nan if h is None else Jv[v][h]
        for m in CLOSED:
            t = TAG_CL[m]
            ws, js, hh = [], [], []
            row[f"駅間停車が増えた_{m}"] = int(sum(1 for v in VARS if int(R[(sid, v, t)]["stop_mid_s"]) > int(R[(sid, v, "h0")]["stop_mid_s"])))
            for v in VARS:
                r = R[(sid, v, t)]
                r0 = R[(sid, v, "h0")]
                d0 = r0.get("dep_rel")
                d0 = 1.0 if d0 is None else d0          # その3 から写した h0 は T0+1 に発車（test で確かめた）
                hv = None if r.get("dep_rel") is None else max(0.0, r["dep_rel"] - d0)
                row[f"W_{m}_{v}"], row[f"J_{m}_{v}"], row[f"秒_{m}_{v}"] = r["W"], r["J"], hv
                ws.append(r["W"])
                js.append(r["J"])
                hh.append(np.nan if hv is None else hv)
            row[f"W_{m}"], row[f"J_{m}"], row[f"秒_{m}"] = float(np.mean(ws)), float(np.mean(js)), float(np.nanmean(hh))
        rows.append(row)
    df = pd.DataFrame(rows)
    base = __import__("pandas").read_csv(os.path.join(M.OUT_DIR, "まとめ_状態ごと.csv")).set_index("状態")
    if len(df):
        df["区分"] = [base.loc[s, "後続の様子"] if s in base.index else None for s in df["状態"]]
    return df, miss


def cmd_analyze(a):
    import numpy as np
    use, margins = load_use()
    if not a.no_run:
        tasks = plan_tasks(use, margins, load_runs())
        run_tasks(tasks, a.workers, "足りない走らせ直し")
    R = load_runs()
    df, miss = build_frame(use, R)
    if miss:
        print(f"走らせ直しが足りない状態 {len(miss)}: {miss[:8]}", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "状態ごと.csv"), index=False, encoding="utf-8-sig")
    txt = report(df)
    open(os.path.join(OUT_DIR, "まとめ.md"), "w", encoding="utf-8").write(txt)
    print(txt, flush=True)
    figures(df)
    return 0


def _md(df, index=False):
    return X2._md(df, index=index)


def report(df):
    import numpy as np
    import pandas as pd
    L = [f"# 停車時間の判断の試し その4 — 後続の走りにばらつきがあるとき（{time.strftime('%Y-%m-%d %H:%M')}）", "",
         f"状態 {len(df)}（その3 の指令を除く状態）。後続の走り方 A〜D を同じ割合とした。W・J は乗客1人あたりの秒。"
         "「前もって知る最良」＝後続の走り方ごとに最も良い秒を選んだときの平均、「知って1回の最良」＝4通りの平均が最も良い秒を1つ選んだとき。", ""]
    # 1. 見込みの誤差
    L += ["## 1. 後続がこの駅に着く時刻（今すぐ発車したとき）と、その3 の見込みの差", "",
          "| 後続の走り方 | 実際 − その3 の見込み（平均） | 同（絶対値の平均） | 実際 − その通りの見込み（絶対値の平均） | 力行を惰行に替えた歩（平均） |", "|---|---|---|---|---|"]
    for v in VARS:
        e = df[f"後続の着_{v}"] - df["着の見込み_A"]
        ev = df[f"後続の着_{v}"] - df[f"着の見込み_{v}"]
        L.append(f"| {VAR_JA[v]} | {e.mean():+.1f} 秒 | {e.abs().mean():.1f} 秒 | {ev.abs().mean():.1f} 秒 | {df[f'力行を替えた_{v}'].mean():.0f} |")
    L.append("")
    # 2. 決め方ごと（4通りの平均）
    meths = ONESHOT + CLOSED
    L += ["## 2. 決め方ごとの乗客の時間（4通りの平均。前もって知る最良との差）", "",
          "| 決め方 | 留まる秒（平均） | W 差 | J 差 | W が前もって知る最良と同じ（±0.05秒）の状態 | 駅間停車が増えた（状態×走り方） |", "|---|---|---|---|---|---|"]
    L.append(f"| 前もって知る最良 | — | 0 | 0 | — | 0 |")
    L.append(f"| 知って1回の最良（W・J で別々） | {df['秒_知って1回_W'].mean():.0f}・{df['秒_知って1回_J'].mean():.0f} | "
             f"{(df['W_知って1回'] - df['W_前もって知る']).mean():.3f} | {(df['J_知って1回'] - df['J_前もって知る']).mean():.2f} | — | 0 |")
    for m in meths:
        d = df.dropna(subset=[f"W_{m}"])
        dw = d[f"W_{m}"] - d["W_前もって知る"]
        dj = d[f"J_{m}"] - d["J_前もって知る"]
        hold = d[f"秒_{m}"].mean()
        L.append(f"| {m}{'' if len(d) == len(df) else f'（{len(d)} 状態）'} | {hold:.0f} | {dw.mean():.3f} | {dj.mean():.2f} | "
                 f"{int((dw <= 0.05).sum())}/{len(d)} | {int(d[f'駅間停車が増えた_{m}'].sum())}/{4 * len(d)} |")
    L += ["", f"最良は、留めなかったときより駅間停車が増える秒を除いて選んだ（W は止まった列車の中の待ちを数えないため）。"
          f"W 最良の秒で駅間停車が増えたのは {int(df['W最良で駅間停車が増える'].sum())} 通り"
          f"（{', '.join(df.loc[df['W最良で駅間停車が増える'] > 0, '状態'])}）。J 最良の秒では増えない。"]
    L += ["", "毎秒見直す決め方の「留まる秒」は4通りの平均。J は走らせ直しで最大1.6秒ほど揺れる。",
          f"参考（差の大きさの目安）: 留まる秒（{GRID[0]}〜{GRID[-1]}秒と決め方の秒）で W がどれだけ変わるか＝その走り方で最悪 − 最良の平均 "
          f"W {df['W幅'].mean():.2f} 秒・J {df['J幅'].mean():.2f} 秒。", ""]
    # 2b. 長く留まるのが最良の状態（隣より先の列車が効く）を除いた比べ
    far = df[[f"秒最良W_{v}" for v in VARS]].min(axis=1) >= 90
    if far.any():
        e = df[~far]
        L += [f"### 2b. どの走り方でも 90 秒以上留まるのが最良の状態（{', '.join(df.loc[far, '状態'])}）を除いた {len(e)} 状態",
              "", "| 決め方 | 留まる秒（平均） | W 差 | " + " | ".join(f"W 差（{VAR_JA[v]}）" for v in VARS) + " | J 差 |",
              "|---|---|---|" + "---|" * len(VARS) + "---|"]
        L.append(f"| 知って1回の最良 | {e['秒_知って1回_W'].mean():.0f} | {(e['W_知って1回'] - e['W_前もって知る']).mean():.3f} | "
                 + " | ".join("—" for _ in VARS) + f" | {(e['J_知って1回'] - e['J_前もって知る']).mean():.2f} |")
        for m in meths:
            d = e.dropna(subset=[f"W_{m}"])
            L.append(f"| {m}{'' if len(d) == len(e) else f'（{len(d)} 状態）'} | {d[f'秒_{m}'].mean():.0f} | "
                     f"{(d[f'W_{m}'] - d['W_前もって知る']).mean():.3f} | "
                     + " | ".join(f"{(d[f'W_{m}_{v}'] - d[f'W最良_{v}']).mean():.3f}" for v in VARS)
                     + f" | {(d[f'J_{m}'] - d['J_前もって知る']).mean():.2f} |")
        L += ["", "最も良い秒（W）の平均: " + "・".join(f"{VAR_JA[v]} {e[f'秒最良W_{v}'].mean():.1f} 秒" for v in VARS)
              + f"。4通りで最も良い秒が同じ状態 {int((e[[f'秒最良W_{v}' for v in VARS]].nunique(axis=1) == 1).sum())}/{len(e)}。", ""]
    info = df["W_知って1回"] - df["W_前もって知る"]
    L += [f"後続の走り方を前もって知る値（知って1回の最良 − 前もって知る最良）: W 平均 {info.mean():.3f} 秒・最大 {info.max():.3f} 秒"
          f"（{df.loc[info.idxmax(), '状態']}）・0.05 秒を超える状態 {int((info > 0.05).sum())}/{len(df)}。", ""]
    # 3. 走り方ごと
    L += ["## 3. 後続の走り方ごとの W（その通りで最も良い秒との差の平均）", "",
          "| 決め方 | " + " | ".join(VAR_JA[v] for v in VARS) + " |", "|---|" + "---|" * len(VARS)]
    for m in meths:
        d = df.dropna(subset=[f"W_{m}"])
        L.append(f"| {m} | " + " | ".join(f"{(d[f'W_{m}_{v}'] - d[f'W最良_{v}']).mean():.3f}" for v in VARS) + " |")
    L += ["", "### 同じく J", "", "| 決め方 | " + " | ".join(VAR_JA[v] for v in VARS) + " |", "|---|" + "---|" * len(VARS)]
    for m in meths:
        d = df.dropna(subset=[f"J_{m}"])
        L.append(f"| {m} | " + " | ".join(f"{(d[f'J_{m}_{v}'] - d[f'J最良_{v}']).mean():.2f}" for v in VARS) + " |")
    L += ["", "### 走り方ごとの、最も良い秒（W）の平均と、毎秒見直す決め方が留まった秒の平均", "",
          "| | " + " | ".join(VAR_JA[v] for v in VARS) + " |", "|---|" + "---|" * len(VARS),
          "| 最も良い秒（W） | " + " | ".join(f"{df[f'秒最良W_{v}'].mean():.0f}" for v in VARS) + " |"]
    for m in CLOSED:
        L.append(f"| {m} | " + " | ".join(f"{df[f'秒_{m}_{v}'].mean():.0f}" for v in VARS) + " |")
    L.append("")
    # 4. 後続の様子ごと
    L += ["## 4. 後続の様子ごと（4通りの平均。W の前もって知る最良との差）", ""]
    key = ["すぐ発車", "規則（v30）", "均等化＋その3の見込み", "均等化（毎秒見直す）", "均等化＋4通りの平均", "Q2", "Q3"]
    L += ["| 後続の様子 | 状態 | 知って1回の最良 | " + " | ".join(key) + " |", "|---|---|---|" + "---|" * len(key)]
    for g, d in df.groupby("区分"):
        L.append(f"| {g} | {len(d)} | {(d['W_知って1回'] - d['W_前もって知る']).mean():.3f} | "
                 + " | ".join(f"{(d[f'W_{m}'] - d['W_前もって知る']).mean():.3f}" for m in key) + " |")
    L.append("")
    L += ["### 後続に取り戻す遅れの見込みがあるか（ある＝A〜C の走りが分かれる）", "",
          "| | 状態 | 知って1回の最良 | " + " | ".join(key) + " |", "|---|---|---|" + "---|" * len(key)]
    for g, d in df.groupby(df["取り戻す秒の見込み"] > 0.5):
        L.append(f"| {'ある' if g else 'ない'} | {len(d)} | {(d['W_知って1回'] - d['W_前もって知る']).mean():.3f} | "
                 + " | ".join(f"{(d[f'W_{m}'] - d['W_前もって知る']).mean():.3f}" for m in key) + " |")
    L.append("")
    # 5. LLM
    new = X2._load_done(os.path.join(OUT_DIR, "results.jsonl"))
    q3 = [r for k, r in new.items() if k.startswith("Q3|") and not r.get("error")]
    if q3:
        L += ["## 5. LLM Q3（ばらつきを伝えた）の答え", ""]
        dd = df.dropna(subset=["秒_Q3", "秒_Q2"])
        L.append(f"- 答えた状態 {len(q3)}。留まる秒の平均 Q2 {dd['秒_Q2'].mean():.0f}・Q3 {dd['秒_Q3'].mean():.0f}・均等化＋その3の見込み "
                 f"{dd['秒_均等化＋その3の見込み'].mean():.0f}・均等化＋4通りの平均 {dd['秒_均等化＋4通りの平均'].mean():.0f}")
        L.append(f"- Q3 が Q2 より長く留まる {int((dd['秒_Q3'] > dd['秒_Q2']).sum())}・同じ {int((dd['秒_Q3'] == dd['秒_Q2']).sum())}・"
                 f"短い {int((dd['秒_Q3'] < dd['秒_Q2']).sum())}")
        kw = {"ばらつき・4通り": ["ばらつ", "4通り", "４通り", "①", "②", "③", "④"],
              "走り方の違い（広く: シナリオ・パターン・最悪の場合なども）": ["4通り", "４通り", "①", "②", "③", "④", "シナリオ", "パターン",
                                                              "バリエーション", "走り方", "ケース", "最も遅い", "最悪"],
              "平均・中間": ["平均", "中間", "中央"],
              "最悪・遅い場合": ["遅い場合", "遅く走る", "最悪", "④"], "乗客": ["乗客", "乗って"]}
        for nm, ws in kw.items():
            L.append(f"- 理由に「{nm}」に当たる言葉: {sum(1 for r in q3 if any(w in r.get('reason', '') for w in ws))}/{len(q3)}")
        miss3 = [s for s in df["状態"] if s not in set(dd["状態"])]
        if miss3:
            L.append(f"- Q3 が答えの形をそろえられなかった状態（除いた）: {', '.join(miss3)}")
        L += ["", f"Q3 が答えた {len(dd)} 状態だけで比べると（前もって知る最良との差・4通りの平均）:", "",
              "| 決め方 | 留まる秒（平均） | W 差 | J 差 |", "|---|---|---|---|"]
        for m in ["すぐ発車", "規則（v30）", "均等化＋その3の見込み", "均等化＋4通りの平均", "均等化（毎秒見直す）", "Q1", "Q2", "Q3"]:
            L.append(f"| {m} | {dd[f'秒_{m}'].mean():.0f} | {(dd[f'W_{m}'] - dd['W_前もって知る']).mean():.3f} | "
                     f"{(dd[f'J_{m}'] - dd['J_前もって知る']).mean():.2f} |")
        L.append("")
    return "\n".join(L) + "\n"


def figures(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    X2._font()
    col_v = {"A": "#2f7f6f", "B": "#7fb3a6", "C": "#d9822b", "D": "#b5541c"}
    # 図1: 見込みの誤差
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    for i, v in enumerate(VARS):
        e = (df[f"後続の着_{v}"] - df["着の見込み_A"]).dropna()
        x = i + (np.random.RandomState(i).rand(len(e)) - 0.5) * 0.35
        ax.scatter(x, e, s=16, color=col_v[v], alpha=0.85, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [e.mean()] * 2, color="#222", lw=1.6, zorder=4)
        ax.annotate(f"平均 {e.mean():+.0f}秒", (i + 0.28, e.mean()), fontsize=8.5, va="center", color="#333")
    ax.axhline(0, color="#666", lw=0.8)
    ax.set_xticks(range(len(VARS)))
    ax.set_xticklabels([VAR_JA[v] for v in VARS], fontsize=9)
    ax.set_xlim(-0.5, len(VARS) - 0.5 + 0.45)
    ax.set_axisbelow(True)
    ax.set_ylabel("後続の実際の着 − その3 の見込み［秒］（正＝実際は遅い）")
    ax.set_title("図1 後続の走り方ごとの、到着見込みの外れ（自列車がすぐ発車したとき）", fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図1_走り方ごとの見込みの外れ.png"))
    plt.close(fig)
    # 図2: 決め方ごとの W・J（4通りの平均・前もって知る最良との差）
    meths = ["知って1回の最良"] + ONESHOT + CLOSED
    far = df[[f"秒最良W_{v}" for v in VARS]].min(axis=1) >= 90
    far_ids = ", ".join(df.loc[far, "状態"])
    e = df[~far]
    panels = [(df, "W", f"W（駅での待ち）・{len(df)} 状態")]
    if far.any():
        panels.append((e, "W", f"W・{far_ids} を除く {len(e)} 状態"))
    panels.append((df, "J", f"J（待ち＋乗車時間）・{len(df)} 状態"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels) + 1.5, 5.8), dpi=150)
    for ax, (dfx, mk, unit) in zip(axes, panels):
        vals, cols = [], []
        for m in meths:
            if m == "知って1回の最良":
                vals.append((dfx[f"{mk}_知って1回"] - dfx[f"{mk}_前もって知る"]).mean())
                cols.append("#9aa5b1")
            else:
                d = dfx.dropna(subset=[f"{mk}_{m}"])
                vals.append((d[f"{mk}_{m}"] - d[f"{mk}_前もって知る"]).mean())
                cols.append("#5b6b7d" if m in CLOSED else ("#b5541c" if m.startswith("Q") else "#2f7f6f"))
        y = np.arange(len(meths))[::-1]
        ax.barh(y, vals, color=cols, height=0.62)
        for yy, v in zip(y, vals):
            ax.annotate(f"{v:.2f}", (v, yy), xytext=(3, 0), textcoords="offset points", fontsize=8, va="center", color="#333")
        ax.set_yticks(y)
        ax.set_yticklabels(meths if ax is axes[0] else [""] * len(meths), fontsize=9)
        ax.set_title(unit, fontsize=10)
        ax.set_xlabel(f"{mk} の差［秒］（前もって知る最良との差）")
        ax.set_axisbelow(True)
        ax.axvline(0, color="#444", lw=0.8)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
        pad = 0.25 * (hi - lo if hi > lo else 1.0)
        ax.set_xlim(lo - (pad if lo < 0 else 0.0), hi + pad)
    fig.suptitle("図2 決め方ごとの乗客の時間（後続の走り方4通りの平均・小さいほど良い）\n"
                 "灰色＝ばらつきを知って1回で決める最良・緑＝決まった規則で1回・橙＝LLM で1回・紺＝毎秒見直す"
                 + (f"（{far_ids}＝どの走り方でも 90 秒以上留まるのが最良の状態）" if far.any() else ""), fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT_DIR, "図2_決め方ごとのWとJ.png"))
    plt.close(fig)
    # 図3: 走り方ごとの W（その通りの最良との差）
    key = ["すぐ発車", "規則（v30）", "均等化＋その3の見込み", "均等化（毎秒見直す）", "均等化＋4通りの平均", "Q2", "Q3"]
    col_m = ["#9aa5b1", "#5b6b7d", "#2f7f6f", "#1d4e89", "#7fb3a6", "#e8a35a", "#b5541c"]
    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=150)
    w = 0.8 / len(key)
    for j, m in enumerate(key):
        d = e.dropna(subset=[f"W_{m}"])
        vals = [(d[f"W_{m}_{v}"] - d[f"W最良_{v}"]).mean() for v in VARS]
        ax.bar(np.arange(len(VARS)) - 0.4 + w * (j + 0.5), vals, width=w * 0.92, color=col_m[j], label=m)
    ax.set_xticks(range(len(VARS)))
    ax.set_xticklabels([VAR_JA[v] for v in VARS], fontsize=9.5)
    ax.set_ylabel("W の差［秒］（その走り方で最も良い秒との差・平均）")
    ax.set_title("図3 後続の走り方ごとの W（小さいほど良い）" + (f"・{far_ids} を除く {len(e)} 状態" if far.any() else ""), fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, title="決め方", title_fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図3_走り方ごとのW.png"))
    plt.close(fig)
    # 図4: 留まる秒（走り方ごと）
    fig, ax = plt.subplots(figsize=(13.0, 4.8), dpi=150)
    xs = np.arange(len(VARS))
    ax.plot(xs, [e[f"秒最良W_{v}"].mean() for v in VARS], color="#222", lw=2, marker="o", label="その走り方で最も良い秒（W）")
    for m, c, mk in (("規則（v30）", "#5b6b7d", "s"), ("均等化（毎秒見直す）", "#1d4e89", "D")):
        ax.plot(xs, [e[f"秒_{m}_{v}"].mean() for v in VARS], color=c, lw=1.6, marker=mk,
                label=m if "毎秒" in m else f"{m}（毎秒見直す）")
    for m, c, ls in (("均等化＋その3の見込み", "#2f7f6f", "--"), ("均等化＋4通りの平均", "#7fb3a6", "--"), ("Q2", "#e8a35a", ":"), ("Q3", "#b5541c", ":")):
        d = e.dropna(subset=[f"秒_{m}"])
        ax.plot(xs, [d[f"秒_{m}"].mean()] * len(VARS), color=c, lw=1.4, ls=ls, label=f"{m}（1回で決める）")
    ax.set_xticks(xs)
    ax.set_xticklabels([VAR_JA[v] for v in VARS], fontsize=9.5)
    ax.set_ylabel("留まる秒の平均［秒］")
    ax.set_title("図4 後続の走り方ごとの、最も良い留まる秒と、決め方ごとの留まった秒" + (f"（{far_ids} を除く {len(e)} 状態）" if far.any() else ""), fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図4_走り方ごとの留まる秒.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p = sub.add_parser("test")
    p.add_argument("--sid", default="S00")
    p.add_argument("--pairs", default="", help="走り方:tag をカンマで（例 B:h0,A:rule）。省略で4通りの h0・eqcl と A の h20")
    p.add_argument("--workers", type=int, default=10)
    p = sub.add_parser("truth")
    p.add_argument("--workers", type=int, default=18)
    p = sub.add_parser("run")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--show", default="")
    p.add_argument("--no-pause", action="store_true")
    p = sub.add_parser("analyze")
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--no-run", action="store_true")
    a = ap.parse_args()
    return {"plan": cmd_plan, "test": cmd_test, "truth": cmd_truth, "run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
