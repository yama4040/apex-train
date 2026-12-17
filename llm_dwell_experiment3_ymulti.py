# -*- coding: utf-8 -*-
"""
停車時間の判断を LLM に任せる試し その3: 後続列車の到着見込みを渡せば、駅での間隔調整を LLM が判断できるか
（2026-12-05・利用者「わかる情報として ①後続列車の突発的遅延観測 ②列車の間隔によって、遅延回復をするのか通常運転で走行するのか
③運転モードによって、次の駅の到着予定時間が概算で算出できる ④現在の先行列車と後続列車の間隔 ⑤概算の到着予定時刻から間隔調整を
すべきか否かを判断できるのでは？ これらを LLM に渡すことで、間隔調整を LLM の判断でできるか実験を行ってください」・
docs_マルチエージェント_設計.md §18.30）。

その2（llm_dwell_experiment2_ymulti.py・§18.29）では、前後の列車の走行状況を渡すと、LLM は「後続が遅延回復運転中なら後ろとの間隔は縮む」と
読めたが、留まる秒は規則（v30）と同程度だった。残った弱点は ①止まっている列車がいつ出るか読めない ②ラッシュで「後ろが開いていく」を
「だから留まる」につなげない ③変化の無い所に変化を読む。今回は、後続がこの駅に着く・発車する見込みを Python が規則から算出して渡し、
LLM には「見込みから間隔調整をすべきか・何秒留まるか」だけを判断させる。

後続の到着見込み（follower_estimate）: CBTC と運行の記録で分かる量と、各列車が従う運転の規則（v30）だけから求めた概算
  停車中の後続: 標準の停車・ダイヤの発車時刻の残り（後続が公開している値）。標準の停車とダイヤの発車時刻を過ぎて止まっていれば（延びを観測）、
    後続の後ろが開いていれば（後続の前後の間隔の偏り ≦ −10秒）規則どおり前後の間隔がそろうまで留まる（あと (−10−偏り)÷2 秒）、
    そうでなければ突発的な遅延（定義: 標準の停車に足される延びは最大30秒）で、あと最大 (30−延び) 秒・目安はその半分。
    指令の対応で止まっていれば、後続が公開している指令の目安（いつ終わるかは分からない）。
    発車したあとの運転モードは、発車時の遅れと後ろとの間隔から規則（v18: 取り戻すのは前後の到着間隔がそろうところまで・
    取り戻す遅れが10秒未満なら通常運転）で決める。
  走行中の後続: 今の運転モード（規則が間隔から決めたもの）で、遅延回復運転なら取り戻す秒（目標の遅れまで・区間の余裕まで）だけ早く、
    間隔調整で前が詰まっていれば偏りの半分（1区間で最大30秒）だけ遅く、そのほかは標準運転曲線どおりに着く。
  着いたら標準の停車30秒（ダイヤの発車時刻より前には出ない）。自列車が長く留まると後続は駅の手前で待つ（自列車の発車の15秒後より前には着けない）。

状態: その2 の41状態（後続の突発的な遅延を観測している状態は無かった）に、後続の突発的な遅延（駅の停車が延びる。指令なし）の状態を足す
  D  後続が突発的な遅延で駅に止まっている（標準の停車とダイヤの発車時刻を過ぎている＝延びを観測している）
  E  後続が突発的な遅延のあと走っている（前の駅の停車が延びて遅れて発車した）

LLM への聞き方（同じ状態を2通り・各1回・temperature 0）:
  Q1  その2 の P0 と同じ方針・自列車の様子 ＋ 前後の列車の様子と後続の到着見込み（①〜④）。見込みの表なし
  Q2  Q1 ＋ あと何秒留まるかごとの見込みの表（到着見込みから求めた前後の発車の間隔・この駅の乗客の平均待ち時間など）
答え: 間隔調整が要るか（要る・要らない）・あと何秒留まるか・留まったあとの先行・後続との間隔の見込み・理由。

比べる（走らせ直し・CPU）: その2 と同じ物差し（乗客1人あたりの所要時間 J・平均待ち時間 W・遅れの合計）。規則（v30）・すぐ発車・最良に加え、
同じ見込みを使う規則（規則＋見込み: 前後の間隔の差が −60秒〔日中 −120秒〕以下なら −10秒まで留まる）と、見込みで前後の間隔をそろえる秒（均等化）。
その2 の P0〜P2 の答え（41状態）とも並べる。見込みの当たり具合（後続の実際の着と比べた誤差）も測る。

使い方:
  cd /home/haru1/apex-train
  # 1. 状態を集める（新しいシナリオを規則どおりで走らせる・CPU）と、その2 の41状態の履歴（先行の発車時刻など）を取る
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment3_ymulti.py make --workers 24
  # 2. 正解を作る（新しい状態を h 秒留めて走らせ直す・CPU）
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment3_ymulti.py truth --workers 24
  # 3. LLM に聞く（東西線の評価が順番待ちで動いていたら止め、終わったら動かし直す）。プロンプトを見るだけ: ... run --show "Q1|S03"
  YMULTI_ROUTE=ext5 nohup uv run python llm_dwell_experiment3_ymulti.py run --workers 3 --no-analyze > 評価済ログ_Yamagata_停車時間の試し3/run.log 2>&1 &
  # 4. まとめる（LLM などの秒数で走らせ直して比べ、表と図を出す）
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment3_ymulti.py analyze --workers 24
"""
import argparse
import contextlib
import io
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YMULTI_ROUTE", "ext5")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, ROOT)
import llm_dwell_experiment_ymulti as X1       # noqa: E402  1回目の部品（運用の方針・状態の判定・1歩試す）
import llm_dwell_experiment2_ymulti as X2      # noqa: E402  その2 の部品（状態を集める・走らせ直す・J の物差し）

IN_DIR = os.path.join(ROOT, "評価用csv_Yamagata_停車時間の試し3")
OUT_DIR = os.path.join(ROOT, "評価済ログ_Yamagata_停車時間の試し3")
HGRID = X2.HGRID                                  # 正解を作るときに留める秒
TABLE_H = [0, 10, 20, 30, 45, 60, 90, 120, 180]   # 見込みの表の「あと留まる秒」
CONDS = ("Q1", "Q2")
OLD_CONDS = ("P0", "P1", "P2")
SUDDEN_MAX_S = 30.0          # 突発的な遅延の定義: 標準の停車に足される延びは最大30秒
ENTER_AFTER_S = 15.0         # 自列車が発車してから、すぐ後ろで待つ後続がこの駅に着くまでの目安
SPACING_RUN_MAX_S = 30.0     # 間隔調整で走りながら遅らせられるのは1区間で最大30秒程度（config_ymulti.SPACING_HOLD_DEVIATION_S の注記）
HOLD_CAP_S = 300
NEW_TARGET = {(False, "D"): 7, (True, "D"): 3, (False, "E"): 4, (True, "E"): 2}
CLASS_JA = {"R": "後続が遅延回復中", "L": "後続が停車を延ばしている", "O": "後ろが実際に開いている", "N": "そのほか",
            "D": "後続が突発的な遅延で停車中", "E": "後続が突発的な遅延のあと走行中"}
_f = X1._f
_G = {}


def _mods():
    return X2._mods()


# =============================================================================
# 共通: 走らせ直して全列車の着発を取る
# =============================================================================
def _events_of(sim):
    """全列車（走行表の先行・後続モデルも）の各駅の着発の時刻（経路の番号 ridx: 1=羽前成田 … LAST=四季の郷）。"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    out = {}
    for u in sim.units:
        if u.kind in ("priv_fwd", "priv_bw"):
            continue
        ev = {"kind": u.kind, "D": float(getattr(u, "D", 0.0)), "arr": {}, "dep": {}}
        for r in range(1, MS.LAST + 1):
            a, d = u.event("arr", r, sim.T), u.event("dep", r, sim.T)
            if a is not None:
                ev["arr"][str(r)] = float(a)
            if d is not None:
                ev["dep"][str(r)] = float(d)
        try:
            ev["sched_dep"] = {str(r): float(u.sched_dep(r)) for r in range(1, MS.LAST + 1)}
        except Exception:
            ev["sched_dep"] = {}
        out[u.name] = ev
    return out


def _force_ev(task):
    """X2._force と同じ走らせ直し（選んだ停車の列車だけ h 秒留める）。h=0 なら全列車の着発も返す。"""
    sim = X2._setup()
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    B_, P_ = int(Actions.deceleration), int(Actions.acceleration)
    scen = task["scen"]
    drivers, target = [], None
    for tr in scen["trains"]:
        d = E.make_driver("rule")
        if tr["name"] == task["train"]:
            d = target = X2.ForceHold(d, task["station"], task["T0"], task["T0"] + 1.0 + task["h"], True,
                                      capture_T=(task["T0"],) if task.get("capture") else (), B_=B_, P_=P_)
        drivers.append(d)
    sim.setup(scen, drivers)
    sim.run(until_tail=True)
    summ, _trains, _st = E.episode_metrics(sim, scen, "rule")
    pt = X2.passenger_time(sim)
    u = [x for x in sim.units if isinstance(x, MS.LifeUnit) and x.name == task["train"]][0]
    dep = u.event("dep", task["station"] + 1, sim.T)
    out = {"sid": task["sid"], "h": task["h"], "W": float(summ["W_mean"]), "delay_sum": float(summ["delay_sum"]),
           "failures": int(summ["failures"]), "stop_mid_s": int(summ["stop_mid_s"]), "suspended": bool(summ["suspended"]),
           "dep_T": None if dep is None else float(dep), **pt}
    if task.get("capture"):
        cap = target.captured.get(task["T0"]) if target else None
        out["same"] = bool(cap is not None and all(abs(_f(cap["raw"], k) - _f(task["raw0"], k)) < 1e-6
                                                    for k in ("time", "position", "headway_deviation", "headway_backward", "total_delay")))
        k = int(task["station"])
        f = u.follower
        out["next"] = {"ego_arr": u.event("arr", k + 2), "f_arr": None if f is None else f.event("arr", k + 2),
                       "f_arr_here": None if f is None else f.event("arr", k + 1), "f_name": None if f is None else f.name}
        out["events"] = _events_of(sim)
        out["names"] = {"leader": None if u.leader is None else u.leader.name, "follower": None if f is None else f.name,
                        "follower2": None if (f is None or getattr(f, "follower", None) is None) else f.follower.name}
    return out


# =============================================================================
# 1. 状態を集める（make）
# =============================================================================
def scenarios_sudden(day_only=False):
    """後続の突発的な遅延（駅の停車が延びる・指令なし・本人にも後ろにも知らせない）が、前を走る列車の駅の発車判断のときに見える場面。
    羽前成田の初期の遅れ d0 で後続の着く時刻をずらし、延び e が自列車の「発車してよくなった秒」に重なるようにする。"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    tm, case = MSC._trains_min_gap, MSC._case
    N = MSC.NAMES
    out = []
    if not day_only:
        # 自列車が蚕桑・後続が白兎で延びる（ラッシュ）
        for hw, d0s in ((120, (40, 60, 80, 100)), (90, (60, 80, 100))):
            for i in (1, 2, 3):
                for d0 in d0s:
                    for e in (15, 30):
                        out.append(case(f"sd1_{hw}_{N[i]}{d0}_e{e}", f"5本・{hw}秒・{N[i]} が+{d0}秒で発車し白兎で+{e}秒",
                                        tm(5, hw, delays={i: d0}, extra={i: {1: e}})))
        # 自列車が白兎・後続が羽前成田で延びる（ラッシュ）
        for hw, d0s in ((120, (70, 80)), (90, (100, 110))):
            for i in (1, 2, 3):
                for d0 in d0s:
                    for e in (20, 30):
                        out.append(case(f"sd0_{hw}_{N[i]}{d0}_e{e}", f"5本・{hw}秒・{N[i]} が+{d0}秒で着き羽前成田で+{e}秒",
                                        tm(5, hw, delays={i: d0}, extra={i: {0: e}})))
        # 後続が延びたあと走っている（ラッシュ）
        for i in (1, 2):
            for st in (0, 1, 2):
                out.append(case(f"sr_120_{N[i]}_{st}", f"5本・120秒・{N[i]} が駅{st}で+30秒", tm(5, 120, extra={i: {st: 30}})))
    # 日中: 自列車が遅れていて、後続が蚕桑（自列車は鮎貝）・白兎（自列車は蚕桑）で延びる
    for i in (1, 2):
        for L in (100, 140):
            for e in (20, 30):
                out.append(case(f"dsd2_{N[i - 1]}{L}_{N[i]}e{e}", f"5本・300秒・{N[i - 1]} が+{L}秒・{N[i]} が蚕桑で+{e}秒",
                                tm(5, 300, delays={i - 1: L}, extra={i: {2: e}})))
        for L in (180, 200):
            out.append(case(f"dsd1_{N[i - 1]}{L}_{N[i]}e30", f"5本・300秒・{N[i - 1]} が+{L}秒・{N[i]} が白兎で+30秒",
                            tm(5, 300, delays={i - 1: L}, extra={i: {1: 30}})))
        for st in (0, 1, 2):
            out.append(case(f"dsr_{N[i]}_{st}", f"5本・300秒・{N[i]} が駅{st}で+30秒", tm(5, 300, extra={i: {st: 30}})))
    return out


def classify_new(c, scen):
    """新しい状態の種類（D・E。どちらでもなければ X）。後続の延びはシナリオの extra（本人にも知らせない最低停車の足し）で確かめる。"""
    F = c["ctx"]["follower"]
    if F is None or not F.get("agent"):
        return "X"
    tr = {t["name"]: t for t in scen["trains"]}.get(F["name"]) or {}
    extra = {int(k): float(v) for k, v in dict(tr.get("extra") or {}).items()}
    if F["dw"]:
        if F.get("reason") in ("dispatch", "dispatch_wait", "blocked"):
            return "X"
        j = int(F["station"])
        if extra.get(j, 0.0) > 0.0 and float(F.get("over") or 0.0) >= 3.0:
            return "D"
        return "X"
    s = int(F.get("section", -1))
    if any(extra.get(j, 0.0) > 0.0 for j in range(0, s + 1)) and float(F.get("delay") or 0.0) >= 10.0:
        return "E"
    return "X"


def _pick_new(found, rng):
    picks = []
    for (day, cls), n in NEW_TARGET.items():
        cand = [i for i, c in enumerate(found) if c["day"] == day and c["cls"] == cls]
        rng.shuffle(cand)
        if cls == "D":      # 観測した延びが小さい（あと長く止まりうる）ものと大きいものを交互に
            small = [i for i in cand if float(found[i]["ctx"]["follower"].get("over") or 0) < 15.0]
            big = [i for i in cand if float(found[i]["ctx"]["follower"].get("over") or 0) >= 15.0]
            cand = [x for pair in zip(small, big) for x in pair] + small[len(big):] + big[len(small):]
        chosen, used, sigs = [], set(), set()
        for rnd in range(3):
            for i in cand:
                if len(chosen) >= n:
                    break
                if i in chosen:
                    continue
                c = found[i]
                sg = X2._signature(c)
                if sg in sigs:
                    continue
                key = c["ep"] if rnd == 0 else ((c["ep"], c["train"]) if rnd == 1 else None)
                if key is not None and key in used:
                    continue
                chosen.append(i)
                sigs.add(sg)
                if key is not None:
                    used.add(key)
        picks += chosen
    return picks


def make(a):
    """新しいシナリオで状態を集めて選び、その2 の41状態とまとめて states.jsonl に書く。あわせて全状態の h=0 の走らせ直しで着発を取る。"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    import pickle
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    assert CFG.ROUTE == "ext5"
    os.makedirs(IN_DIR, exist_ok=True)
    rng = random.Random(a.seed)
    t0 = time.time()
    scens = scenarios_sudden()
    if a.quick:
        scens = scens[::max(1, len(scens) // 10)]
    tasks = [{"ep": s["name"], "scen": s} for s in scens]
    scen_by_ep = {t["ep"]: t["scen"] for t in tasks}
    cpath = os.path.join(IN_DIR, "candidates.pkl")
    if a.reuse and os.path.exists(cpath):
        found = pickle.load(open(cpath, "rb"))
        print(f"候補を使い回す（{len(found)}）", flush=True)
    else:
        found = []
        print(f"{time.strftime('%H:%M:%S')} 走らせる {len(tasks)} 本（規則どおり v30・並列 {a.workers}）", flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            for k, f in enumerate(ex.map(X2._collect, tasks, chunksize=1), 1):
                found += f
                if k % 20 == 0 or k == len(tasks):
                    print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
        pickle.dump(found, open(cpath, "wb"))
    margins = json.load(open(os.path.join(X2.IN_DIR, "route_margin.json"), encoding="utf-8"))
    json.dump(margins, open(os.path.join(IN_DIR, "route_margin.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    mg = [m["margin"] for m in margins]
    for c in found:
        c["day"] = bool(rf.is_daytime(c["raw"]))
        c["dev"] = _f(c["raw"], "headway_deviation")
        c["cls"] = classify_new(c, scen_by_ep[c["ep"]])
        c["rec_before"] = X2.recoverable_before(c["ctx"]["follower"], c["station"], mg, MS)
    df = pd.DataFrame([{"day": c["day"], "cls": c["cls"]} for c in found])
    print("候補（日中 × 種類）:\n" + df.groupby(["day", "cls"]).size().unstack(fill_value=0).to_string(), flush=True)
    picks = _pick_new(found, rng)
    old_states = [json.loads(l) for l in open(os.path.join(X2.IN_DIR, "states.jsonl"), encoding="utf-8")]
    old_stops = json.load(open(os.path.join(X2.IN_DIR, "stops.json"), encoding="utf-8"))
    states, stops = [], {}
    for st in old_states:
        st = dict(st, src="exp2")
        states.append(st)
        stops[st["state_id"]] = old_stops[st["state_id"]]
    n0 = len(old_states)
    for n, i in enumerate(picks):
        c = found[i]
        sid = f"S{n0 + n:02d}"
        raw = c["raw"]
        states.append({"state_id": sid, "src": "exp3", "ep": c["ep"], "train": c["train"], "station": c["station"],
                       "station_name": X1.station_name(CFG, c["station"]), "next_station_name": X1.station_name(CFG, c["station"] + 1),
                       "T": c["T0"], "day": c["day"], "cls": c["cls"], "dev": c["dev"], "dw_el0": c["dw_el0"],
                       "raw": {k: raw.get(k) for k in list(rf.RAW_COLS) + ["planned_interval"]},
                       "table": X2.outcome_table(raw), "ctx": c["ctx"], "rec_before": c["rec_before"],
                       "rule": {"hold": float(RR.evaluate(dict(c["rows"]["待機"]))), "depart": float(RR.evaluate(dict(c["rows"]["発車"]))),
                                "hold_linear": X1.rule_hold_linear(raw, rf, RR),
                                "hold_run": (None if c["rule_dep_T"] is None else max(0.0, c["rule_dep_T"] - c["T0"] - 1.0)),
                                **c["rule_run"]}})
        stops[sid] = {"ep": c["ep"], "scen": scen_by_ep[c["ep"]], "train": c["train"], "station": c["station"], "T0": c["T0"],
                      "dw_el0": c["dw_el0"], "raw0": {k: raw.get(k) for k in ("time", "position", "headway_deviation", "headway_backward",
                                                                                 "total_delay")}}
    print(f"選んだ新しい状態 {len(picks)}（その2 の {n0} 状態と合わせて {len(states)}）", flush=True)
    with open(os.path.join(IN_DIR, "states.jsonl"), "w", encoding="utf-8") as fh:
        for st in states:
            fh.write(json.dumps(st, ensure_ascii=False, default=float) + "\n")
    json.dump(stops, open(os.path.join(IN_DIR, "stops.json"), "w", encoding="utf-8"), ensure_ascii=False, default=float)
    # 全状態の h=0 の走らせ直し（着発の履歴・後続の実際の着）。その2 の状態は正解（h=0）と同じ走りになるはず
    hist_path = os.path.join(IN_DIR, "hist.jsonl")
    have = set()
    if os.path.exists(hist_path):
        have = {json.loads(l)["sid"] for l in open(hist_path, encoding="utf-8")}
    htasks = [{"sid": sid, "h": 0, "scen": s["scen"], "train": s["train"], "station": s["station"], "T0": s["T0"], "capture": True,
               "raw0": s["raw0"], "dw_el0": s["dw_el0"]} for sid, s in stops.items() if sid not in have]
    print(f"{time.strftime('%H:%M:%S')} 履歴の走らせ直し {len(htasks)} 本", flush=True)
    with ProcessPoolExecutor(a.workers) as ex, open(hist_path, "a", encoding="utf-8") as fh:
        for k, r in enumerate(ex.map(_force_ev, htasks, chunksize=1), 1):
            fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
            fh.flush()
            if k % 20 == 0 or k == len(htasks):
                print(f"  {k}/{len(htasks)}（{time.time() - t0:.0f}秒）", flush=True)
    write_list()
    print(f"{time.strftime('%H:%M:%S')} 終わり（{time.time() - t0:.0f}秒）", flush=True)


def load_states():
    states = [json.loads(l) for l in open(os.path.join(IN_DIR, "states.jsonl"), encoding="utf-8")]
    hist = {}
    p = os.path.join(IN_DIR, "hist.jsonl")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            hist[d["sid"]] = d
    margins = json.load(open(os.path.join(IN_DIR, "route_margin.json"), encoding="utf-8"))
    for st in states:
        st["hist"] = hist.get(st["state_id"])
    return states, margins


# =============================================================================
# 後続の到着見込み（CBTC と運行の記録で分かる量と規則だけから）
# =============================================================================
def follower_estimate(st, margins):
    """後続がこの駅に着く・発車する見込み（今＝t0+1 を0とした秒）と、その根拠。様子が読めなければ ok=False。"""
    CFG = _mods()[0]
    MS = _mods()[5]
    F = st["ctx"]["follower"]
    k = int(st["station"])
    if F is None or not F.get("agent"):
        return {"ok": False}
    R = [float(x) for x in CFG.RUNNING_TIMES]
    mg = [float(m["margin"]) for m in margins]
    F2 = st["ctx"].get("follower2")
    has_back = F2 is not None
    sr = X2.std_reach(F, k)                    # t0 から: 標準運転曲線どおり・駅は公開の残り（その2 の表の前提）
    if sr is None:
        return {"ok": False}
    fdev = float(F.get("dev") or 0.0)
    out = {"ok": True, "std_arr": sr - 1.0, "has_back": has_back, "F_dev": fdev}
    if F["dw"]:
        j = int(F["station"])
        pub = float(F.get("remaining_hold") or 0.0)
        rsn = F.get("reason")
        over = float(F.get("over") or 0.0)
        sched_rem = float(F.get("sched_dep_rem") or 0.0)
        out.update({"where": "dwell", "j": j, "over": over, "pub": pub, "dw_el": float(F.get("dw_el") or 0.0)})
        if rsn == "dispatch":
            kind, rem, rem_hi = "dispatch", pub, None
        elif over >= 0.5 and fdev <= -10.0:
            kind, rem, rem_hi = "holding", max(0.0, (-10.0 - fdev) / 2.0), None
        elif over >= 0.5:
            rem_hi = max(0.0, SUDDEN_MAX_S - over)
            kind, rem = "sudden", rem_hi / 2.0
        else:
            kind, rem, rem_hi = "standard", pub, None
        delay_dep = max(0.0, rem - sched_rem)              # 発車したときの遅れ（ダイヤの発車時刻から）
        dev_dep = fdev + 2.0 * rem                         # 留まる1秒ごとに後続の偏りは約2秒正の側へ
        tgt = max(0.0, delay_dep - dev_dep / 2.0) if has_back else 0.0
        need = delay_dep - tgt
        mode = "delay_recovery" if need >= 10.0 else "normal"
        rec_max = sum(mg[s] for s in range(j, k))
        rec = min(need, rec_max) if mode == "delay_recovery" else 0.0
        base = rem + R[j] + sum(X2.STD_DWELL_S + R[i] for i in range(j + 1, k))
        arr = base - rec
        sched_arr = sched_rem + R[j] + sum(X2.STD_DWELL_S + R[i] for i in range(j + 1, k))
        out.update({"kind": kind, "rem": rem, "rem_hi": rem_hi, "delay_dep": delay_dep, "target": tgt, "need": need, "mode": mode,
                    "rec": rec, "rec_max": rec_max, "slow": 0.0})
    else:
        s = int(F["section"])
        mode = str(F.get("mode"))
        fdl = float(F.get("delay") or 0.0)
        tgt = max(0.0, fdl - fdev / 2.0) if has_back else 0.0
        rec = slow = 0.0
        rec_max = float(st.get("rec_before") or 0.0)
        if mode == "delay_recovery":
            rec = min(max(0.0, fdl - tgt), rec_max)
        elif mode == "spacing" and fdev < 0.0:
            a_, b_ = X2.station_km(MS, s), X2.station_km(MS, s + 1)
            frac = min(1.0, max(0.0, (b_ - float(F["x"])) / max(1e-6, b_ - a_)))
            slow = min(-fdev / 2.0, SPACING_RUN_MAX_S * frac)
        arr = sr - rec + slow
        sched_arr = sr - fdl
        out.update({"where": "run", "section": s, "kind": "run", "delay": fdl, "target": tgt, "need": max(0.0, fdl - tgt), "mode": mode,
                    "rec": rec, "rec_max": rec_max, "slow": slow})
    out["arr"] = arr - 1.0                               # 今（t0+1）からの秒
    out["sched_arr"] = sched_arr - 1.0
    out["dep"] = max(out["arr"], out["sched_arr"]) + X2.STD_DWELL_S
    return out


def leader_dep_here(st):
    """先行がこの駅を発車した時刻（通算）。履歴が無ければ None。"""
    h = st.get("hist")
    if not h:
        return None
    nm = (h.get("names") or {}).get("leader")
    if nm is None:
        return None
    ev = h["events"].get(nm) or {}
    return ev.get("dep", {}).get(str(int(st["station"]) + 1))


def intervals(st, est, h):
    """あと h 秒留まって発車したときの、この駅の先行との発車の間隔 a・後続との発車の間隔 b など（見込み）。"""
    ld = leader_dep_here(st)
    now = float(st["T"]) + 1.0
    a = (now - ld) + h if ld is not None else None
    f_arr = max(est["arr"], h + ENTER_AFTER_S)            # 自列車が留まると、後続はその発車の15秒後より前には着けない
    f_dep = max(f_arr, est["sched_arr"]) + X2.STD_DWELL_S
    b = f_dep - h
    bwait = max(0.0, h + ENTER_AFTER_S - est["arr"])
    w = (a * a + b * b) / (2.0 * (a + b)) if (a is not None and a + b > 0) else None
    return {"h": h, "a": a, "b": b, "diff": None if a is None else b - a, "bwait": bwait, "w": w,
            "delay": _f(st["raw"], "total_delay") + h}


def est_holds(st, est):
    """同じ見込みを使う規則（規則＋見込み）と均等化の秒。"""
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    th = rf.spacing_hold_threshold(st["raw"])
    i0 = intervals(st, est, 0.0)
    if i0["a"] is None:
        return None, None
    dev0 = i0["a"] - i0["b"]
    rule_h = 0
    if th is not None and dev0 <= -th:
        rule_h = next((h for h in range(0, HOLD_CAP_S + 1) if (lambda r: r["a"] - r["b"])(intervals(st, est, h)) >= -CFG.SPACING_HOLD_END_S),
                      HOLD_CAP_S)
    eq_h = next((h for h in range(0, HOLD_CAP_S + 1) if (lambda r: r["a"] - r["b"])(intervals(st, est, h)) >= 0.0), HOLD_CAP_S)
    return int(rule_h), int(eq_h)


# =============================================================================
# 2. LLM に聞く（run）
# =============================================================================
HEAD = ("あなたは鉄道の運転士・運転整理の専門家です。山形鉄道（羽前成田→白兎→蚕桑→鮎貝→四季の郷の5駅）を、複数の列車が続いて走っています。"
        "ある列車が駅に停車していて、今すぐ発車できる状態です。前後の列車の様子と、後続列車がこの駅に着く・発車する見込み（算出済み）から、"
        "この駅で間隔調整（駅に留まって前後の列車との間隔をそろえること）をすべきかを判断し、あと何秒この駅に留まるのがよいかを答えてください。"
        "数値の基準は与えないので、運用の方針と見込みから総合的に判断してください。")


def _situation3(st, CFG):
    """自列車の様子（その2 の P0 から、前後の間隔の偏りなど環境の一次の見込みの値を外したもの）。"""
    raw = st["raw"]
    pi = _f(raw, "planned_interval", _f(raw, "standard_headway"))
    k = int(st["station"])
    n_left = len(CFG.STATION_INDICES) - 1 - k
    over = max(-_f(raw, "sched_dep_remaining"), 0.0) + 0.0 if raw.get("sched_dep_remaining") not in (None, "") else 0.0
    return "\n".join([
        "# 今の状況（自列車）",
        f"- 時間帯: {'日中' if st['day'] else 'ラッシュ時'}（ダイヤの運転間隔 {pi:.0f} 秒）",
        f"- 駅: {st['station_name']}（羽前成田から{k + 1}駅目。終点の四季の郷まであと{n_left}駅）に停車中",
        f"- 停車してから {_f(raw, 'dwell_elapsed'):.0f} 秒。最低停車時間は過ぎていて、ダイヤの発車時刻"
        + (f"を {over:.0f} 秒過ぎている（今すぐ発車できる）" if over >= 0.5 else "になっている（今すぐ発車できる）"),
        "- 先行列車には塞がれていない（今発車しても駅間で止められない）。自列車への指令は出ていない",
        f"- 自列車の遅れ: {_f(raw, 'total_delay'):.0f} 秒",
    ])


def _where_short(CFG, MS, d):
    return X2._where(CFG, MS, d)


def _obs_lines(st, est, CFG, MS):
    """①後続の突発的な遅延の観測（と前の駅の発車の様子）。"""
    F = st["ctx"]["follower"]
    nm = F["name"]
    lines = []
    h = st.get("hist") or {}
    ev = (h.get("events") or {}).get(nm) or {}
    if est["where"] == "dwell":
        j = est["j"]
        sj = X1.station_name(CFG, j)
        if est["kind"] == "dispatch":
            lines.append(f"- 列車{nm} は{sj}で、指令（{F.get('dispatch_here')}）の対応のため停車中（停車してから {est['dw_el']:.0f} 秒）。"
                         f"指令の対応がいつ終わるかは分からない。後続が公開している発車の目安は今から約 {est['rem'] - 1.0:.0f} 秒後"
                         "（指令の種類ごとの目安で、実際はこれより早いことも遅いこともある）。")
        elif est["kind"] in ("sudden", "holding"):
            lines.append(f"- 列車{nm} は{sj}に停車中で、標準の停車（30秒）とダイヤの発車時刻を {est['over']:.0f} 秒過ぎても止まっている"
                         f"（停車してから {est['dw_el']:.0f} 秒・指令は出ていない）＝停車の延びを観測している。")
            if est["kind"] == "holding":
                lines.append(f"  列車{nm} の後ろの間隔が開いている（列車{nm} の前後の間隔の偏り {est['F_dev']:+.0f} 秒。負＝後ろが開いている）ので、"
                             f"規則どおり自分の前後の間隔がそろうまで留まっていると考えられる（あと約 {max(0.0, est['rem'] - 1.0):.0f} 秒で発車する見込み）。")
            else:
                lines.append(f"  列車{nm} の後ろの間隔は開いていない（偏り {est['F_dev']:+.0f} 秒）ので、突発的な遅延と考えられる。"
                             f"突発的な遅延（標準の停車に足される延び）は最大30秒なので、あと最大 {max(0.0, est['rem_hi'] - 1.0):.0f} 秒で発車する"
                             f"（目安は約 {max(0.0, est['rem'] - 1.0):.0f} 秒後）。")
        else:
            rem = max(0.0, est["rem"] - 1.0)
            lines.append(f"- 列車{nm} は{sj}に停車中（停車してから {est['dw_el']:.0f} 秒）。停車の延びは観測していない"
                         f"（標準の停車かダイヤの発車時刻まで、あと約 {rem:.0f} 秒で発車する見込み）。")
    else:
        s = est["section"]
        sj = X1.station_name(CFG, s)
        arr, dep = ev.get("arr", {}).get(str(s + 1)), ev.get("dep", {}).get(str(s + 1))
        sd = (ev.get("sched_dep") or {}).get(str(s + 1))
        if dep is not None and sd is not None:
            dd = dep - sd
            if arr is not None and s >= 1 or (arr is not None and s == 0):
                dw = dep - arr
                ext = dw - CFG.std_dwell(s)
                if ext >= 3.0 and dd >= 3.0:
                    lines.append(f"- 列車{nm} は{sj}での停車が {dw:.0f} 秒（標準より {ext:.0f} 秒長い）で、ダイヤより {dd:.0f} 秒遅れて発車した"
                                 "（指令は出ていない＝突発的な遅延を観測した）。")
                else:
                    lines.append(f"- 列車{nm} は{sj}を ダイヤより {dd:+.0f} 秒で発車した（{sj}での停車 {dw:.0f} 秒。停車の延びは観測していない）。")
            else:
                lines.append(f"- 列車{nm} は{sj}を ダイヤより {dd:+.0f} 秒で発車した。")
        lines.append(f"  今は{_where_short(CFG, MS, F)}。今の遅れ {est['delay']:+.0f} 秒。")
    return lines


def _mode_lines(st, est, CFG):
    """②列車の間隔から規則で決まる後続の運転モード。"""
    F = st["ctx"]["follower"]
    nm = F["name"]
    F2 = st["ctx"].get("follower2")
    nm2 = (F2 or {}).get("name", "?")
    back = (f"列車{nm} の後ろ（列車{nm2}）との間隔: 列車{nm} の前後の間隔の偏り {est['F_dev']:+.0f} 秒"
            "（全列車がダイヤどおりのとき0。正＝後ろが詰まっている・負＝後ろが開いている）") if est["has_back"] else f"列車{nm} の後ろに列車はいない"
    rule = "規則: 遅れていれば、前後の到着間隔がそろうところ（遅れ − 偏り÷2。後ろに列車がいなければ定刻）まで取り戻し、取り戻す遅れが10秒未満なら通常運転"
    if est["where"] == "dwell":
        lead = f"- 列車{nm} が発車したあと: 発車のときの遅れは約 {est['delay_dep']:.0f} 秒の見込み。{back}。"
    else:
        lead = f"- 列車{nm} の今の遅れ {est['delay']:+.0f} 秒。{back}。"
    m = est["mode"]
    if m == "delay_recovery":
        body = (f"→ 規則では遅れ約 {est['target']:.0f} 秒のところまで取り戻す（約 {est['need']:.0f} 秒）。"
                f"この駅までに取り戻せるのは区間の余裕から最大約 {est['rec_max']:.0f} 秒なので、"
                f"**遅延回復運転**（遅れを取り戻すため制限速度の近くまで出す運転）で約 {est['rec']:.0f} 秒早く着く見込み。")
    elif m == "spacing":
        body = (f"→ 列車{nm} は前（自列車）との間隔が詰まり後ろが開いているので、**速度を落として走っている**（間隔調整）。"
                f"走りながら遅らせられるのは1区間で最大30秒程度なので、ダイヤどおりの速さより約 {est['slow']:.0f} 秒遅く着く見込み。")
    elif m == "anti_mid_stop":
        body = (f"→ 列車{nm} は前の列車（自列車）に近づきすぎないよう速度を抑えて走っている（**駅間停車防止**）。"
                "自列車が発車するまでは駅の手前で待つことになる。")
    else:
        if est.get("need", 0.0) >= 0.5 and (est.get("delay", est.get("delay_dep", 0.0)) >= 10.0):
            body = f"→ 取り戻す遅れが10秒未満（目標の遅れ約 {est['target']:.0f} 秒）なので、**通常運転**（ダイヤどおりの速さ。遅れは取り戻さない）。"
        elif est.get("delay", est.get("delay_dep", 0.0)) >= 10.0:
            body = (f"→ 列車{nm} の後ろとの間隔が開いていて、取り戻すと後ろがさらに開く（目標の遅れ約 {est['target']:.0f} 秒が今の遅れ以上）ので、"
                    "**通常運転**（ダイヤどおりの速さ。遅れは取り戻さない）。")
        else:
            body = "→ 遅れが無い（小さい）ので、**通常運転**（ダイヤどおりの速さ）。"
    return [lead, f"  {rule}。", "  " + body]


def _estimate_block(st, est, margins, table=False):
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    c = st["ctx"]
    L, F, F2 = c["leader"], c["follower"], c.get("follower2")
    here = st["station_name"]
    H = _f(st["raw"], "planned_interval", _f(st["raw"], "standard_headway"))
    ld = leader_dep_here(st)
    now = float(st["T"]) + 1.0
    lines = ["# 前後の列車の様子と、後続列車の到着見込み（算出済み。CBTC と運行の記録で分かる量と、各列車が従う運転の規則から求めた概算）"]
    lines.append("## 先行列車")
    if L is None:
        lines.append("- いない")
    else:
        nmL = f"列車{L['name']}" if L.get("kind") == "life" else "ダイヤどおりに走る列車"
        lines.append(f"- {nmL}: この駅（{here}）を今から {now - ld:.0f} 秒前に発車した。今は{X2._where(CFG, MS, L)}。遅れ {L['delay']:+.0f} 秒。"
                     if ld is not None else f"- {nmL}: {X2._where(CFG, MS, L)}。遅れ {L['delay']:+.0f} 秒。")
    lines.append(f"## 後続列車（列車{F['name']}）の様子（突発的な遅延の観測）")
    lines += _obs_lines(st, est, CFG, MS)
    lines.append(f"## 後続列車の運転モードの見込み（列車の間隔から規則で決まる）")
    lines += _mode_lines(st, est, CFG)
    lines.append(f"## 後続列車がこの駅（{here}）に着く・発車する見込み")
    std_arr = est["std_arr"]
    diff = est["arr"] - std_arr
    if est["where"] == "dwell":
        base_txt = "後続が今公開している発車の見込みで出て、ダイヤどおりの速さで走れば"
    else:
        base_txt = "ダイヤどおりの速さで走れば"
    parts = []
    if est["where"] == "dwell" and est.get("kind") in ("sudden", "holding"):
        ext = est["rem"] - est["pub"]
        if ext >= 1.0:
            parts.append(f"{'停車の延び' if est['kind'] == 'sudden' else '間隔をそろえて留まる分'}で約 {ext:.0f} 秒遅れ")
    if est.get("rec", 0.0) >= 1.0:
        parts.append(f"遅延回復運転で約 {est['rec']:.0f} 秒早まり")
    if est.get("slow", 0.0) >= 1.0:
        parts.append(f"速度を落として走るので約 {est['slow']:.0f} 秒遅れ")
    lines.append(f"- 着く: 今から約 {est['arr']:.0f} 秒後（"
                 + ("、".join(parts) + f"、差し引き約 {abs(diff):.0f} 秒{'早い' if diff < 0 else '遅い'}見込み。" if parts and abs(diff) >= 1.0 else "")
                 + f"{base_txt}約 {std_arr:.0f} 秒後）")
    lines.append(f"- 発車: 標準の停車30秒をして、今から約 {est['dep']:.0f} 秒後（ダイヤの発車時刻〔今から約 {est['sched_arr'] + 30:.0f} 秒後〕より前には発車しない）")
    lines.append(f"- 自列車が今から約 {max(0.0, est['arr'] - ENTER_AFTER_S):.0f} 秒より長く留まると、後続は駅の手前で止まって待つことになる"
                 "（自列車が発車してから約15秒で、すぐ後ろの後続が駅に入れる）")
    i0 = intervals(st, est, 0.0)
    lines.append("## 今の前後の間隔（この駅を発車する時刻で数えた時間の間隔）")
    if i0["a"] is not None:
        lines.append(f"- 今すぐ発車すると: 先行との間隔 約 {i0['a']:.0f} 秒・後続との間隔 約 {i0['b']:.0f} 秒（ダイヤどおりならどちらも {H:.0f} 秒）")
        lines.append(f"- 先行がこの駅を発車してから、後続がこの駅を発車する見込みまで: 約 {i0['a'] + i0['b']:.0f} 秒（ダイヤどおりなら {2 * H:.0f} 秒）")
        lines.append("- 自列車が1秒留まるごとに、先行との間隔は1秒広がり、後続との間隔は1秒縮む")
    lines.append(f"## 2本後ろの列車（後続の運転モードを決める列車）")
    if F2 is None:
        lines.append("- いない")
    else:
        nm2 = f"列車{F2['name']}" if F2.get("kind") == "life" else "ダイヤどおりに走る列車"
        lines.append(f"- {nm2}: {X2._where(CFG, MS, F2)}。遅れ {F2['delay']:+.0f} 秒。")
    lines.append("（見込みは概算。後続が実際にどう走るかで数秒〜十数秒ずれる。指令の対応で止まっている列車の発車は分からない）")
    if table:
        lines += ["", "# あと何秒留まるかごとの見込み（上の到着見込みから算出）",
                  "| あと留まる秒 | 先行との間隔 | 後続との間隔 | 間隔の差（後続との − 先行との） | 発車時の自列車の遅れ | 後続が駅の手前で待つ秒 | この駅の乗客の平均待ち時間 |",
                  "|---|---|---|---|---|---|---|"]
        for h in TABLE_H:
            r = intervals(st, est, float(h))
            if r["a"] is None:
                continue
            lines.append(f"| {h} | {r['a']:.0f} 秒 | {r['b']:.0f} 秒 | {r['diff']:+.0f} 秒 | {r['delay']:.0f} 秒 | {r['bwait']:.0f} 秒 | {r['w']:.0f} 秒 |")
        lines.append("（間隔はこの駅を発車する時刻で数えた。乗客の平均待ち時間は、この駅で先行の発車から自列車の発車までに来た乗客と、"
                     "自列車の発車から後続の発車までに来た乗客の平均で、前後2つの間隔 a・b から (a²＋b²)÷(2(a＋b)) で求めた。"
                     "留まると自列車に乗っている乗客と、この先の駅で自列車を待つ乗客の時間は延びる（表には入っていない）。表に無い秒数を選んでもよい）")
    return "\n".join(lines)


def _answer3(st):
    return """# 答え方
次の JSON だけを出力すること。
{"spacing_needed": "<この駅で間隔調整（留まって前後の間隔をそろえる）をすべきか。「要る」か「要らない」>",
 "hold_more_s": <あと何秒この駅に留まるのがよいか。0以上の整数。間隔調整が要らない（今すぐ発車する）なら 0>,
 "front_after_s": <その秒数だけ留まって発車したときの、先行との間隔の見込み［秒］>,
 "back_after_s": <その秒数だけ留まって発車したときの、後続との間隔の見込み［秒］>,
 "reason": "<判断の理由。日本語で2〜4文。どの見込みを重んじたか>"}"""


def build_prompt3(st, cond, margins):
    CFG = _mods()[0]
    est = follower_estimate(st, margins)
    parts = [HEAD, X1.POLICY, _situation3(st, CFG), _estimate_block(st, est, margins, table=(cond == "Q2")), _answer3(st)]
    return "\n\n".join(parts)


def _parse3(text):
    t = text.strip().replace("```json", "").replace("```", "")
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        t = m.group(0)
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        d = json.loads(re.sub(r",(\s*[}\]])", r"\1", t))
    v = str(d.get("spacing_needed", "")).strip().strip("「」")
    if v not in ("要る", "要らない"):
        raise ValueError(f"spacing_needed が 要る・要らない でない: {v}")
    h = int(round(float(d["hold_more_s"])))
    if h < 0:
        raise ValueError("hold_more_s が負")
    out = {"spacing_needed": v, "hold_more_s": h}
    for k in ("front_after_s", "back_after_s"):
        try:
            out[k] = float(d.get(k))
        except Exception:
            out[k] = None
    out["reason"] = str(d.get("reason", ""))
    return out


def run(a):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import evaluate_csv_with_llm_ymulti as R
    os.makedirs(OUT_DIR, exist_ok=True)
    states, margins = load_states()
    by_id = {st["state_id"]: st for st in states}
    if a.show:
        cond, sid = a.show.split("|")
        print(build_prompt3(by_id[sid], cond, margins))
        return 0
    res_path = os.path.join(OUT_DIR, "results.jsonl")
    done = X2._load_done(res_path)
    ok_ids = [st["state_id"] for st in states if follower_estimate(st, margins).get("ok") and leader_dep_here(st) is not None]
    jobs = [(cond, sid) for sid in ok_ids for cond in CONDS if f"{cond}|{sid}" not in done]
    if not jobs:
        print("残りなし", flush=True)
        return 0
    paused = X2.pause_queue() if not a.no_pause else False
    stop_file = os.path.join(OUT_DIR, "stop")
    try:
        print(f"{time.strftime('%H:%M:%S')} 始める: 残り {len(jobs)} 問（{'・'.join(CONDS)}。並列 {a.workers}・モデル {R.MODEL}）", flush=True)
        lock = threading.Lock()
        n_ok = [0]

        def one(job):
            cond, sid = job
            if os.path.exists(stop_file):
                return
            key = f"{cond}|{sid}"
            t0 = time.time()
            out = {"key": key, "cond": cond, "state_id": sid}
            last = ""
            for att in range(3):
                try:
                    out.update(_parse3(R._call_once(build_prompt3(by_id[sid], cond, margins))))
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
                print(f"  [{n_ok[0]:3d}/{len(jobs)}] {key} " + (f"誤り {last}" if last else
                      f"{out['spacing_needed']}・あと{out['hold_more_s']}秒・前{out['front_after_s']}・後{out['back_after_s']}")
                      + f"（{out['sec']}秒）", flush=True)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, jobs))
    finally:
        if paused:
            X2.resume_queue()
    left = [j for j in jobs if f"{j[0]}|{j[1]}" not in X2._load_done(res_path)]
    print(f"{time.strftime('%H:%M:%S')} 終わり（残り {len(left)} 問）", flush=True)
    return 0


# =============================================================================
# 3. 正解（truth）: 新しい状態を h 秒留めて走らせ直す（その2 の状態はその2 の正解を使う）
# =============================================================================
def truth(a):
    from concurrent.futures import ProcessPoolExecutor
    stops = json.load(open(os.path.join(IN_DIR, "stops.json"), encoding="utf-8"))
    states, margins = load_states()
    new_ids = [st["state_id"] for st in states if st.get("src") == "exp3"]
    path = os.path.join(IN_DIR, "truth.jsonl")
    have = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            have.add((d["sid"], int(d["h"])))
    hist = {st["state_id"]: st["hist"] for st in states if st.get("hist")}
    tasks = []
    for sid in new_ids:
        s = stops[sid]
        for h in HGRID:
            if (sid, h) in have:
                continue
            if h == 0 and sid in hist:          # h=0 は履歴の走らせ直しと同じ
                continue
            tasks.append({"sid": sid, "h": h, "scen": s["scen"], "train": s["train"], "station": s["station"], "T0": s["T0"],
                          "capture": False, "raw0": s["raw0"], "dw_el0": s["dw_el0"]})
    print(f"{time.strftime('%H:%M:%S')} 正解を作る: {len(tasks)} 本（並列 {a.workers}）", flush=True)
    t1 = time.time()
    with ProcessPoolExecutor(a.workers) as ex, open(path, "a", encoding="utf-8") as fh:
        for k, r in enumerate(ex.map(_force_ev, tasks, chunksize=1), 1):
            fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
            fh.flush()
            if k % 24 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}（{time.time() - t1:.0f}秒）", flush=True)
    print(f"{time.strftime('%H:%M:%S')} 終わり", flush=True)


def load_truth3(states):
    """状態ごとに h → 結果（その2 の状態はその2 の truth.jsonl、新しい状態は truth.jsonl と hist の h=0）。"""
    grid = defaultdict(dict)
    for line in open(os.path.join(X2.IN_DIR, "truth.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        grid[d["sid"]][int(d["h"])] = d
    p = os.path.join(IN_DIR, "truth.jsonl")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            grid[d["sid"]][int(d["h"])] = d
    for st in states:
        if st.get("src") == "exp3" and st.get("hist"):
            grid[st["state_id"]][0] = st["hist"]
    return grid


# =============================================================================
# 4. まとめる（analyze）
# =============================================================================
def write_list():
    """状態の一覧（見込みつき）を書く。"""
    import pandas as pd
    states, margins = load_states()
    rows = []
    for st in states:
        est = follower_estimate(st, margins)
        F = st["ctx"]["follower"] or {}
        rh, eh = est_holds(st, est) if est.get("ok") and leader_dep_here(st) is not None else (None, None)
        i0 = intervals(st, est, 0.0) if est.get("ok") and leader_dep_here(st) is not None else {}
        rows.append({"状態": st["state_id"], "元": st.get("src"), "日中": st["day"], "種類": st["cls"], "ep": st["ep"], "列車": st["train"],
                     "駅": st["station_name"], "自の遅れ": round(_f(st["raw"], "total_delay")),
                     "後続": ("停車" if F.get("dw") else "走行") + f"・{F.get('reason') or F.get('mode')}",
                     "後続の延び": F.get("over") if F.get("dw") else None, "見込みの種類": est.get("kind"), "後続のモードの見込み": est.get("mode"),
                     "後続の着_標準": est.get("std_arr"), "後続の着_見込み": est.get("arr"), "後続の発_見込み": est.get("dep"),
                     "先行との間隔_今": i0.get("a"), "後続との間隔_今": i0.get("b"), "規則の秒": st["rule"]["hold_run"],
                     "規則＋見込みの秒": rh, "均等化の秒": eh})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(IN_DIR, "状態の一覧.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(df.round(1).to_string(index=False), flush=True)


def _status_ja(st, est):
    F = st["ctx"]["follower"] or {}
    if st["cls"] == "D":
        return "突発的な遅延で停車中"
    if st["cls"] == "E":
        return "突発的な遅延のあと走行中"
    if F.get("dw"):
        if F.get("reason") == "dispatch":
            return "指令で停車中"
        if float(F.get("over") or 0.0) >= 0.5:
            return "停車を延ばしている（間隔調整）"
        return "ふつう"
    if est.get("mode") == "delay_recovery":
        return "遅延回復で走行中"
    return "ふつう"


def analyze(a):
    CFG, rf, RR, E, MSC, MS, Actions = _mods()
    import numpy as np
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    states, margins = load_states()
    stops = json.load(open(os.path.join(IN_DIR, "stops.json"), encoding="utf-8"))
    G = load_truth3(states)
    res = X2._load_done(os.path.join(OUT_DIR, "results.jsonl"))
    old = X2._load_done(os.path.join(X2.OUT_DIR, "results.jsonl"))
    os.makedirs(OUT_DIR, exist_ok=True)
    resim_path = os.path.join(OUT_DIR, "resim.jsonl")
    have = {}
    for pth in (os.path.join(X2.OUT_DIR, "resim.jsonl"), resim_path):
        if os.path.exists(pth):
            for line in open(pth, encoding="utf-8"):
                d = json.loads(line)
                have[(d["sid"], int(d["h"]))] = d

    def hcap(h):
        return int(min(max(int(round(float(h))), 0), HOLD_CAP_S))

    use = []
    for st in states:
        sid = st["state_id"]
        est = follower_estimate(st, margins)
        if not est.get("ok") or leader_dep_here(st) is None or not all(h in G[sid] for h in HGRID):
            continue
        use.append((st, est))
    need = set()
    for st, est in use:
        sid = st["state_id"]
        rh, eh = est_holds(st, est)
        hs = [st["rule"]["hold_run"], rh, eh] + [res[f"{c}|{sid}"]["hold_more_s"] for c in CONDS if f"{c}|{sid}" in res]
        hs += [old[f"{c}|{sid}"]["hold_more_s"] for c in OLD_CONDS if f"{c}|{sid}" in old]
        for h in hs:
            if h is None:
                continue
            h = hcap(h)
            if h not in G[sid] and (sid, h) not in have:
                need.add((sid, h))
    if need:
        print(f"{time.strftime('%H:%M:%S')} 走らせ直す {len(need)} 本", flush=True)
        tasks = [{"sid": sid, "h": h, "scen": stops[sid]["scen"], "train": stops[sid]["train"], "station": stops[sid]["station"],
                  "T0": stops[sid]["T0"]} for sid, h in sorted(need)]
        with ProcessPoolExecutor(a.workers) as ex, open(resim_path, "a", encoding="utf-8") as fh:
            for r in ex.map(_force_ev, tasks, chunksize=1):
                have[(r["sid"], int(r["h"]))] = r
                fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")

    def outcome(sid, h):
        h = hcap(h)
        return G[sid].get(h) or have.get((sid, h))

    rows = []
    for st, est in use:
        sid = st["state_id"]
        g = G[sid]
        Js = {h: g[h]["J"] for h in HGRID}
        hb = min(Js, key=lambda h: (Js[h], h))
        Ws = {h: g[h]["W"] for h in HGRID}
        hbw = min(Ws, key=lambda h: (Ws[h], h))
        rh, eh = est_holds(st, est)
        i0 = intervals(st, est, 0.0)
        F = st["ctx"]["follower"] or {}
        # 後続の実際の着（h=0 の走らせ直し）と見込み
        h0 = st.get("hist") or {}
        nx = h0.get("next") or {}
        act = None if nx.get("f_arr_here") is None else float(nx["f_arr_here"]) - (float(st["T"]) + 1.0)
        f_nm = (h0.get("names") or {}).get("follower")
        fdep_act = (((h0.get("events") or {}).get(f_nm) or {}).get("dep") or {}).get(str(int(st["station"]) + 1)) if f_nm else None
        fdep_act = None if fdep_act is None else float(fdep_act) - (float(st["T"]) + 1.0)
        row = {"状態": sid, "元": st.get("src"), "日中": st["day"], "種類": st["cls"], "駅": st["station_name"], "列車": st["train"], "ep": st["ep"],
               "後続の様子": _status_ja(st, est), "見込みの種類": est.get("kind"), "後続のモードの見込み": est.get("mode"),
               "自の遅れ": _f(st["raw"], "total_delay"), "後続の遅れ": F.get("delay"),
               "後続の着_実際": act, "後続の着_標準": est["std_arr"], "後続の着_見込み": est["arr"],
               "後続の発_実際": fdep_act, "後続の発_見込み": est["dep"],
               "先行との間隔_今": i0["a"], "後続との間隔_今_見込み": i0["b"],
               "後続との間隔_今_実際": None if fdep_act is None else fdep_act,
               "最良の秒": hb, "最良の秒_W": hbw, "規則の秒": st["rule"]["hold_run"], "規則＋見込みの秒": rh, "均等化の秒": eh,
               "J_最良": g[hb]["J"], "W_最良": g[hb]["W"], "遅れ_最良": g[hb]["delay_sum"],
               # W の最良（W が最小の秒）での W・J（W で比べるときはこちら）
               "W_W最良": g[hbw]["W"], "J_W最良": g[hbw]["J"]}
        for h in HGRID:
            row[f"J_h{h}"], row[f"W_h{h}"], row[f"遅れ_h{h}"] = g[h]["J"], g[h]["W"], g[h]["delay_sum"]
            # J の内訳（駅での待ち・乗車時間。乗客1人あたり）
            row[f"J待_h{h}"], row[f"J乗_h{h}"] = g[h].get("Jw", np.nan), g[h].get("Jride", np.nan)
        meths = {"すぐ発車": 0, "規則": st["rule"]["hold_run"], "規則＋見込み": rh, "均等化": eh}
        for nm, h in meths.items():
            o = outcome(sid, h) if h is not None else None
            row[f"J_{nm}"] = o["J"] if o else np.nan
            row[f"W_{nm}"] = o["W"] if o else np.nan
            row[f"遅れ_{nm}"] = o["delay_sum"] if o else np.nan
        for c in CONDS + OLD_CONDS:
            r = (res if c in CONDS else old).get(f"{c}|{sid}")
            if not r:
                continue
            o = outcome(sid, r["hold_more_s"])
            row.update({f"{c}_秒": r["hold_more_s"], f"{c}_理由": r["reason"],
                        f"J_{c}": o["J"] if o else np.nan, f"W_{c}": o["W"] if o else np.nan, f"遅れ_{c}": o["delay_sum"] if o else np.nan})
            if c in CONDS:
                row[f"{c}_要る"] = r["spacing_needed"]
                ia = intervals(st, est, float(r["hold_more_s"]))
                row[f"{c}_前_答え"], row[f"{c}_後_答え"] = r.get("front_after_s"), r.get("back_after_s")
                row[f"{c}_前_見込み"], row[f"{c}_後_見込み"] = ia["a"], ia["b"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df["区分"] = df.apply(lambda r: ("日中" if r["日中"] else "ラッシュ") + "・" + r["後続の様子"], axis=1)
    df.to_csv(os.path.join(OUT_DIR, "まとめ_状態ごと.csv"), index=False, encoding="utf-8-sig")
    rep = report(df)
    open(os.path.join(OUT_DIR, "まとめ.md"), "w", encoding="utf-8").write(rep)
    print(rep, flush=True)
    figures(df)
    return 0


METHODS = ["最良", "規則", "すぐ発車", "規則＋見込み", "均等化", "Q1", "Q2"]


def _hold_col(m):
    return {"最良": "最良の秒", "規則": "規則の秒", "すぐ発車": None, "規則＋見込み": "規則＋見込みの秒", "均等化": "均等化の秒"}.get(m, f"{m}_秒")


def report(df):
    import numpy as np
    import pandas as pd
    md = X2._md
    L = []
    n = len(df)
    n_new = int((df["元"] == "exp3").sum())
    L.append(f"# 停車時間の判断を LLM に任せる試し その3: 後続の到着見込みを渡すと間隔調整を判断できるか（{time.strftime('%Y-%m-%d %H:%M')}）\n")
    L.append(f"状態 {n}（その2 の {n - n_new}・新しく集めた後続の突発的な遅延の {n_new}）。LLM は gpt-oss-120b・各1回。\n")
    # 1. 見込みの当たり具合
    L.append("## 1. 後続の到着見込みの当たり具合（今すぐ発車したときの後続の実際の着と比べた誤差の絶対値の平均［秒］）\n")
    d = df.dropna(subset=["後続の着_実際"]).copy()
    d["誤差_標準"] = (d["後続の着_実際"] - d["後続の着_標準"]).abs()
    d["誤差_見込み"] = (d["後続の着_実際"] - d["後続の着_見込み"]).abs()
    t = d.groupby("後続の様子").agg(状態=("状態", "count"), 標準どおりの前提=("誤差_標準", "mean"), モードからの見込み=("誤差_見込み", "mean")).round(1)
    t.loc["（指令で停車中を除く）"] = [int((d["後続の様子"] != "指令で停車中").sum()),
                                d.loc[d["後続の様子"] != "指令で停車中", "誤差_標準"].mean().round(1),
                                d.loc[d["後続の様子"] != "指令で停車中", "誤差_見込み"].mean().round(1)]
    L.append(md(t, index=True) + "\n")
    L.append("標準どおりの前提＝その2 の見込みの表と同じ（後続は今公開している発車の見込みで出て、ダイヤどおりの速さで走る）。"
             "モードからの見込み＝今回 LLM に渡した概算（突発的な遅延の観測・間隔から規則で決まる運転モード）。\n")
    # 2. 留まる秒
    L.append("## 2. 留まる秒（平均・中央値）\n")
    rows = []
    for grp, sub in [("全体", df)] + list(df.groupby("区分")):
        r = {"区分": grp, "状態": len(sub)}
        for m in METHODS + list(OLD_CONDS):
            col = _hold_col(m)
            if m == "すぐ発車":
                continue
            if col in sub and sub[col].notna().any():
                r[m] = f"{sub[col].mean():.0f}（{sub[col].median():.0f}）"
        rows.append(r)
    L.append(md(pd.DataFrame(rows)) + "\n")
    # 3. 最良との差
    L.append("## 3. 走らせ直した結果（最良との差の平均。J＝乗客1人あたりの所要時間・W＝平均待ち時間・遅れ＝5本の合計。小さいほど良い）\n")
    L.append("J は J の最良（J が最小の秒）と、W は W の最良（W が最小の秒）と比べる（最良は 0・20・40・60・90・120・180秒から選ぶので、"
             "そのあいだの秒を選んだ方法は負になることがある）。遅れは J の最良の秒での遅れと比べる。\n")
    for subname, sub in [("全体", df), ("その2 の状態", df[df["元"] == "exp2"]), ("新しい状態（後続の突発的な遅延）", df[df["元"] == "exp3"]),
                         ("ラッシュ（指令を除く）", df[(~df["日中"]) & (df["後続の様子"] != "指令で停車中")]),
                         ("ラッシュの指令", df[(~df["日中"]) & (df["後続の様子"] == "指令で停車中")]),
                         ("日中（指令を除く）", df[(df["日中"]) & (df["後続の様子"] != "指令で停車中")]),
                         ("日中の指令", df[(df["日中"]) & (df["後続の様子"] == "指令で停車中")])]:
        if len(sub) == 0:
            continue
        rr = []
        for m in METHODS + list(OLD_CONDS):
            if f"J_{m}" not in sub or sub[f"J_{m}"].notna().sum() == 0:
                continue
            ok = sub[f"J_{m}"].notna()
            rr.append({"方法": m, "状態": int(ok.sum()), "J": (sub.loc[ok, f"J_{m}"] - sub.loc[ok, "J_最良"]).mean(),
                       "W": (sub.loc[ok, f"W_{m}"] - sub.loc[ok, "W_W最良"]).mean(),
                       "遅れ": (sub.loc[ok, f"遅れ_{m}"] - sub.loc[ok, "遅れ_最良"]).mean()})
        L.append(f"### {subname}（{len(sub)}状態）\n")
        L.append(md(pd.DataFrame(rr).round(2)) + "\n")
    # 3b. J の内訳（40秒留めたときの変化）
    L.append("## 3b. 40秒留めたときの J の内訳の変化（今すぐ発車と比べる・区分ごとの平均［秒］）\n")
    L.append("駅での待ち＝乗客1人あたりのホームでの待ち（間隔をそろえると減る分）、乗車時間＝乗客1人あたりの車内の時間（留めると自列車の乗客が遅れる分と、"
             "このあとの走りの変化）。\n")
    rr = []
    for grp, sub in df.groupby("区分"):
        dw = (sub["J待_h40"] - sub["J待_h0"]).mean()
        dr = (sub["J乗_h40"] - sub["J乗_h0"]).mean()
        rr.append({"区分": grp, "状態": len(sub), "駅での待ち": dw, "乗車時間": dr, "J": dw + dr,
                   "W（参考）": (sub["W_h40"] - sub["W_h0"]).mean()})
    L.append(md(pd.DataFrame(rr).round(2)) + "\n")
    # 4. 規則との勝ち負け
    L.append("## 4. 規則（v30）と比べた良し悪し（J は 1秒以上・W は 0.5秒以上の差を数える）\n")
    rr = []
    for m in ["すぐ発車", "規則＋見込み", "均等化", "Q1", "Q2"] + list(OLD_CONDS):
        if f"J_{m}" not in df:
            continue
        ok = df[f"J_{m}"].notna() & df["J_規則"].notna()
        dj = df.loc[ok, f"J_{m}"] - df.loc[ok, "J_規則"]
        dw = df.loc[ok, f"W_{m}"] - df.loc[ok, "W_規則"]
        rr.append({"方法": m, "状態": int(ok.sum()), "J 良い": int((dj <= -1).sum()), "J 同じ": int((dj.abs() < 1).sum()), "J 悪い": int((dj >= 1).sum()),
                   "W 良い": int((dw <= -0.5).sum()), "W 同じ": int((dw.abs() < 0.5).sum()), "W 悪い": int((dw >= 0.5).sum())})
    L.append(md(pd.DataFrame(rr)) + "\n")
    # 5. 要る・要らないの判断
    L.append("## 5. 「間隔調整が要るか」の答えと、走らせ直しで留めると良くなったか\n")
    L.append("正解の「要る」＝最良の秒（J）が20秒以上。W で見た正解（W の最良の秒が20秒以上）も並べる。\n")
    rr = []
    for c in CONDS:
        if f"{c}_要る" not in df:
            continue
        sub = df[df[f"{c}_要る"].notna()]
        for crit, col in (("J", "最良の秒"), ("W", "最良の秒_W")):
            truth_need = sub[col] >= 20
            ans = sub[f"{c}_要る"] == "要る"
            rr.append({"条件": c, "正解の物差し": crit, "要る（正解）": int(truth_need.sum()),
                       "要ると答えた": int(ans.sum()), "当たり": int((ans == truth_need).sum()), "状態": len(sub),
                       "要るを当てた": int((ans & truth_need).sum()), "要らないを当てた": int((~ans & ~truth_need).sum())})
    for m, col in (("規則", "規則の秒"), ("規則＋見込み", "規則＋見込みの秒"), ("均等化", "均等化の秒")):
        for crit, tc in (("J", "最良の秒"), ("W", "最良の秒_W")):
            truth_need = df[tc] >= 20
            ans = df[col].fillna(0) >= 1
            rr.append({"条件": m, "正解の物差し": crit, "要る（正解）": int(truth_need.sum()), "要ると答えた": int(ans.sum()),
                       "当たり": int((ans == truth_need).sum()), "状態": len(df),
                       "要るを当てた": int((ans & truth_need).sum()), "要らないを当てた": int((~ans & ~truth_need).sum())})
    L.append(md(pd.DataFrame(rr)) + "\n")
    # 6. 計算の確かさ
    L.append("## 6. LLM が答えた「留まったあとの間隔」と、見込みから計算した値の差（絶対値の平均［秒］）\n")
    rr = []
    for c in CONDS:
        if f"{c}_前_答え" not in df:
            continue
        ok = df[f"{c}_前_答え"].notna()
        rr.append({"条件": c, "先行との間隔": (df.loc[ok, f"{c}_前_答え"] - df.loc[ok, f"{c}_前_見込み"]).abs().mean(),
                   "後続との間隔": (df.loc[ok, f"{c}_後_答え"] - df.loc[ok, f"{c}_後_見込み"]).abs().mean(),
                   "後続との差が10秒超": int(((df.loc[ok, f"{c}_後_答え"] - df.loc[ok, f"{c}_後_見込み"]).abs() > 10).sum())})
    L.append(md(pd.DataFrame(rr).round(1)) + "\n")
    # 7. LLM の秒と均等化の秒
    L.append("## 7. LLM の秒は「見込みで前後の間隔をそろえる秒（均等化）」とどう違うか\n")
    rr = []
    for c in CONDS:
        if f"{c}_秒" not in df:
            continue
        for grp, sub in (("ラッシュ", df[~df["日中"]]), ("日中", df[df["日中"]])):
            ok = sub[f"{c}_秒"].notna()
            q, e = sub.loc[ok, f"{c}_秒"], sub.loc[ok, "均等化の秒"]
            rr.append({"条件": c, "時間帯": grp, "状態": int(ok.sum()), "均等化と3秒以内": int(((q - e).abs() <= 3).sum()),
                       "均等化より短い（4秒以上）": int((q < e - 3).sum()), "均等化より長い（4秒以上）": int((q > e + 3).sum()),
                       "均等化は留まるが LLM は0秒": int(((e >= 5) & (q == 0)).sum()), "LLM の平均": q.mean(), "均等化の平均": e.mean()})
    L.append(md(pd.DataFrame(rr).round(1)) + "\n")
    # 8. 状態ごと
    L.append("## 8. 状態ごと\n")
    cols = ["状態", "区分", "最良の秒", "最良の秒_W", "規則の秒", "規則＋見込みの秒", "均等化の秒", "Q1_秒", "Q2_秒", "P1_秒",
            "後続の着_実際", "後続の着_標準", "後続の着_見込み", "先行との間隔_今", "後続との間隔_今_見込み"]
    cols = [c for c in cols if c in df]
    L.append(md(df[cols].round(0)) + "\n")
    return "\n".join(L)


def figures(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    X2._font()
    # 図1: 見込みの誤差
    d = df.dropna(subset=["後続の着_実際"]).copy()
    d["誤差_標準"] = d["後続の着_実際"] - d["後続の着_標準"]
    d["誤差_見込み"] = d["後続の着_実際"] - d["後続の着_見込み"]
    order = ["遅延回復で走行中", "突発的な遅延で停車中", "突発的な遅延のあと走行中", "停車を延ばしている（間隔調整）", "ふつう", "指令で停車中"]
    order = [o for o in order if (d["後続の様子"] == o).any()]
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    for i, o in enumerate(order):
        s = d[d["後続の様子"] == o]
        ax.scatter(np.full(len(s), i - 0.13), s["誤差_標準"], s=22, color="#9aa5b1", label="標準どおりの前提（その2 の表）" if i == 0 else None, zorder=3)
        ax.scatter(np.full(len(s), i + 0.13), s["誤差_見込み"], s=22, color="#d9822b", label="モードからの見込み（今回）" if i == 0 else None, zorder=3)
    ax.axhline(0, color="#444", lw=0.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{o}\n（{int((d['後続の様子'] == o).sum())}）" for o in order], fontsize=8.5)
    ax.set_ylabel("後続の実際の着 − 見込み［秒］（正＝実際は遅い）")
    ax.set_title("図1 後続がこの駅に着く時刻の見込みの誤差（今すぐ発車して走らせ直したときの実際の着と比べる）", fontsize=11)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.grid(axis="y", color="#ddd", lw=0.6)
    lim = max(60, np.nanpercentile(np.abs(np.r_[d["誤差_標準"], d["誤差_見込み"]]), 95) * 1.15)
    ax.set_ylim(-lim, lim)
    for i, o in enumerate(order):
        s = d[d["後続の様子"] == o]
        for col, dx in (("誤差_標準", -0.13), ("誤差_見込み", 0.13)):
            out = s[col][s[col].abs() > lim]
            for k, v in enumerate(out):
                # 枠の外の値は枠の端に点を置き、その横に値を書く（点と重ねない）
                ax.scatter([i + dx], [np.sign(v) * lim * 0.97], s=22, marker="^" if v > 0 else "v",
                           color="#9aa5b1" if col == "誤差_標準" else "#d9822b", zorder=4)
                ax.annotate(f"{v:+.0f}", (i + dx + 0.04, np.sign(v) * lim * (0.97 - 0.07 * k)), fontsize=7, ha="left", va="center", color="#666")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図1_後続の到着見込みの誤差.png"))
    plt.close(fig)
    # 図2: 最良との差（J・W）
    meths = [m for m in METHODS[1:] + list(OLD_CONDS) if f"J_{m}" in df]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    for ax, (met, best, lab) in zip(axes, (("J", "J_最良", "乗客1人あたりの所要時間 J・J が最小の秒と比べる"),
                                           ("W", "W_W最良", "乗客の平均待ち時間 W・W が最小の秒と比べる"))):
        vals, ns = [], []
        for m in meths:
            ok = df[f"{met}_{m}"].notna()
            vals.append((df.loc[ok, f"{met}_{m}"] - df.loc[ok, best]).mean())
            ns.append(int(ok.sum()))
        colors = ["#5b6b7d" if m in ("規則", "すぐ発車") else ("#2f7f6f" if m in ("規則＋見込み", "均等化") else
                                                          ("#d9822b" if m in CONDS else "#b8b0d8")) for m in meths]
        y = np.arange(len(meths))
        ax.barh(y, vals, color=colors, height=0.62)
        span = max(vals) - min(0.0, min(vals))
        for yi, v, nn in zip(y, vals, ns):
            ax.text(max(v, 0.0) + 0.02 * span, yi, f"{v:.2f}（{nn}）", va="center", fontsize=8.5)
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(meths)
        ax.invert_yaxis()
        ax.set_xlabel(f"最良との差の平均［秒］（{lab}・小さいほど良い）", fontsize=8.5)
        ax.grid(axis="x", color="#ddd", lw=0.6)
        ax.set_xlim(min(0.0, min(vals)) - 0.05 * span, max(vals) + 0.3 * span)
    fig.suptitle("図2 走らせ直した結果の最良との差（灰＝規則・すぐ発車・緑＝見込みを使う決まった規則・橙＝LLM〔今回〕・紫＝LLM〔その2・41状態だけ〕）", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "図2_所要時間と待ち時間の最良との差.png"))
    plt.close(fig)
    # 図3: 状態ごとの留まる秒（最良・規則・規則＋見込み・Q1・Q2）
    dd = df.sort_values(["元", "区分", "状態"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(14, 5.4), dpi=150)
    x = np.arange(len(dd))
    ax.scatter(x, dd["最良の秒"], marker="s", s=46, facecolors="none", edgecolors="#222", label="最良（J）", zorder=4)
    ax.scatter(x - 0.18, dd["規則の秒"], s=16, color="#5b6b7d", label="規則（v30）", zorder=3)
    ax.scatter(x, dd["規則＋見込みの秒"], s=16, color="#2f7f6f", marker="^", label="規則＋見込み", zorder=3)
    if "Q1_秒" in dd:
        ax.scatter(x + 0.12, dd["Q1_秒"], s=18, color="#e8a35a", label="Q1（LLM・見込みだけ）", zorder=3)
    if "Q2_秒" in dd:
        ax.scatter(x + 0.24, dd["Q2_秒"], s=18, color="#b5541c", marker="D", label="Q2（LLM・見込み＋表）", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(dd["状態"], rotation=90, fontsize=7)
    ax.set_ylabel("あと留まる秒")
    ax.set_ylim(-8, 252)
    # 区分の名前は短くし、狭い区分は高さを互い違いにして重ならないようにする
    short = {"ふつう": "ふつう", "停車を延ばしている（間隔調整）": "間隔調整で\n停車", "指令で停車中": "指令",
             "遅延回復で走行中": "遅延回復\nで走行", "突発的な遅延で停車中": "突発的な遅延\nで停車", "突発的な遅延のあと走行中": "突発的な遅延\nのあと走行"}
    prev, k0, gi = None, 0, 0
    for i, g in enumerate(list(dd["区分"]) + [None]):
        if g != prev:
            if prev is not None:
                tz, st_ = prev.split("・", 1)
                lab = ("R " if tz == "ラッシュ" else "日 ") + short.get(st_, st_)
                yv = (240, 221, 202)[gi % 3]     # 隣どうしの区分の見出しが重ならないよう3段に分ける
                gi += 1
                ax.text((k0 + i - 1) / 2.0, yv, lab, fontsize=6.8, ha="center", va="center", color="#444")
            if i < len(dd):
                ax.axvline(i - 0.5, color="#ccc", lw=0.7)
            prev, k0 = g, i
    ax.grid(axis="y", color="#eee", lw=0.6)
    ax.set_title("図3 状態ごとの留まる秒（四角＝走らせ直しで J が最小の秒。上の見出しの R＝ラッシュ・日＝日中、後続の様子）", fontsize=11)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.savefig(os.path.join(OUT_DIR, "図3_状態ごとの留まる秒.png"))
    plt.close(fig)
    # 図4: LLM の秒と均等化の秒・最良の秒
    if "Q1_秒" in df and "Q2_秒" in df:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=150)
        for ax, (col, lab) in zip(axes, (("均等化の秒", "見込みで前後の間隔をそろえる秒（均等化）"), ("最良の秒", "走らせ直しで J が最小の秒（最良）"))):
            for c, mk, colr in (("Q1", "o", "#e8a35a"), ("Q2", "D", "#b5541c")):
                for day, fc in ((False, colr), (True, "white")):
                    sub = df[df["日中"] == day]
                    ax.scatter(sub[col], sub[f"{c}_秒"], marker=mk, s=26, facecolors=fc, edgecolors=colr,
                               label=f"{c}・{'日中' if day else 'ラッシュ'}", zorder=3)
            m = max(10, np.nanmax(np.r_[df[col], df["Q1_秒"], df["Q2_秒"]]) * 1.05)
            ax.plot([0, m], [0, m], color="#888", lw=0.8, ls="--")
            ax.set_xlim(-5, m)
            ax.set_ylim(-5, m)
            ax.set_xlabel(lab + "［秒］")
            ax.set_ylabel("LLM が選んだ秒")
            ax.grid(color="#eee", lw=0.6)
            ax.legend(fontsize=8, frameon=False, loc="upper left")
        fig.suptitle("図4 LLM が選んだ留まる秒（左: 均等化の秒と比べる・右: 最良の秒と比べる。破線の上＝長く留まった）", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "図4_LLMの秒と均等化・最良.png"))
        plt.close(fig)
    # 図5: 留めた秒と J の内訳（駅での待ち・乗車時間）の変化
    if "J待_h0" in df:
        groups = [("ラッシュ（指令を除く）", (~df["日中"]) & (df["後続の様子"] != "指令で停車中")),
                  ("ラッシュの指令", (~df["日中"]) & (df["後続の様子"] == "指令で停車中")),
                  ("日中（指令を除く）", (df["日中"]) & (df["後続の様子"] != "指令で停車中")),
                  ("日中の指令", (df["日中"]) & (df["後続の様子"] == "指令で停車中"))]
        hs = list(HGRID)
        fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), dpi=150, sharey=True)
        for ax, (nm, msk) in zip(axes, groups):
            sub = df[msk]
            dw = [(sub[f"J待_h{h}"] - sub["J待_h0"]).mean() for h in hs]
            dr = [(sub[f"J乗_h{h}"] - sub["J乗_h0"]).mean() for h in hs]
            dj = [a + b for a, b in zip(dw, dr)]
            ax.plot(hs, dw, color="#2f7f6f", lw=2, marker="o", ms=4, label="駅での待ち")
            ax.plot(hs, dr, color="#d9822b", lw=2, marker="s", ms=4, label="乗車時間")
            ax.plot(hs, dj, color="#333", lw=2, ls="--", marker="D", ms=4, label="J（合計）")
            ax.axhline(0, color="#888", lw=0.8)
            ax.set_title(f"{nm}（{len(sub)}状態）", fontsize=10)
            ax.set_xlabel("留めた秒")
            ax.set_xticks([0, 60, 120, 180])
            ax.grid(color="#eee", lw=0.6)
        axes[0].set_ylabel("今すぐ発車との差［秒］（乗客1人あたり・平均）")
        axes[0].legend(fontsize=8.5, frameon=False, loc="upper left")
        fig.suptitle("図5 留めた秒と J の内訳（駅での待ち・乗車時間）の変化（今すぐ発車との差・区分ごとの平均）", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "図5_留めた秒とJの内訳.png"))
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--workers", type=int, default=24)
    m.add_argument("--seed", type=int, default=20261205)
    m.add_argument("--quick", action="store_true")
    m.add_argument("--reuse", action="store_true", help="集めた候補（candidates.pkl）を使い回す")
    t = sub.add_parser("truth")
    t.add_argument("--workers", type=int, default=24)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--no-pause", action="store_true")
    r.add_argument("--no-analyze", action="store_true")
    r.add_argument("--show", default="")
    z = sub.add_parser("analyze")
    z.add_argument("--workers", type=int, default=24)
    sub.add_parser("list")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.cmd == "make":
        return make(a)
    if a.cmd == "truth":
        return truth(a)
    if a.cmd == "run":
        return run(a)
    if a.cmd == "list":
        return write_list()
    return analyze(a)


if __name__ == "__main__":
    sys.exit(main())
