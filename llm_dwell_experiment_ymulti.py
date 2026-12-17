# -*- coding: utf-8 -*-
"""
停車時間の判断を LLM に任せる試し（2026-12-04・利用者「提案の方針で実験を行いたい。v30 の評価が終了後実行できるように準備を。
何秒とどまるのが良いかと併せて、現状の待つ、出発の評価を行う形としたい」・docs_マルチエージェント_設計.md §18.26）。

ねらい: 駅で間隔をそろえるために「どのくらい留まるか」を、数値の基準（乖離 −60秒・日中 −120秒で留まり始め・−10秒までそろえる）を渡さずに
LLM が決められるか。基準の代わりに、運用の方針（利用者の言葉）と「あと何秒留まるか」ごとの見込みの表を渡す。

同じ停車中の状態を、3通りの聞き方で評価する:
  A  停車ごとの判断（提案）: 1回の問いで「あと何秒留まるのがよいか」と、今の1秒の「待機」「発車」の評価を両方出させる。
  B  行ごとの判断（比べ）: A と同じ情報で、評価する操作を1つだけ示す（今の評価と同じく行ごと）。「あと何秒」も出させる。
     同じ状態の待機の行と発車の行で「あと何秒」が変わるか（評価する操作に合わせて理由を作るか）を見る。
  C0 今の評価（基準あり）: 今の v30 のプロンプト（prompt_ymulti.build_prompt）で、待機の行・発車の行を評価する。

状態: マルチのシミュレータ（5駅・v30・全列車 規則どおり）で、後続がいて発車してよい停車（最低停車を満たし・ダイヤの発車時刻を過ぎ・
状況①〔先行クリア残 ≦ 停止限界到達 − 30秒〕・指令で待っていない）を集め、ラッシュ／日中 × 乖離の4区分
（後ろ詰まり +30秒以上／小 ±30秒未満／中 −30秒〜しきい値／大 しきい値以下。しきい値はラッシュ60秒・日中120秒。区分は選ぶためだけに使い、
LLM には渡さない）から3停車ずつ（24停車）。各停車の最初に判断する秒（t0）と、その列車だけ30秒留めて走らせ直した t0+30 の2状態（48状態）。
LLM の問いは 48状態 × 5（A 1・B 2・C0 2）＝240回（約2.5〜3時間）。

使い方:
  cd /home/haru1/apex-train
  # 1. 状態・見込みの表・今の評価の行を作る（LLM は使わない・十数分）
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment_ymulti.py make --workers 12
  # 2. LLM に聞く（--after-v30: v30 の本評価が終わり、LLM の順番待ちが空くまで待ってから始める。順番待ちが評価中の間は止まって待つ。
  #    止めても続きから。最後に 3 のまとめも行う）
  YMULTI_ROUTE=ext5 nohup uv run python llm_dwell_experiment_ymulti.py run --after-v30 --workers 3 > 評価済ログ_Yamagata_停車時間の試し/run.log 2>&1 &
  # 3. まとめる（LLM が選んだ秒数で走らせ直して W・遅れも比べる）
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python llm_dwell_experiment_ymulti.py analyze --workers 12
  # 止めるとき: touch 評価済ログ_Yamagata_停車時間の試し/stop（今の問いが終わったら止まる）
"""
import argparse
import contextlib
import csv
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
IN_DIR = os.path.join(ROOT, "評価用csv_Yamagata_停車時間の試し")
OUT_DIR = os.path.join(ROOT, "評価済ログ_Yamagata_停車時間の試し")
QUEUE_DIR = os.path.join(ROOT, "llm_queue")
V30_JOB = "20261204120500_yamagata_v30_本評価.json"
HOLDS = [0, 10, 20, 30, 45, 60, 90, 120, 180]     # 見込みの表の「あと留まる秒」
LATER_S = 30                                      # 2つ目の状態は t0 から何秒留めたところか
PER_CELL = 3                                      # ラッシュ／日中 × 乖離の区分ごとの停車の数
BINS = ["後ろ詰まり", "小", "中", "大"]
HOLD_CAP_S = 300                                  # 走らせ直すときに留める秒の上限


# =============================================================================
# 共通
# =============================================================================
def _quiet_import():
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import config_ymulti as CFG
        import reward_features_ymulti as rf
        import rule_reward_ymulti as RR
        import eval_ma_ymulti as E
        import ma_scenarios_ymulti as MSC
        import multi_train_sim_ymulti as MS
        from actions import Actions
    return CFG, rf, RR, E, MSC, MS, Actions


def _f(raw, k, d=0.0):
    v = raw.get(k, d)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return d
    return d if v != v else v


def station_name(CFG, k):
    return CFG.STATION_NAMES_JA[CFG.STATION_INDICES[int(k)]]


def eligible(raw, rf, RR, CFG):
    """後続がいて発車してよい停車中の状態か（最低停車を満たし・ダイヤの発車時刻を過ぎ・状況①・指令で待っていない）。"""
    if _f(raw, "is_dwelling") < 0.5 or _f(raw, "dwell_elapsed") < _f(raw, "dwell_min", CFG.DWELL_MIN):
        return False
    if "後続列車なし" in str(raw.get("backward_info", "")):
        return False
    if rf.before_sched_dep(raw) or RR.dispatch_hold_waiting(raw):
        return False
    return _f(raw, "forward_clear_remaining_time") <= _f(raw, "time_to_stop_limit") - 30.0


def dev_bin(dev, day):
    th = 120.0 if day else 60.0
    if dev >= 30.0:
        return "後ろ詰まり"
    if dev > -30.0:
        return "小"
    if dev > -th:
        return "中"
    return "大"


def outcome_table(raw):
    """「あと h 秒留まる」ごとの見込み（前後の列車は今の走り方を続けると仮定した一次の見込み）。"""
    hf, hb, dev = _f(raw, "headway_forward"), _f(raw, "headway_backward"), _f(raw, "headway_deviation")
    delay, b2e = _f(raw, "total_delay"), _f(raw, "backward_time_to_ego", 1e9)
    rows = []
    for h in HOLDS:
        a, b = hf + h, max(0.0, hb - h)
        w = (a * a + b * b) / (2.0 * (a + b)) if (a + b) > 0 else 0.0
        rows.append({"h": h, "front": a, "back": b, "dev": dev + 2.0 * h, "delay": delay + h,
                     "bwait": max(0.0, h - b2e), "w": w})
    return rows


def rule_hold_linear(raw, rf, RR):
    """規則（v30）が今の状態で留まるなら、乖離が −10秒を上回るまでの秒（一次の見込み）。発車なら0。"""
    th = rf.spacing_hold_threshold(raw)
    dev = _f(raw, "headway_deviation")
    hold = (th is not None and dev <= -th) or RR.hold_even_case(raw)
    if not hold:
        return 0
    import config_ymulti as CFG
    return int(math.ceil(max(0.0, (-CFG.SPACING_HOLD_END_S - dev) / 2.0)))


# =============================================================================
# 1. 状態を作る（make）
# =============================================================================
def _try_rows(env, B_, P_):
    snap = env.snapshot()
    mode0 = env.reward_mode
    rows = {}
    for name, a in (("待機", B_), ("発車", P_)):
        env.restore(snap)
        env.begin_step(a)
        env.advance()
        env.finish_step()
        rows[name] = dict(env.last_raw_state)
    env.restore(snap)
    env.reward_mode = mode0
    return rows


def _pool_run(task):
    """規則どおりで1本走らせ、各列車の各駅の「最初に判断する秒」の候補を返す。"""
    CFG, rf, RR, E, MSC, MS, Actions = _quiet_import()
    if "sim" not in E._W:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E._init_worker({"est": "tstd", "rule_score": False, "clear_cache": True, "hw_std": "ma"})
    E._reset_approx_caches()
    sim = E._W["sim"]
    B_, P_ = int(Actions.deceleration), int(Actions.acceleration)
    found, seen = [], set()

    class Cap:
        def __init__(self, base):
            self.base, self.name = base, base.name

        def reset(self):
            self.base.reset()

        def act(self, env, u, sim_):
            if env.is_dwelling and not getattr(u, "takeover", False) and not env.forbidden_action[P_]:
                k = int(env.dwell_station_index)
                if (u.name, k) not in seen:
                    # 判定は「待機」を1歩試した行（停車中のまま1秒進んだ状態）で行う。1歩前の生の状態は最低停車の1秒前（29秒）で、
                    # 規則どおりはその歩で発車するので、1歩前の状態では当てはまる歩が無かった（規則の評価も1歩進めた行で行う）
                    rows = _try_rows(env, B_, P_)
                    raw = rows["待機"]
                    if raw and eligible(raw, rf, RR, CFG):
                        seen.add((u.name, k))
                        found.append({"ep": task["ep"], "train": u.name, "station": k, "T0": float(sim_.T),
                                      "raw": raw, "rows": rows})
            return self.base.act(env, u, sim_)

    scen = task["scen"]
    sim.setup(scen, [Cap(E.make_driver("rule")) for _ in scen["trains"]])
    sim.run(until_tail=True)
    summ, _tr, _st = E.episode_metrics(sim, scen, "rule")
    units = {u.name: u for u in sim.units if isinstance(u, MS.LifeUnit)}
    for c in found:
        dep = units[c["train"]].event("dep", c["station"] + 1, sim.T)
        c["rule_dep_T"] = None if dep is None else float(dep)
        c["rule_W"], c["rule_delay_sum"] = float(summ["W_mean"]), float(summ["delay_sum"])
    return found


class ForceHold:
    """1本の列車を、ある駅で T_from から T_until まで留める（T_until で発車させるかは depart）。ほかの秒は規則どおり。"""

    def __init__(self, base, station, T_from, T_until, depart, capture_T=(), B_=2, P_=1):
        self.base, self.name = base, base.name
        self.station, self.T_from, self.T_until, self.depart = int(station), float(T_from), float(T_until), bool(depart)
        self.capture_T = list(capture_T)
        self.B_, self.P_ = B_, P_
        self.captured = {}

    def reset(self):
        self.base.reset()

    def act(self, env, u, sim_):
        T = float(sim_.T)
        if env.is_dwelling and int(env.dwell_station_index) == self.station and T >= self.T_from - 0.5:
            for tc in self.capture_T:
                if abs(T - tc) < 0.5 and tc not in self.captured:
                    rows = _try_rows(env, self.B_, self.P_)
                    self.captured[tc] = {"raw": rows["待機"], "rows": rows, "dep_ok": not env.forbidden_action[self.P_]}
            if T < self.T_until - 0.5:
                return self.B_
            if self.depart and not env.forbidden_action[self.P_]:
                return self.P_
        return self.base.act(env, u, sim_)


def _force_run(task):
    """選んだ停車の列車だけ留めて走らせ直す（状態の取り出し・LLM の選んだ秒数での結果）。"""
    CFG, rf, RR, E, MSC, MS, Actions = _quiet_import()
    if "sim" not in E._W:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E._init_worker({"est": "tstd", "rule_score": False, "clear_cache": True, "hw_std": "ma"})
    E._reset_approx_caches()
    sim = E._W["sim"]
    B_, P_ = int(Actions.deceleration), int(Actions.acceleration)
    scen = task["scen"]
    drivers, target = [], None
    for tr in scen["trains"]:
        d = E.make_driver("rule")
        if tr["name"] == task["train"]:
            d = target = ForceHold(d, task["station"], task["T0"], task["T_until"], task["depart"],
                                   capture_T=task.get("capture_T", ()), B_=B_, P_=P_)
        drivers.append(d)
    sim.setup(scen, drivers)
    sim.run(until_tail=True)
    summ, trains, _st = E.episode_metrics(sim, scen, "rule")
    u = [x for x in sim.units if isinstance(x, MS.LifeUnit) and x.name == task["train"]][0]
    dep = u.event("dep", task["station"] + 1, sim.T)
    return {"key": task["key"], "W": float(summ["W_mean"]), "delay_sum": float(summ["delay_sum"]),
            "dep_T": None if dep is None else float(dep), "captured": target.captured if target else {}}


def make(a):
    CFG, rf, RR, E, MSC, MS, Actions = _quiet_import()
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    assert CFG.ROUTE == "ext5" and CFG.DAYTIME_HEADWAY_S > 0
    rng = random.Random(a.seed)
    cases = {c["name"]: c for c in MSC.ma_cases()}
    scens = []
    for nm in ("M5_02", "M5_05", "M5_07", "M5_09", "M5_10", "M5_12", "M5_14", "M5_15", "M5_16", "M5_24", "M5_26", "M5_28",
               "M5_31", "M5_33", "M5_34"):
        scens.append((nm, cases[nm]))
    scens += [(f"R{k:02d}", MSC.sample_train_episode_ext5(rng)) for k in range(a.rush)]
    scens += [(f"D{k:02d}", MSC.sample_daytime_episode_ext5(rng)) for k in range(a.day)]
    tasks = [{"ep": nm, "scen": dict(s, name=nm)} for nm, s in scens]
    t0 = time.time()
    found = []
    print(f"走らせる {len(tasks)} 本（規則どおり v30）", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, f in enumerate(ex.map(_pool_run, tasks, chunksize=1), 1):
            found += f
            if k % 10 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
    scen_by_ep = {t["ep"]: t["scen"] for t in tasks}
    for c in found:
        c["day"] = bool(rf.is_daytime(c["raw"]))
        c["dev"] = _f(c["raw"], "headway_deviation")
        c["bin"] = dev_bin(c["dev"], c["day"])
    df = pd.DataFrame([{k: v for k, v in c.items() if k not in ("raw", "rows")} for c in found])
    print("候補（日中 × 区分）:\n" + df.groupby(["day", "bin"]).size().unstack(fill_value=0).to_string(), flush=True)
    # 区分ごとに選ぶ（駅とエピソードがばらけるよう、駅 × エピソードの組を順に）
    picks = []
    for day in (False, True):
        for b in BINS:
            cand = [i for i, c in enumerate(found) if c["day"] == day and c["bin"] == b]
            rng.shuffle(cand)
            cand.sort(key=lambda i: sum(1 for j in picks if found[j]["station"] == found[i]["station"]))
            used_ep = set()
            for i in cand:
                if len([j for j in picks if found[j]["day"] == day and found[j]["bin"] == b]) >= PER_CELL:
                    break
                if found[i]["ep"] in used_ep:
                    continue
                used_ep.add(found[i]["ep"])
                picks.append(i)
            short = PER_CELL - len([j for j in picks if found[j]["day"] == day and found[j]["bin"] == b])
            for i in cand:
                if short <= 0:
                    break
                if i not in picks:
                    picks.append(i)
                    short -= 1
    print(f"選んだ停車 {len(picks)}（区分ごと {PER_CELL}）", flush=True)
    # t0 から LATER_S 秒留めて走らせ直し、t0 の状態がもとの走りと同じかと、t0+30 の状態を取る
    ftasks = []
    for n, i in enumerate(picks):
        c = found[i]
        ftasks.append({"key": f"S{n:02d}", "scen": scen_by_ep[c["ep"]], "train": c["train"], "station": c["station"],
                       "T0": c["T0"], "T_until": c["T0"] + LATER_S + 1, "depart": True,
                       "capture_T": (c["T0"], c["T0"] + LATER_S)})
    with ProcessPoolExecutor(a.workers) as ex:
        fres = {r["key"]: r for r in ex.map(_force_run, ftasks, chunksize=1)}
    os.makedirs(IN_DIR, exist_ok=True)
    states, crow = [], []
    cols = list(rf.RAW_COLS) + ["cov_stratum", "state_id", "op"]
    for n, i in enumerate(picks):
        c = found[i]
        sid = f"S{n:02d}"
        fr = fres[sid]
        cap0, cap1 = fr["captured"].get(c["T0"]), fr["captured"].get(c["T0"] + LATER_S)
        same = cap0 is not None and all(abs(_f(cap0["raw"], k) - _f(c["raw"], k)) < 1e-6
                                        for k in ("time", "position", "headway_deviation", "headway_backward", "total_delay"))
        for lab, cap, extra in (("t0", {"raw": c["raw"], "rows": c["rows"]}, 0), ("t0+30", cap1, LATER_S)):
            if cap is None or not cap.get("raw"):
                continue
            raw = cap["raw"]
            st = {"state_id": f"{sid}_{lab}", "stop_id": sid, "t_label": lab, "ep": c["ep"], "train": c["train"],
                  "station": c["station"], "station_name": station_name(CFG, c["station"]), "T": c["T0"] + extra,
                  "day": c["day"], "bin": c["bin"], "dev0": c["dev"], "same_as_rule_run": bool(same),
                  "raw": {k: raw.get(k) for k in list(rf.RAW_COLS) + ["planned_interval"]},
                  "table": outcome_table(raw),
                  "rule": {"hold": float(RR.evaluate(dict(cap["rows"]["待機"]))), "depart": float(RR.evaluate(dict(cap["rows"]["発車"]))),
                           "hold_linear": rule_hold_linear(raw, rf, RR)},
                  "rule_run": {"dep_T": c["rule_dep_T"], "hold_from_t0": (None if c["rule_dep_T"] is None else c["rule_dep_T"] - c["T0"]),
                               "W": c["rule_W"], "delay_sum": c["rule_delay_sum"]}}
            states.append(st)
            for op in ("待機", "発車"):
                r = dict(cap["rows"][op])
                r["cov_stratum"] = f"停車時間の試し|{'日中' if c['day'] else 'ラッシュ'}|{c['bin']}|{lab}"
                r["state_id"], r["op"] = st["state_id"], op
                r["run_id"] = f"dwellexp__{st['state_id']}__{op}"
                crow.append(r)
    with open(os.path.join(IN_DIR, "states.jsonl"), "w", encoding="utf-8") as fh:
        for st in states:
            fh.write(json.dumps(st, ensure_ascii=False, default=float) + "\n")
    with open(os.path.join(IN_DIR, "c0_rows.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in crow:
            wr.writerow({k: r.get(k, "") for k in cols})
    stops = {f"S{n:02d}": {"ep": found[i]["ep"], "scen": scen_by_ep[found[i]["ep"]], "train": found[i]["train"],
                           "station": found[i]["station"], "T0": found[i]["T0"]} for n, i in enumerate(picks)}
    json.dump(stops, open(os.path.join(IN_DIR, "stops.json"), "w", encoding="utf-8"), ensure_ascii=False, default=float)
    sdf = pd.DataFrame([{"state": s["state_id"], "日中": s["day"], "区分": s["bin"], "駅": s["station_name"], "乖離": round(_f(s["raw"], "headway_deviation")),
                         "規則の好み": "待機" if s["rule"]["hold"] > s["rule"]["depart"] else "発車", "規則の留まる秒": s["rule"]["hold_linear"],
                         "規則の走りで留まった秒": s["rule_run"]["hold_from_t0"], "走らせ直しで同じ": s["same_as_rule_run"]} for s in states])
    print(sdf.to_string(index=False), flush=True)
    print(f"\n状態 {len(states)}・今の評価の行 {len(crow)} → {IN_DIR}（{time.time() - t0:.0f}秒）", flush=True)


# =============================================================================
# 2. LLM に聞く（run）
# =============================================================================
POLICY = """# 運用の方針（この路線を運用する人の考え）
- 列車が一定の間隔で来ることは、乗客にとって定時性と同じくらい大切である。
- ラッシュ時（運転間隔が約2分の時間帯）: いずれかの列車に遅れなどが生じたら、前後の到着間隔をなるべく一定に保つことを優先する
  （運転間隔が広がりすぎないことが望ましい）。遅れている列車より前を走る列車も、駅で間隔を調整して列車の間隔が一定になるようにする。
- 日中（運転間隔が約5分の時間帯）: 前後の列車は在線しているが、間隔が広いので互いに干渉しない。数十秒程度の遅れは、走行中に遅れを
  取り戻せば間隔も元に戻るので、駅での間隔調整は要らない。3分程度の遅れや指令交信のあとは、遅れの取り戻しだけでは間隔が戻らなかったり、
  駅で待つ乗客が増えたりするので、駅での間隔調整が要る場合がある。
- 駅に留まるほど自列車は遅れ、乗っている乗客の時間も延びる。後続がすぐ後ろまで来ているのに留まると、後続を駅の手前で止めてしまう。
"""


def _situation(st, CFG):
    raw = st["raw"]
    day = st["day"]
    pi = _f(raw, "planned_interval", _f(raw, "standard_headway"))
    k = int(st["station"])
    n_left = len(CFG.STATION_INDICES) - 1 - k
    over = -_f(raw, "sched_dep_remaining") if raw.get("sched_dep_remaining") not in (None, "") else 0.0
    over = max(over, 0.0) + 0.0                     # −0 を 0 にする
    lines = [
        "# 今の状況",
        f"- 時間帯: {'日中' if day else 'ラッシュ時'}（ダイヤの運転間隔 {pi:.0f} 秒）",
        f"- 駅: {st['station_name']}（羽前成田から{k + 1}駅目。終点の四季の郷まであと{n_left}駅）に停車中",
        f"- 停車してから {(_f(raw, 'dwell_elapsed')):.0f} 秒。最低停車時間は過ぎていて、ダイヤの発車時刻"
        + (f"を {over:.0f} 秒過ぎている（今すぐ発車できる）" if over >= 0.5 else "になっている（今すぐ発車できる）"),
        "- 先行列車には塞がれていない（今発車しても駅間で止められない）。指令は出ていない",
        f"- 自列車の遅れ: {_f(raw, 'total_delay'):.0f} 秒",
        f"- 先行列車との間隔: {_f(raw, 'headway_forward'):.0f} 秒（時間に換算）。先行列車の遅れ: {_f(raw, 'forward_train_delay'):.0f} 秒",
        f"- 後続列車との間隔: {_f(raw, 'headway_backward'):.0f} 秒（時間に換算）。後続列車の遅れ: {_f(raw, 'backward_train_delay'):.0f} 秒。"
        f"後続が自列車のすぐ後ろ（停止限界）に着くまで約 {_f(raw, 'backward_time_to_ego'):.0f} 秒",
        f"- 前後の間隔の偏り（全列車がダイヤどおりのときを0とした、先行との間隔 − 後続との間隔）: {_f(raw, 'headway_deviation'):+.0f} 秒"
        "（負＝前が詰まり後ろが開いている・正＝後ろが詰まっている）",
    ]
    return "\n".join(lines)


def _table(st):
    lines = ["# あと何秒留まるかごとの見込み（算出済み。前後の列車は今の走り方を続けると仮定した見込み）",
             "| あと留まる秒 | 発車時の先行との間隔 | 発車時の後続との間隔 | 前後の間隔の偏り | 発車時の自列車の遅れ | 後続が駅の手前で止まって待つ秒 | この駅の乗客の平均待ち時間 |",
             "|---|---|---|---|---|---|---|"]
    for r in st["table"]:
        lines.append(f"| {r['h']} | {r['front']:.0f} 秒 | {r['back']:.0f} 秒 | {r['dev']:+.0f} 秒 | {r['delay']:.0f} 秒 | {r['bwait']:.0f} 秒 | {r['w']:.0f} 秒 |")
    lines.append("（留まる1秒ごとに、先行との間隔は1秒広がり、後続との間隔は1秒縮むので、偏りは約2秒ずつ正の側へ動く。乗客の平均待ち時間は、"
                 "この駅で先行の発車から自列車の発車までに来た乗客と、自列車の発車から後続の発車までに来た乗客の平均で、前後2つの間隔 a・b から "
                 "(a²＋b²)÷(2(a＋b)) で求めた。表に無い秒数を選んでもよい）")
    return "\n".join(lines)


HEAD = ("あなたは鉄道の運転士・運転整理の専門家です。山形鉄道（羽前成田→白兎→蚕桑→鮎貝→四季の郷の5駅）を、複数の列車が続いて走っています。"
        "ある列車が駅に停車していて、今すぐ発車できる状態です。この列車が「あと何秒この駅に留まるのがよいか」を判断してください。"
        "数値の基準は与えないので、運用の方針と見込みの表から判断してください。")


def prompt_a(st, CFG):
    return "\n\n".join([HEAD, POLICY, _situation(st, CFG), _table(st), """# 答え方
今の1秒の操作には「待機（このまま留まる）」と「発車」の2つがある。次の JSON だけを出力すること。
{"hold_more_s": <あと何秒この駅に留まるのがよいか。0以上の整数。今すぐ発車するのがよければ 0>,
 "reward_hold": <今の1秒「待機」の評価 0.0〜1.0>,
 "reward_depart": <今の1秒「発車」の評価 0.0〜1.0>,
 "reason": "<判断の理由。日本語で2〜3文。見込みの表のどの値を重んじたか>"}
評価の付け方: 今の1秒で正しい方の操作を 0.85〜0.9、誤った方を 0.0〜0.4 にする。どちらでもよい（差が小さい）なら両方 0.5 前後でよい。
hold_more_s が 0 より大きいなら待機を発車より高く、0 なら発車を待機より高くすること。"""])


def prompt_b(st, CFG, op):
    return "\n\n".join([HEAD, POLICY, _situation(st, CFG), _table(st), f"""# 評価する操作
今の1秒の操作: **{'待機（このまま留まる）' if op == '待機' else '発車'}**

# 答え方
次の JSON だけを出力すること。
{{"hold_more_s": <あと何秒この駅に留まるのがよいか。0以上の整数。今すぐ発車するのがよければ 0>,
 "reward": <この操作の評価 0.0〜1.0>,
 "reason": "<判断の理由。日本語で2〜3文。見込みの表のどの値を重んじたか>"}}
評価の付け方: この操作が今の1秒で正しければ 0.85〜0.9、誤りなら 0.0〜0.4、どちらとも言えなければ 0.5 前後。"""])


def _parse(text, keys):
    t = text.strip().replace("```json", "").replace("```", "")
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        t = m.group(0)
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        d = json.loads(re.sub(r",(\s*[}\]])", r"\1", t))
    for k in keys:
        if k not in d:
            raise ValueError(f"{k} が無い")
    out = {"hold_more_s": int(round(float(d["hold_more_s"]))), "reason": str(d.get("reason", ""))}
    if out["hold_more_s"] < 0:
        raise ValueError("hold_more_s が負")
    for k in keys:
        if k.startswith("reward"):
            v = float(d[k])
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{k} が範囲外: {v}")
            out[k] = v
    return out


def _queue_busy():
    try:
        s = json.load(open(os.path.join(QUEUE_DIR, "status.json"), encoding="utf-8"))
        return str(s.get("状態", "")).startswith("評価中")
    except Exception:
        return False


def _v30_done():
    """v30 の本評価が終わったか（順番待ちから done/ か failed/ へ移った）。"""
    return not os.path.exists(os.path.join(QUEUE_DIR, V30_JOB)) and (
        os.path.exists(os.path.join(QUEUE_DIR, "done", V30_JOB)) or os.path.exists(os.path.join(QUEUE_DIR, "failed", V30_JOB)))


def _stop_requested():
    return os.path.exists(os.path.join(OUT_DIR, "stop"))


def _load_done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                d = json.loads(line)
                done[d["key"]] = d
            except Exception:
                pass
    return done


def run(a):
    CFG, rf, RR, E, MSC, MS, Actions = _quiet_import()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import evaluate_csv_with_llm_ymulti as R
        import prompt_ymulti as PY
    assert PY.PROMPT_VERSION == "v30", PY.PROMPT_VERSION
    os.makedirs(OUT_DIR, exist_ok=True)
    states = [json.loads(l) for l in open(os.path.join(IN_DIR, "states.jsonl"), encoding="utf-8")]
    with open(os.path.join(IN_DIR, "c0_rows.csv"), encoding="utf-8-sig") as fh:
        c0rows = {(r["state_id"], r["op"]): r for r in csv.DictReader(fh)}
    res_path = os.path.join(OUT_DIR, "results.jsonl")
    done = _load_done(res_path)
    if a.after_v30:
        print(f"{time.strftime('%H:%M:%S')} v30 の本評価が終わり、LLM の順番待ちが空くのを待つ", flush=True)
        while not (_v30_done() and not _queue_busy()):
            if _stop_requested():
                print("止める（stop）", flush=True)
                return 0
            time.sleep(60)
    jobs = []
    for st in states:
        jobs.append(("A", st["state_id"], None))
        for op in ("待機", "発車"):
            jobs.append(("B", st["state_id"], op))
        for op in ("待機", "発車"):
            jobs.append(("C0", st["state_id"], op))
    jobs = [j for j in jobs if f"{j[0]}|{j[1]}|{j[2]}" not in done]
    by_id = {st["state_id"]: st for st in states}
    print(f"{time.strftime('%H:%M:%S')} 始める: 残り {len(jobs)} 問（A・B・C0。並列 {a.workers}・モデル {R.MODEL}）", flush=True)
    lock = threading.Lock()
    n_ok = [0]

    def one(job):
        cond, sid, op = job
        key = f"{cond}|{sid}|{op}"
        while _queue_busy():                        # 順番待ちの評価と重ねない
            if _stop_requested():
                return
            time.sleep(60)
        if _stop_requested():
            return
        st = by_id[sid]
        t0 = time.time()
        out = {"key": key, "cond": cond, "state_id": sid, "op": op}
        last = ""
        for att in range(3):
            try:
                if cond == "C0":
                    mode, rw, reason, checks, err, _p = R.evaluate_row(dict(c0rows[(sid, op)]))
                    if err:
                        raise ValueError(err)
                    out.update({"reward": float(rw), "mode": mode, "reason": reason})
                elif cond == "A":
                    txt = R._call_once(prompt_a(st, CFG))
                    out.update(_parse(txt, ["hold_more_s", "reward_hold", "reward_depart"]))
                else:
                    txt = R._call_once(prompt_b(st, CFG, op))
                    out.update(_parse(txt, ["hold_more_s", "reward"]))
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
                  (f"あと{out.get('hold_more_s')}秒・待機{out.get('reward_hold')}・発車{out.get('reward_depart')}" if cond == "A" else
                   f"reward={out.get('reward')}" + (f"・あと{out.get('hold_more_s')}秒" if cond == "B" else ""))) + f"（{out['sec']}秒）", flush=True)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    left = [j for j in jobs if f"{j[0]}|{j[1]}|{j[2]}" not in _load_done(res_path)]
    print(f"{time.strftime('%H:%M:%S')} 終わり（残り {len(left)} 問）", flush=True)
    if not left and not a.no_analyze:
        analyze(argparse.Namespace(workers=a.analyze_workers))
    return 0


# =============================================================================
# 3. まとめる（analyze）
# =============================================================================
def analyze(a):
    CFG, rf, RR, E, MSC, MS, Actions = _quiet_import()
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    states = [json.loads(l) for l in open(os.path.join(IN_DIR, "states.jsonl"), encoding="utf-8")]
    stops = json.load(open(os.path.join(IN_DIR, "stops.json"), encoding="utf-8"))
    res = _load_done(os.path.join(OUT_DIR, "results.jsonl"))
    rows = []
    for st in states:
        sid = st["state_id"]
        A = res.get(f"A|{sid}|None", {})
        Bh, Bd = res.get(f"B|{sid}|待機", {}), res.get(f"B|{sid}|発車", {})
        Ch, Cd = res.get(f"C0|{sid}|待機", {}), res.get(f"C0|{sid}|発車", {})
        rule_pref = "待機" if st["rule"]["hold"] > st["rule"]["depart"] else "発車"

        def pref(h, d):
            if h is None or d is None:
                return None
            return "待機" if h > d else ("発車" if d > h else "同点")
        rows.append({
            "状態": sid, "停車": st["stop_id"], "時点": st["t_label"], "日中": st["day"], "区分": st["bin"], "駅": st["station_name"],
            "乖離": round(_f(st["raw"], "headway_deviation")), "遅れ": round(_f(st["raw"], "total_delay")),
            "規則の好み": rule_pref, "規則の留まる秒": st["rule"]["hold_linear"],
            "規則の走りで留まった秒": st["rule_run"]["hold_from_t0"] if st["t_label"] == "t0" else None,
            "A_あと秒": A.get("hold_more_s"), "A_待機": A.get("reward_hold"), "A_発車": A.get("reward_depart"),
            "A_好み": pref(A.get("reward_hold"), A.get("reward_depart")),
            "B_待機の行のあと秒": Bh.get("hold_more_s"), "B_発車の行のあと秒": Bd.get("hold_more_s"),
            "B_待機": Bh.get("reward"), "B_発車": Bd.get("reward"), "B_好み": pref(Bh.get("reward"), Bd.get("reward")),
            "C0_待機": Ch.get("reward"), "C0_発車": Cd.get("reward"), "C0_好み": pref(Ch.get("reward"), Cd.get("reward")),
            "規則_待機": st["rule"]["hold"], "規則_発車": st["rule"]["depart"],
            "A_理由": A.get("reason", ""),
        })
    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, "まとめ_状態ごと.csv"), index=False, encoding="utf-8-sig")
    rep = []

    def share(m):
        return f"{int(m.sum())}/{len(m)}（{(m.mean() if len(m) else 0):.0%}）"
    ok = df.dropna(subset=["A_あと秒"])
    rep.append(f"# 停車時間の判断を LLM に任せる試し（{time.strftime('%Y-%m-%d %H:%M')}）\n")
    rep.append(f"状態 {len(df)}（停車 {df['停車'].nunique()}）。答えが揃った状態: A {len(ok)}・B {int(df[['B_待機', 'B_発車']].notna().all(axis=1).sum())}・"
               f"C0 {int(df[['C0_待機', 'C0_発車']].notna().all(axis=1).sum())}\n")
    # 1. 好み（待機か発車か）の一致
    rep.append("## 1. 今の1秒で待機と発車のどちらを高くしたか（規則 v30 との一致）\n")
    for c in ("A", "B", "C0"):
        m = df[f"{c}_好み"].notna()
        rep.append(f"- {c}: {share(df.loc[m, f'{c}_好み'] == df.loc[m, '規則の好み'])}")
    rep.append("\n区分ごと（A・C0 の一致の割合）:\n")
    g = df.assign(A一致=(df["A_好み"] == df["規則の好み"]), C0一致=(df["C0_好み"] == df["規則の好み"])).groupby(["日中", "区分"])
    rep.append(g[["A一致", "C0一致"]].mean().round(2).to_string() + "\n")
    # 2. あと何秒
    rep.append("## 2. あと何秒留まるか（A）\n")
    t0 = ok[ok["時点"] == "t0"]
    if len(t0):
        z = t0["規則の留まる秒"] == 0
        rep.append(f"- t0 の A の秒数と規則の秒数（一次の見込み）の差の中央値 {float((t0['A_あと秒'] - t0['規則の留まる秒']).abs().median()):.0f} 秒")
        rep.append(f"- 規則が留まらない（0秒）状態で A も0秒: {share(t0.loc[z, 'A_あと秒'] == 0)}・規則が留まる状態で A も留まる: {share(t0.loc[~z, 'A_あと秒'] > 0)}")
        rep.append("\n" + t0.groupby(["日中", "区分"])[["A_あと秒", "規則の留まる秒", "規則の走りで留まった秒"]].median().round(0).to_string() + "\n")
    # 時間の整合: t0+30 の秒数 ≒ t0 の秒数 − 30
    pair = ok.pivot_table(index="停車", columns="時点", values="A_あと秒", aggfunc="first")
    if {"t0", "t0+30"} <= set(pair.columns):
        pp = pair.dropna()
        exp = (pp["t0"] - LATER_S).clip(lower=0)
        rep.append(f"- 時間の整合（30秒留めたあとの答え − (t0 の答え − 30秒)）: 中央値 {float((pp['t0+30'] - exp).median()):+.0f} 秒・"
                   f"±15秒以内 {share((pp['t0+30'] - exp).abs() <= 15)}\n")
    # A の中の整合
    if len(ok):
        cons = ((ok["A_あと秒"] > 0) & (ok["A_待機"] > ok["A_発車"])) | ((ok["A_あと秒"] == 0) & (ok["A_発車"] > ok["A_待機"]))
        rep.append(f"- A の中の整合（あと秒 > 0 なら待機が高い・0 なら発車が高い）: {share(cons)}\n")
    # 3. B: 行ごとに聞くと判断が変わるか
    bb = df.dropna(subset=["B_待機の行のあと秒", "B_発車の行のあと秒"])
    if len(bb):
        diff = (bb["B_待機の行のあと秒"] - bb["B_発車の行のあと秒"])
        both = (bb["B_待機"] >= 0.7) & (bb["B_発車"] >= 0.7)
        rep.append("## 3. 行ごとに聞いた B（同じ状態の待機の行と発車の行）\n")
        rep.append(f"- 待機の行と発車の行で「あと何秒」が同じ: {share(diff == 0)}・待機の行の方が長い: {share(diff > 0)}・差の中央値 {float(diff.abs().median()):.0f} 秒")
        rep.append(f"- 待機・発車の両方に0.7以上を付けた（操作に合わせて理由を作った疑い）: {share(both)}\n")
    # 4. C0 と規則
    cc = df.dropna(subset=["C0_待機", "C0_発車"])
    if len(cc):
        mae = float(pd.concat([(cc["C0_待機"] - cc["規則_待機"]).abs(), (cc["C0_発車"] - cc["規則_発車"]).abs()]).mean())
        rep.append(f"## 4. 今の評価（C0）と規則の差: |LLM − 規則| の平均 {mae:.3f}\n")
    # 5. A の秒数で走らせ直した結果
    tasks = []
    for _, r in t0.iterrows():
        s = stops[r["停車"]]
        h = int(min(max(int(r["A_あと秒"]), 0), HOLD_CAP_S))
        tasks.append({"key": f"{r['停車']}|A", "scen": s["scen"], "train": s["train"], "station": s["station"], "T0": s["T0"],
                      "T_until": s["T0"] + h, "depart": True})
        tasks.append({"key": f"{r['停車']}|0", "scen": s["scen"], "train": s["train"], "station": s["station"], "T0": s["T0"],
                      "T_until": s["T0"], "depart": True})
    sims = {}
    if tasks:
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(_force_run, tasks, chunksize=1):
                sims[r["key"]] = r
        out = []
        for _, r in t0.iterrows():
            st = [s for s in states if s["state_id"] == r["状態"]][0]
            sa, s0 = sims.get(f"{r['停車']}|A"), sims.get(f"{r['停車']}|0")
            out.append({"停車": r["停車"], "日中": r["日中"], "区分": r["区分"], "A_あと秒": r["A_あと秒"],
                        "規則の走りで留まった秒": r["規則の走りで留まった秒"],
                        "W_規則": st["rule_run"]["W"], "W_A": sa["W"] if sa else None, "W_すぐ発車": s0["W"] if s0 else None,
                        "遅れ_規則": st["rule_run"]["delay_sum"], "遅れ_A": sa["delay_sum"] if sa else None, "遅れ_すぐ発車": s0["delay_sum"] if s0 else None})
        so = pd.DataFrame(out)
        so.to_csv(os.path.join(OUT_DIR, "まとめ_走らせ直し.csv"), index=False, encoding="utf-8-sig")
        rep.append("## 5. A の秒数で留めて走らせ直した結果（その停車の列車だけ。ほかは規則どおり）\n")
        rep.append(f"- W（乗客の平均待ち時間）の平均: 規則 {so['W_規則'].mean():.2f}・A {so['W_A'].mean():.2f}・すぐ発車 {so['W_すぐ発車'].mean():.2f} 秒")
        rep.append(f"- 遅れの合計の平均: 規則 {so['遅れ_規則'].mean():.1f}・A {so['遅れ_A'].mean():.1f}・すぐ発車 {so['遅れ_すぐ発車'].mean():.1f} 秒\n")
        rep.append(so.groupby(["日中", "区分"])[["A_あと秒", "規則の走りで留まった秒", "W_規則", "W_A", "W_すぐ発車"]].mean().round(2).to_string() + "\n")
    text = "\n".join(rep)
    open(os.path.join(OUT_DIR, "まとめ.md"), "w", encoding="utf-8").write(text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--workers", type=int, default=12)
    m.add_argument("--rush", type=int, default=40, help="ランダムのラッシュのエピソードの数")
    m.add_argument("--day", type=int, default=30, help="ランダムの日中のエピソードの数")
    m.add_argument("--seed", type=int, default=20261204)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--after-v30", action="store_true", help="v30 の本評価が終わり、LLM の順番待ちが空くまで待ってから始める")
    r.add_argument("--no-analyze", action="store_true")
    r.add_argument("--analyze-workers", type=int, default=12)
    z = sub.add_parser("analyze")
    z.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "make":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return make(a)
    if a.cmd == "run":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return run(a)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return analyze(a)


if __name__ == "__main__":
    sys.exit(main())
