# -*- coding: utf-8 -*-
"""
複数列車の連続走行（カスケード）シミュレーション（2026-10-23・利用者の判断・設計メモ §10.54）。

1方向の路線（今は羽前成田→白兎→蚕桑）に、時刻表どおり h 秒おきに列車（便）を出す。
  ・各便は、1つ前の便が**実際に走った記録**を先行列車として見る（今の環境の「先行列車の走行表」に変換して渡す）。
    後続はルールの後続列車モデル（次の便の起点の発車の遅れは前もって分かるので、それを与える）。全便が同じ走り方を使う
  ・終着に着いた車両は、折り返しを**仮想走行**させて起点に戻す（終着の停車30秒＋戻りの標準時分＋起点での折り返しの時間）。
    戻るのが遅れたら、その車両が受け持つ次の便の発車も遅れる（遅延が路線を一周して戻ってくる）
  ・**乗客による停車の延び**（`--board-beta`）: 前の便が出てから時間が空いた駅ほど乗客が多く、停車が延びる
    （停車 = 30秒 + β×(前の便の発車から自分の到着までの間隔 − 標準のその間隔)。30秒より短くはならない）。
    これが無いと遅れは増えず、団子運転は起きない（遅れた便ほど停車が延びてさらに遅れ、次の便が追いつく）
  ・1つの便に突発的な遅延（例: 白兎の停車を+15秒）を入れ、路線全体の遅延が消えるか・団子運転になるか・
    列車間隔が標準より長くなるかを、走り方（標準運転・回復運転・ルール貪欲・DQN）ごとに比べる
  ・途中で失敗した便（駅間停車など）は、その便だけ標準運転で走り直して路線を続ける（失敗した便の数は記録する）

注意: 次の便がどう走るかは見ずに、後続はルールのモデルで近似している（後続の影響は近似）。全列車を同時に動かす
シミュレータ（マルチエージェント）の前段の評価用。時刻表の間隔は環境の標準（120秒。車間の標準票もこの値で作ってある）で使うこと。

出力: data_ymulti/line_cascade/<日時>/
  <走り方>_ダイヤ.png        全便の時刻-位置（突発的な遅延を入れた便を太線・仮想の折り返しを点線）
  列車間隔.png               便ごとの蚕桑の到着間隔・白兎の発車間隔・終着の遅れ（走り方を並べる）
  <走り方>_便ごと.csv        便ごとの発着時刻・遅れ・間隔・駅間で止まった秒・力行エネルギー
  まとめ.csv                 走り方ごとのまとめ（遅れ・間隔のばらつき・乗客の平均待ち時間など）

使い方:
  uv run python line_cascade_ymulti.py                                   # 標準運転・回復運転・ルール貪欲・DQN（最新の run）を21便
  uv run python line_cascade_ymulti.py --board-beta 0.3                  # 乗客による停車の延びあり（団子運転が起きうる）
  uv run python line_cascade_ymulti.py --policies standard dqn --dqn-run data_ymulti/<run> --dqn-cycle 22800
  uv run python line_cascade_ymulti.py --delay-s 60 --delay-trip 3        # 4便目を白兎で+60秒
  uv run python line_cascade_ymulti.py --delay-s 0                       # 突発的な遅延なし（基準）
  uv run python line_cascade_ymulti.py --turn-slack 60                   # 折り返しの余裕を60秒に（既定10秒）
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")      # DQN の推論は小さな網なので CPU で十分（学習と GPU を取り合わない）
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import io
import re
import json
import glob
import math
import time
import argparse
import datetime
import contextlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config_ymulti as CFG
import standard_policy_ymulti as SP
import runcurve_plot_ymulti as rcp
import generate_standard_curve as GSC
from actions import Actions

C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
OUT_ROOT = os.path.join("data_ymulti", "line_cascade")
TERMINAL_DWELL_S = 30.0        # 終着での停車（そのあと仮想の折り返しへ）
TURN_MIN_S = 60.0              # 起点での折り返しに最低限かかる時間（仮想）
MIN_SEP_S = 60.0               # 起点を出る間隔の下限（前の便がまだ起点の近くにいる状態で出さない）
RUNOUT_S = 900                 # 終着を出たあと、先行の走行表として走らせ続ける秒（終着を空ける）
POLICY_JA = {"standard": "標準運転", "recover": "回復運転", "rule": "ルール貪欲", "dqn": "DQN"}
POLICY_COLOR = {"standard": "#7f7f7f", "recover": "#ff7f0e", "rule": "#2ca02c", "dqn": "#2a6fdb"}


def station_ja(k):
    return CFG.STATION_NAMES_JA[CFG.STATION_INDICES[k]]


def make_env(long_obs=False):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough",
                                 long_dwell_obs=long_obs)


def safe(env, a):
    """禁止された行動を置き換える（停車中は待機、走行中は制動）。"""
    f = env.forbidden_action
    if not f[a]:
        return a
    if env.is_dwelling:
        return B_ if not f[B_] else P_
    return B_ if not f[B_] else [i for i in range(3) if not f[i]][0]


def rule_greedy(env, prefer):
    """1歩進めたあとのルール報酬が最も高い操作（同じ値なら prefer。generate_eval_csv_v10_ymulti.greedy_action と同じ）。"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
    order = ([prefer] if prefer in trial else []) + [a for a in trial if a != prefer]
    best, bv = None, -1e9
    for a in order:
        if forb[a]:
            continue
        env.restore(snap)
        env.step(a)
        v = env.last_llm_reward
        if v > bv + 1e-9:
            best, bv = a, v
    env.restore(snap)
    return best if best is not None else B_


# =============================================================================
# 走り方（全便が同じ走り方を使う）
# =============================================================================
def timetable_dwell(env):
    """今の ATO の停車: 標準停車（30秒）が済み、ダイヤの発車時刻になったら発車する（早く着いたら定刻まで待つ。間隔の調整はしない）。"""
    # 環境の時刻は「その便の起点の標準発車を0」とする時刻なので、ダイヤの発車時刻とそのまま比べられる
    e = env.dwell_elapsed + CFG.DWELL_TIME_STEP
    sched_dep = env.sched_departure[env.dwell_station_index]
    return P_ if (e >= CFG.STD_DWELL and env.t + CFG.DWELL_TIME_STEP >= sched_dep) else B_


class StandardPolicy:
    """標準運転（今の ATO に当たる基準）: v_std に沿う・制動曲線に乗ったら止まるまで制動・停車は30秒（早く着いたら定刻まで）で発車。
    遅れても取り戻さず、信号に止められたら止まる（禁止された力行・惰行は制動に置き換える）。"""
    name = "standard"

    def start(self):
        self.st = {}

    def act(self, env, state):
        if env.is_dwelling:
            self.st = {}
            return timetable_dwell(env)
        return SP.follow_action(env, self.st)


class RecoverPolicy:
    """回復運転（今の ATO に回復運転を足した基準）: 遅れが10秒以上なら遅延回復の理想（check_reward_sanity_ymulti.recover_near_limit。
    v9 の遅延回復の規則どおりに制限速度の近くまで出す）、それ以外は標準運転。停車は標準運転と同じ（間隔の調整はしない）。"""
    name = "recover"

    def start(self):
        import check_reward_sanity_ymulti as SAN
        self._f = SAN.recover_near_limit
        self.st = {}

    def act(self, env, state):
        if env.is_dwelling:
            self.st = {}
            return timetable_dwell(env)
        return self._f(env, self.st)


class RuleGreedyPolicy:
    """1歩ごとにルール報酬（プロンプトの下書き。今は v12）が最も高いノッチ。停車中も同じ（待機・発車）。"""
    name = "rule"

    def start(self):
        self.last = None

    def act(self, env, state):
        a = rule_greedy(env, B_ if env.is_dwelling else self.last)
        if not env.is_dwelling:
            self.last = a
        return a


class DQNPolicy:
    """学習済みの走行用・停車用の Q網（apex_ymulti_split）の貪欲な方策（禁止された行動は除く。Tester と同じ）。"""
    name = "dqn"

    def __init__(self, run, cycle):
        import tensorflow as tf
        from model_ymulti import QNetworkN
        cfg = os.path.join(run, "run_config.json")
        self.num_states = int(json.load(open(cfg, encoding="utf-8")).get("num_states", 59)) if os.path.exists(cfg) else 59
        self.qrun, self.qdw = QNetworkN(self.num_states, 3), QNetworkN(self.num_states, 2)
        for n in (self.qrun, self.qdw):
            n(tf.zeros((1, self.num_states)))
        self.qrun.load_weights(os.path.join(run, f"{cycle}.weights.h5"))
        self.qdw.load_weights(os.path.join(run, f"{cycle}_dwell.weights.h5"))
        self.label = f"{os.path.basename(os.path.normpath(run))} の {cycle}"

    def start(self):
        pass

    def act(self, env, state):
        x = np.asarray(state, dtype=np.float32)[None, :self.num_states]
        f = np.asarray(env.forbidden_action, dtype=bool)
        if env.is_dwelling:
            q = np.array(self.qdw(x))[0]                  # 停車用の網は [待機, 発車]
            q[f[[B_, P_]]] = -np.inf
            return [B_, P_][int(np.argmax(q))]
        q = np.array(self.qrun(x))[0]
        q[f] = -np.inf
        return int(np.argmax(q))


# =============================================================================
# 1便
# =============================================================================
def run_trip(env, policy, kw, required_dwell, max_steps=6000):
    """1便を走らせて、1歩ごとの記録と結果を返す。

    required_dwell(駅の番号, 到着の時刻[その便の時刻]) → その駅で少なくとも止まる秒（乗客の乗り降り・突発的な遅延）。
    その秒に達するまでは走り方によらず待機する（そのあとは走り方が発車を決める）。
    """
    state = env.reset(**kw)
    policy.start()
    rows, need = [], None
    for _ in range(max_steps):
        dw = env.is_dwelling
        if dw:
            if need is None:
                need = required_dwell(env.dwell_station_index, env.dwell_log[-1]["arrive_t"])
            forced = env.dwell_elapsed + CFG.DWELL_TIME_STEP < need - 1e-9
        else:
            need, forced = None, False
        a = B_ if forced else policy.act(env, state)
        a = safe(env, a)
        v0 = env.speed
        state, _r, done = env.step(a)
        raw = env.last_raw_state or {}
        rows.append({"t": env.t, "x": env.position, "v": env.speed, "v0": v0, "a": a, "dwelling": dw,
                     "forced": forced, "need": need, "section": env.section, "mode": env.current_mode,
                     "dist": float(raw.get("dist_to_next_station") or 0.0),
                     "headway_deviation": raw.get("headway_deviation"), "total_delay": raw.get("total_delay"),
                     "v_std": raw.get("v_std"), "reward": env.last_llm_reward})
        if done:
            break
    res = {"goal": bool(env.goal_reached), "failed": bool(env.failed), "reason": env.fail_reason,
           "dwell_log": [dict(d) for d in env.dwell_log]}
    return rows, res


def to_forward_table(rows, dep_t, origin_x, terminal_x):
    """便の記録を、次の便の「先行列車の走行表」（起点の発車を0とする1秒ごとの行）にする。終着に着いたら停車して走り抜ける。"""
    out = [(0, origin_x, 0.0)]
    for r in rows:
        k = int(round(r["t"] - dep_t))
        if k <= out[-1][0]:
            continue
        while out[-1][0] + 1 < k:                     # 念のため抜けた秒を埋める
            out.append((out[-1][0] + 1, out[-1][1], out[-1][2]))
        out.append((k, r["x"], r["v"]))
    k, x, v = out[-1][0], terminal_x, 0.0          # 終着: 駅位置にそろえて停車し、加速して走り抜ける（終着を空ける）
    out[-1] = (k, x, 0.0)
    for _ in range(int(TERMINAL_DWELL_S)):
        k += 1
        out.append((k, x, 0.0))
    for _ in range(RUNOUT_S):
        k += 1
        v2 = min(v + 2.0, 60.0)
        x += (v + v2) / 2.0 / 3600.0
        v = v2
        out.append((k, x, v))
    return pd.DataFrame(out, columns=["time", "position", "speed"]).assign(action="Actions.coasting")


def power_w(v_kmh):
    """その速度で力行しているときの仕事率[W]（plot_energy_delay_ymulti.power_w と同じ）。"""
    return GSC.tractive_force(v_kmh) * GSC.TRAIN_WEIGHT * GSC.GRAVITY * (v_kmh / 3.6)


def trip_events(rows, res, sched, station_names):
    """便の発着の時刻（通算＝1便目の標準発車を0）。"""
    n = len(station_names)
    ev = {}
    for d in res["dwell_log"]:
        name = str(d.get("station"))
        if name not in station_names:
            continue
        k = station_names.index(name)
        if k == 0 or k == n - 1:
            continue
        ev[f"{station_ja(k)}着"] = sched + d["arrive_t"]
        if d.get("dwell") is not None:
            ev[f"{station_ja(k)}発"] = sched + d["arrive_t"] + d["dwell"]
    if res["goal"]:
        ev[f"{station_ja(n - 1)}着"] = sched + rows[-1]["t"]
    return ev


def trip_stats(rows, stations_x):
    stop_s = sum(1 for r in rows if not r["dwelling"] and r["v"] <= 0.5 and r["dist"] > 30.0
                 and (r["x"] - stations_x[r["section"]]) * 1000.0 > 5.0)
    energy = sum(0.5 * (power_w(r["v0"]) + power_w(r["v"])) for r in rows if r["a"] == P_ and not r["dwelling"]) / 3.6e6
    # 乗客・突発的な遅延で標準停車（30秒）より延ばした秒（駅ごとに1回数える）
    extra = sum(max(0.0, r["need"] - CFG.STD_DWELL) for i, r in enumerate(rows)
                if r["dwelling"] and r["need"] is not None and (i == 0 or not rows[i - 1]["dwelling"]))
    return stop_s, energy, extra


# =============================================================================
# 路線全体
# =============================================================================
def simulate(policy, a, fleet, turn_s, tmp_dir, long_obs=False, log=print):
    env = make_env(long_obs)
    station_names = [s["name"] for s in env.stations]
    stations_x = [s["position"] for s in env.stations]
    origin_x, terminal_x = stations_x[0], stations_x[-1]
    one_way = CFG.total_scheduled_time()
    term = f"{station_ja(len(stations_x) - 1)}着"
    h = a.headway
    ready = [-1e9] * fleet
    trips, prev = [], None
    std_policy = StandardPolicy()

    def depart_time(k, prev_dep):
        lo = (prev_dep + MIN_SEP_S) if prev_dep is not None else -1e9
        return float(math.ceil(max(k * h, ready[k % fleet], lo)))

    dep = depart_time(0, None)
    for k in range(a.trips):
        sched = k * h
        kw = {"delay": dep - sched}
        if prev is not None:
            kw.update({"f_train_csv": prev["table"], "headway": sched - prev["dep"],
                       "forward_train_delay": prev["dep"] - prev["sched"]})
        next_dep = depart_time(k + 1, dep) if k + 1 < a.trips else None
        if next_dep is not None:
            kw["backward_delay"] = next_dep - (k + 1) * h       # 次の便の起点の発車の遅れ（前もって決まる）

        def required_dwell(si, arrive_t, _k=k, _sched=sched, _prev=prev):
            need = CFG.STD_DWELL
            key = f"{station_ja(si)}発"
            if a.board_beta > 0 and _prev is not None and key in _prev:
                gap = (_sched + arrive_t) - _prev[key]        # 前の便の発車から自分の到着まで
                gap0 = h - CFG.STD_DWELL                      # 標準のその間隔
                need += a.board_beta * max(0.0, gap - gap0)
            if _k == a.delay_trip and si == a.delay_station and a.delay_s > 0:
                need += a.delay_s
            return need

        rows, res = run_trip(env, policy, kw, required_dwell)
        fallback = ""
        if not res["goal"]:
            fallback = res["reason"] or "到着せず"
            rows, res = run_trip(env, std_policy, kw, required_dwell)    # 失敗した便は標準運転で走り直して路線を続ける
        if a.dump_trips:
            pd.DataFrame(rows).assign(便=k + 1, 通算の時刻=lambda d: d["t"] + sched).to_csv(
                os.path.join(os.path.dirname(tmp_dir), "便の記録", f"{POLICY_JA[policy.name]}_{k + 1:02d}便.csv"),
                index=False, encoding="utf-8-sig")
        ev = trip_events(rows, res, sched, station_names)
        stop_s, energy, forced = trip_stats(rows, stations_x)
        path = os.path.join(tmp_dir, f"{policy.name}_trip{k:02d}.csv")
        to_forward_table(rows, dep - sched, origin_x, terminal_x).to_csv(path, index=False)
        arr = ev.get(term, sched + rows[-1]["t"])
        ready[k % fleet] = arr + TERMINAL_DWELL_S + one_way + turn_s     # 仮想の折り返し（終着の停車＋戻り＋折り返し）
        rec = {"便": k, "車両": k % fleet, "sched": sched, "dep": dep, "table": path,
               "失敗して走り直し": fallback, "駅間で止まった秒": stop_s, "乗客・突発的な遅延による停車の延び[秒]": round(forced, 1),
               "力行エネルギー[kWh]": round(energy, 4), **ev,
               "rows": [(sched + r["t"], r["x"]) for r in rows],
               "折り返し": (arr + TERMINAL_DWELL_S, arr + TERMINAL_DWELL_S + one_way)}
        trips.append(rec)
        if fallback:
            log(f"    {k + 1}便目: {fallback} → 標準運転で走り直した")
        prev = rec
        if next_dep is not None:
            dep = next_dep
    return trips, stations_x


def waiting_time(intervals):
    """乗客の平均待ち時間[秒]＝Σ間隔² ÷ (2×Σ間隔)。間隔が長くなっても、ばらついても増える（平均間隔/2×(1+変動係数²)）。"""
    x = np.asarray([v for v in intervals if np.isfinite(v)], dtype=float)
    return float((x ** 2).sum() / (2.0 * x.sum())) if len(x) else float("nan")


def summarize(trips, a, label):
    sa = CFG.scheduled_arrival_times()
    n = len(CFG.STATION_INDICES)
    term = f"{station_ja(n - 1)}着"
    df = pd.DataFrame([{k: v for k, v in t.items() if k not in ("rows", "table", "折り返し")} for t in trips])
    sd = CFG.scheduled_departure_times()
    df["起点発の遅れ"] = df["dep"] - df["sched"]
    df["終着の遅れ"] = df[term] - (df["sched"] + sa[-1])
    for k in range(1, n - 1):
        col = f"{station_ja(k)}発"
        if col in df:
            df[f"{col}の遅れ"] = df[col] - (df["sched"] + sd[k])     # 負なら早発（ダイヤの発車時刻より前に発車）
    df["起点発の間隔"] = df["dep"].diff()
    for k in range(1, n):
        for kind in ("着", "発"):
            col = f"{station_ja(k)}{kind}"
            if col in df:
                df[f"{col}の間隔"] = df[col].diff()
    ok = (df["終着の遅れ"].abs() <= 5.0).to_numpy()
    # 突発的な遅延のあと、終わりまで続けて±5秒に入っている最初の便（終わりまで3便以上続いていること）
    rec_trip = next((int(df["便"][i]) for i in range(len(df) - 2) if df["便"][i] > a.delay_trip and ok[i:].all()), None)
    h_arr = df[f"{term}の間隔"].dropna()
    out = {"走り方": label, "便": len(df),
           "終着の遅れ_平均[秒]": df["終着の遅れ"].mean(),
           "終着の遅れ_最大[秒]": df["終着の遅れ"].max(),
           "終着の遅れ_最後の5便[秒]": df["終着の遅れ"].tail(5).mean(),
           "遅れが±5秒に戻った便": (rec_trip + 1) if rec_trip is not None else "戻らない",
           f"{term}の間隔_平均[秒]": h_arr.mean(),
           f"{term}の間隔_標準偏差[秒]": h_arr.std(),
           f"{term}の間隔_最大[秒]": h_arr.max(),
           f"{term}の間隔_最小[秒]": h_arr.min(),
           f"{term}の間隔が{a.headway + 30:.0f}秒超": int((h_arr > a.headway + 30).sum()),
           "乗客の平均待ち時間_起点[秒]": waiting_time(df["起点発の間隔"].dropna())}
    for k in range(1, n - 1):
        col = f"{station_ja(k)}発の間隔"
        if col in df:
            out[f"乗客の平均待ち時間_{station_ja(k)}[秒]"] = waiting_time(df[col].dropna())
        col = f"{station_ja(k)}発の遅れ"
        if col in df:
            early = df[col][df[col] < -0.5]
            out[f"{station_ja(k)}の早発の便"] = int(len(early))
            out[f"{station_ja(k)}の早発_平均[秒]"] = float(early.mean()) if len(early) else 0.0
    out.update({"駅間で止まった秒_合計": int(df["駅間で止まった秒"].sum()),
                "乗客・突発的な遅延による停車の延び_合計[秒]": float(df["乗客・突発的な遅延による停車の延び[秒]"].sum()),
                "力行エネルギー_便平均[kWh]": df["力行エネルギー[kWh]"].mean(),
                "失敗して走り直した便": int((df["失敗して走り直し"] != "").sum())})
    return df, out


# =============================================================================
# 図
# =============================================================================
def plot_diagram(trips, path, title, delay_trip, stations_x):
    rcp.setup_japanese_font()
    fig, ax = plt.subplots(figsize=(15, 6.5), dpi=130)
    cmap = plt.get_cmap("tab10")
    for t in trips:
        tt, xx = zip(*t["rows"])
        hit = t["便"] == delay_trip
        ax.plot(tt, xx, color=cmap(t["車両"] % 10), lw=2.8 if hit else 1.3, alpha=0.95 if hit else 0.85,
                ls="--" if t["失敗して走り直し"] else "-")
        t0, t1 = t["折り返し"]
        ax.plot([t0, t1], [stations_x[-1], stations_x[0]], color=cmap(t["車両"] % 10), lw=0.8, ls=":", alpha=0.35)
    x0 = min(t["rows"][0][0] for t in trips)
    for k, x in enumerate(stations_x):
        ax.axhline(x, color="0.55", lw=0.8, ls="--")
        ax.text(x0, x, f" {station_ja(k)}", va="bottom", fontsize=9, color="0.3")
    ax.set_xlabel("時刻 [秒]（1便目の標準発車を0）")
    ax.set_ylabel("位置 [km]")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_intervals(dfs, a, path):
    rcp.setup_japanese_font()
    n = len(CFG.STATION_INDICES)
    term, mid = f"{station_ja(n - 1)}着", f"{station_ja(1)}発"
    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), dpi=130, sharex=True)
    for name, (df, label) in dfs.items():
        kw = dict(marker="o", ms=3.5, lw=1.4, color=POLICY_COLOR.get(name), label=label)
        axes[0].plot(df["便"] + 1, df[f"{term}の間隔"], **kw)
        axes[1].plot(df["便"] + 1, df[f"{mid}の間隔"], **kw)
        axes[2].plot(df["便"] + 1, df["終着の遅れ"], **kw)
    from matplotlib.ticker import MaxNLocator
    for ax in axes:
        if a.delay_s > 0:
            ax.axvline(a.delay_trip + 1, color="#d62728", lw=1, ls=":")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    axes[0].axhline(a.headway, color="0.3", lw=1)
    axes[1].axhline(a.headway, color="0.3", lw=1)
    axes[2].axhline(0, color="0.3", lw=1)
    axes[0].set_ylabel(f"{term}の間隔 [秒]\n（1つ前の便から）")
    axes[1].set_ylabel(f"{mid}の間隔 [秒]")
    axes[2].set_ylabel("終着の遅れ [秒]")
    axes[2].set_xlabel("便" + ("（赤の点線＝突発的な遅延を入れた便）" if a.delay_s > 0 else ""))
    axes[0].legend(loc="upper right")
    axes[0].set_title(f"列車間隔と遅れ（時刻表の間隔 {a.headway:.0f} 秒・乗客による停車の延び β={a.board_beta:g}"
                      + (f"・{a.delay_trip + 1}便目の{station_ja(a.delay_station)}で+{a.delay_s:.0f}秒" if a.delay_s > 0 else "") + "）",
                      fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def latest_dqn(run=None):
    if run is None:
        runs = sorted(p for p in glob.glob(os.path.join(CFG.DATA_DIR, "*_split")) if glob.glob(os.path.join(p, "*_dwell.weights.h5")))
        if not runs:
            return None, None
        run = runs[-1]
    cs = sorted(int(m.group(1)) for p in glob.glob(os.path.join(run, "*_dwell.weights.h5"))
                if (m := re.match(r"(\d+)_dwell\.weights\.h5$", os.path.basename(p))))
    cs = [c for c in cs if os.path.exists(os.path.join(run, f"{c}.weights.h5"))]
    return run, (cs[-1] if cs else None)


def main():
    ap = argparse.ArgumentParser(description="複数列車の連続走行（カスケード）で、突発的な遅延のあとの列車間隔と遅れを走り方ごとに比べる")
    ap.add_argument("--policies", nargs="*", default=["standard", "recover", "rule", "dqn"],
                    choices=["standard", "recover", "rule", "dqn"])
    ap.add_argument("--dqn-run", default=None, help="DQN の run（既定は最新の *_split）")
    ap.add_argument("--dqn-cycle", type=int, default=None, help="重みのサイクル（既定はその run の最新）")
    ap.add_argument("--trips", type=int, default=21, help="便の数")
    ap.add_argument("--headway", type=float, default=CFG.STD_DEPARTURE_INTERVAL, help="時刻表の間隔[秒]（既定は環境の標準の120秒）")
    ap.add_argument("--turn-slack", type=float, default=10.0,
                    help="折り返しの余裕[秒]。車両が起点で次の発車まで待つ時間で、これを超えた遅れは次の便へ持ち越す（既定10秒）")
    ap.add_argument("--fleet", type=int, default=None, help="車両の数（既定は一周の時間÷間隔の切り上げ）")
    ap.add_argument("--board-beta", type=float, default=0.0,
                    help="乗客による停車の延び（前の便の発車から自分の到着までが標準より1秒長いごとに停車を何秒延ばすか。既定0＝延びない）")
    ap.add_argument("--delay-trip", type=int, default=2, help="突発的な遅延を入れる便（0始まり）")
    ap.add_argument("--delay-station", type=int, default=1, help="突発的な遅延を入れる駅（1=白兎）")
    ap.add_argument("--delay-s", type=float, default=15.0, help="その駅の停車を何秒延ばすか（0で突発的な遅延なし）")
    ap.add_argument("--dump-trips", action="store_true", help="便ごとの1歩ごとの記録（モード・ノッチ・乖離・遅れ・ルール報酬）を <出力先>/便の記録/ に書く")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    one_way = CFG.total_scheduled_time()
    run_part = one_way + TERMINAL_DWELL_S + one_way                    # 起点発〜終着の停車〜仮想の戻りで起点に着くまで
    fleet = a.fleet or int(math.ceil((run_part + TURN_MIN_S + a.turn_slack) / a.headway))
    # 起点での折り返しにかかる時間（これより早くは次の便に出られない）。一周＝車両の数×間隔 になるように決め、余りが余裕になる
    turn_s = fleet * a.headway - run_part - a.turn_slack
    if turn_s < TURN_MIN_S:
        raise SystemExit(f"車両 {fleet} 両では折り返しが {turn_s:.0f} 秒しか取れません（最低 {TURN_MIN_S:.0f} 秒）。--fleet を増やすか --turn-slack を減らしてください")
    out = a.out or os.path.join(OUT_ROOT, datetime.datetime.now().strftime("%Y%m%d%H%M%S"))
    tmp = os.path.join(out, "_先行の走行表")
    os.makedirs(tmp, exist_ok=True)
    if a.dump_trips:
        os.makedirs(os.path.join(out, "便の記録"), exist_ok=True)
    head = (f"便 {a.trips}・時刻表の間隔 {a.headway:.0f} 秒・車両 {fleet} 両（片道 {one_way:.0f} 秒＋終着の停車 {TERMINAL_DWELL_S:.0f} 秒＋"
            f"仮想の戻り {one_way:.0f} 秒＋起点の折り返し {turn_s:.0f} 秒＋余裕 {a.turn_slack:.0f} 秒＝一周 {fleet * a.headway:.0f} 秒）"
            f"・乗客による停車の延び β={a.board_beta:g}"
            + (f"・突発的な遅延: {a.delay_trip + 1}便目の{station_ja(a.delay_station)}で+{a.delay_s:.0f}秒" if a.delay_s > 0 else "・突発的な遅延なし"))
    print(head)
    lines = [head]

    def log(s):
        print(s)
        lines.append(s)

    dfs, sums = {}, []
    for name in a.policies:
        if name == "standard":
            pol = StandardPolicy()
        elif name == "recover":
            pol = RecoverPolicy()
        elif name == "rule":
            pol = RuleGreedyPolicy()
        else:
            run, cyc = latest_dqn(a.dqn_run)
            if a.dqn_cycle is not None:
                cyc = a.dqn_cycle
            if run is None or cyc is None:
                log("  DQN の重みが見つからないので飛ばします")
                continue
            pol = DQNPolicy(run, cyc)
            log(f"  DQN: {pol.label}（観測 {pol.num_states} 次元）")
        t0 = time.time()
        trips, stations_x = simulate(pol, a, fleet, turn_s, tmp, long_obs=getattr(pol, "num_states", 59) > 59, log=log)
        label = POLICY_JA[name]
        df, s = summarize(trips, a, label)
        dfs[name] = (df, label)
        sums.append(s)
        plot_diagram(trips, os.path.join(out, f"{label}_ダイヤ.png"),
                     f"{label}: {a.trips}便・間隔{a.headway:.0f}秒・β={a.board_beta:g}"
                     + (f"・{a.delay_trip + 1}便目の{station_ja(a.delay_station)}で+{a.delay_s:.0f}秒（太線）" if a.delay_s > 0 else "")
                     + "（点線＝仮想の折り返し・破線＝失敗して標準運転で走り直した便）", a.delay_trip, stations_x)
        df.to_csv(os.path.join(out, f"{label}_便ごと.csv"), index=False, encoding="utf-8-sig")
        term = f"{station_ja(len(stations_x) - 1)}着"
        log(f"  {label}（{time.time() - t0:.0f}秒）: 終着の遅れ 平均 {s['終着の遅れ_平均[秒]']:+.1f}・最大 {s['終着の遅れ_最大[秒]']:+.0f}・"
            f"最後の5便 {s['終着の遅れ_最後の5便[秒]']:+.1f} 秒・±5秒に戻った便 {s['遅れが±5秒に戻った便']}｜"
            f"{term}の間隔 平均 {s[f'{term}の間隔_平均[秒]']:.1f}・標準偏差 {s[f'{term}の間隔_標準偏差[秒]']:.1f}・"
            f"最小〜最大 {s[f'{term}の間隔_最小[秒]']:.0f}〜{s[f'{term}の間隔_最大[秒]']:.0f} 秒｜"
            f"待ち時間 起点 {s['乗客の平均待ち時間_起点[秒]']:.1f}・{station_ja(1)} {s.get(f'乗客の平均待ち時間_{station_ja(1)}[秒]', float('nan')):.1f} 秒｜"
            f"{station_ja(1)}の早発 {s.get(f'{station_ja(1)}の早発の便', 0)}便（平均 {s.get(f'{station_ja(1)}の早発_平均[秒]', 0.0):+.1f} 秒）｜"
            f"駅間で止まった秒 {s['駅間で止まった秒_合計']}・力行 {s['力行エネルギー_便平均[kWh]']:.3f} kWh/便・走り直し {s['失敗して走り直した便']}")
    if dfs:
        plot_intervals(dfs, a, os.path.join(out, "列車間隔.png"))
        pd.DataFrame(sums).round(3).to_csv(os.path.join(out, "まとめ.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out, "ログ.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
