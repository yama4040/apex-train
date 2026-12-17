# -*- coding: utf-8 -*-
"""
既存の ATO を模倣した運転曲線を**テストケースごと**に作り、DQN のテスト走行と比べる（2026-11-11・利用者の依頼・設計メモ §10.98）。

今のテストの図は、先行も自列車も遅れていないときの標準運転曲線（v_std）だけを重ねている。先行・後続・遅れ・指令交信のある
テストケースでは、v_std は「その条件で既存の ATO ならどう走るか」を表さないので、同じ条件の環境で既存の ATO を走らせて比べる。

【既存の ATO の走り方（ここでの定義）】判断は1秒ごと（DQN と同じ周期）。() 内は既定値で、引数で変えられる
  ① 標準運転曲線に従う: 標準運転曲線の加速区間は全力で力行し、そのあとは惰行。駅にちょうど止まる制動曲線に乗ったら止まるまで制動
     （ざっくり停止の環境では、環境が制動の開始点を正確にする）。標準運転曲線より（2km/h）以上遅くなったら、標準運転曲線−0.5km/h まで力行
  ② 先行に近づいて CBTC の信号現示が下がったら、信号に従って減速する: 速度が信号現示−（1km/h）を超えたか、CBTC の先読み（環境の
     forbidden_action と同じ1歩の先読み）が惰行を禁じたら制動。信号現示が下がり続けている間と、信号現示より（5km/h）以上遅くなるまで続ける
  ③ 減速したあと、信号現示が上がったら再び加速する: 信号現示が今の速度より（10km/h）以上高く、止まって待っていたなら止まったときより
     （3km/h）以上上がった（先行が動き出した）とき。目標は 標準運転曲線 と 信号現示−（3km/h）の低い方。目標が信号で抑えられて
     いるあいだは、目標に達したら惰行して③の条件を待つ（標準運転曲線に戻ったら①へ）
  ④ 新しく力行を始めるのは、（3秒）続けても CBTC の停止限界（環境の先読みと同じ10mの余裕・先行は止まっているとみなす）と駅の制動曲線に
     当たらないときだけ（停止限界の近くで1秒ごとに力行と惰行を繰り返さない。発車も同じで、出発信号が開くまで駅で待つ）
  ⑤ 駅では標準停車30秒で、早く着いたらダイヤの発車時刻まで待って発車する。**指令交信は見ない**（停車時間を延ばさない・利用者の指定）。
     遅れても取り戻す運転（回復運転）はしない
  禁止された操作は、力行なら惰行、惰行なら制動に置き換える（環境の先読み。ATO の判断では起きないようにしてあり、置き換えた歩の数も出す）

【比べる DQN】学習のテストの記録（<run>/<cycle>_<ケース>.csv）のノッチを、同じ条件の環境で再生する（後続列車の動きも再現するため）。
  再生した位置が記録と食い違ったら、その歩で打ち切って注意を出す。ATO も DQN の run と同じ停止のモード（run_config.json の stop_mode）で走る

【数え方】（DQN と ATO で同じ式。区間ごとに数えて足す）
  遅れ        白兎着・白兎発・蚕桑着の、標準ダイヤ（180・210・340秒）からの差
  駅間で止まった秒  走行中に 0.5km/h 以下で、駅の到着の範囲（ざっくり停止は手前30m・精密停止は10m）の外、発車した駅から5m より先にいた秒。
                   「うち先行に止められた」は CBTC の停止限界まで50m 以内か信号現示1km/h 以下（環境の信号待ちと同じ判定）
  力行エネルギー    力行の歩の「引張力×車両重量×g×速度×時間」を1歩の前後の速度の台形で足す（plot_energy_delay_ymulti と同じ）
  ノッチの切り替え  区間ごとの（ノッチの相の数−1）の和。5秒未満のノッチ操作は区間の最初の相と最後の制動を除いた5秒未満の相。
                   区間途中の制動は、区間の最初・最後でない制動の相のうち、始めの歩で駅まで300m 超・信号現示が制限速度−0.5km/h 以上
                   （信号に抑えられていない）・駅出発直後の加速フェーズでないもの（分析_20261111/スクリプト/scan.py と同じ。11/11 に単位を直した）
  列車間隔    白兎・蚕桑の到着・出発の間隔（headway_measure_ymulti.Tracker。自列車が蚕桑に着いたあとも先行・後続を動かして測る）
  報酬の合計  1歩ごとの報酬（(評価−0.5)×刻み）の和（テストの図の題の「報酬」と同じ）。--reward rule ならルール報酬、nn なら今の本番の報酬NN（CPU）

【出力】
  DQN と比べる（run を渡す）  → <run>/ATOとの比較/<cycle>/
    <cycle>_<ケース>_運転曲線.png  DQN（モードで色分け・テストの図と同じ書式）・既存 ATO（青の破線）・標準運転曲線（灰の破線）・
                                  ATO が受けた信号現示（先行に抑えられている所だけ）・駅間で止まった所。下に両者の指標と差
    <cycle>_<ケース>_ダイヤ.png    DQN と ATO の自列車・先行・それぞれの後続（DQN の場合・ATO の場合）・白兎と蚕桑の到着と発車・列車間隔
    まとめ.csv・まとめ.png          ケースごとの指標と差（DQN − ATO）・全ケースの棒グラフ
    ATO走行/<ケース>.csv            ATO の1歩ごとの記録（ATO の状態・信号現示・先行と後続の位置を含む）
    ATOの設定.json                  ATO の設定値・停止のモード・報酬
  ATO だけ（run を渡さない）    → ato_curve_ymulti/<停止のモード>/
    <ケース>_運転曲線.png（ATO の状態で色分け）・<ケース>_ダイヤ.png・<ケース>.csv・まとめ.csv・まとめ.png・ATOの設定.json

使い方（GPU は使わない。学習中の DQN と並べて回せる）:
  uv run python ato_curve_ymulti.py                                     # ATO の運転曲線だけ（今のテストケース42本・ざっくり停止）
  uv run python ato_curve_ymulti.py --stop-mode precise                 # 精密停止の環境で
  uv run python ato_curve_ymulti.py data_ymulti/<run>                   # DQN のテスト（最新のサイクル）と比べる
  uv run python ato_curve_ymulti.py data_ymulti/<run> 9900 --cases 0 19 22 23
  uv run python ato_curve_ymulti.py data_ymulti/<run> 9900 --reward nn  # 報酬の合計を今の本番の報酬NN で採点する
  uv run python ato_curve_ymulti.py data_ymulti/<run> 9900 --reaccel 5  # ATO の設定を変える（--sig-brake・--sig-release・--rise・--sig-margin・--repower・--min-power）
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # 学習中の DQN と GPU を取り合わない（--reward nn でも CPU で推論する）
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import io
import re
import sys
import json
import glob
import argparse
import contextlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config_ymulti as CFG
import required_speed_ymulti as rsm
import reward_features_ymulti as rf
import standard_policy_ymulti as SP
import runcurve_plot_ymulti as rcp
import headway_measure_ymulti as HM
import generate_standard_curve as GSC     # 引張力・車両重量（読み取り専用。train.py と一致）
from actions import Actions

C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
NOTCH_JA = {C_: "惰行", P_: "力行", B_: "制動"}

# --- 既存の ATO の設定（引数で変えられる） ---
SIG_BRAKE_KMH = 1.0      # ② 速度が信号現示−1km/h を超えたら信号に従って制動を始める（CBTC の先読みが惰行を禁じたときも）
SIG_RELEASE_KMH = 5.0    # ② 信号に従う制動は、信号現示が下がり続けている間と、信号現示より5km/h 以上遅くなるまで続ける
REACCEL_KMH = 10.0       # ③ 減速したあと、信号現示が今の速度より10km/h 以上高くなったら再び加速する
RISE_KMH = 3.0           # ③ 止まって待っていたときは、止まったときより信号現示が3km/h 以上上がった（先行が動き出した）ことも条件にする
SIG_MARGIN_KMH = 3.0     # ③ 再加速の目標は 標準運転曲線 と 信号現示−3km/h の低い方
REPOWER_KMH = 2.0        # ① 標準運転曲線より2km/h 以上遅くなったら力行し直す（標準運転曲線−BAND_KMH まで）
BAND_KMH = SP.BAND_KMH   # ① 力行は標準運転曲線−0.5km/h まで（standard_policy_ymulti と同じ）
MIN_POWER_S = 3.0        # ④ 新しく力行を始めるのは、3秒続けても停止限界・駅の制動曲線に当たらないときだけ

ATO_STATES = {"標準": ("標準運転曲線に従う", "#d62728"), "信号減速": ("信号に従って減速", "#1f77b4"),
              "信号待ち": ("信号待ち（惰行・停止）", "#ff7f0e"), "再加速": ("信号が上がって再加速", "#2ca02c"),
              "駅停止": ("駅の制動曲線で停止", "#000000"), "停車": ("駅停車", "#7f7f7f")}
COL_DQN, COL_ATO, COL_ATO_SIG = "#c0392b", "#1f5fbf", "#8fb3e8"
COL_DQN_BWD, COL_ATO_BWD = "#f4a582", "#92c5de"
PLATFORM_M = 5.0         # 発車した駅のホームとみなす範囲[m]（environment_ymulti.DEPART_PLATFORM_M と同じ）
OUT_NAME = "ATOとの比較"
ATO_ONLY_DIR = "ato_curve_ymulti"
STD_STD_KWH = None       # 標準運転曲線の力行エネルギー（standard_curve_ymulti/meta.json。main で読む）


# =============================================================================
# 既存の ATO
# =============================================================================
def power_room_ok(env, seconds):
    """今から seconds 秒力行を続けても、CBTC の停止限界と駅の制動曲線に当たらないか（④）。

    停止限界は環境の先読み（_cbtc_forbid）と同じく「先行の先頭から70m 手前」に余裕 CBTC_GUARD_KM（10m）を見て、先行は止まっているとみなす。
    駅は、駅にちょうど止まる制動曲線（逆積分）に乗るかで見る。1秒刻みで力行の加速度（勾配・曲線込み）を積む。"""
    fp = env.fowerd_train_position
    limit = None if fp is None else fp - CFG.CBTC_HEAD_MARGIN_KM
    p = env.arrival_station["position"]
    x, v = env.position, env.speed
    for _ in range(max(1, int(round(seconds)))):
        v2 = max(0.0, v + rsm.power_accel(x, v))
        x, v = x + (v + v2) / 2.0 / 3600.0, v2
        if limit is not None and (limit - x) - rsm.moving_stop_distance_m(v, x) / 1000.0 <= CFG.CBTC_GUARD_KM:
            return False
        if rsm.station_stop_distance_m(v, p) >= (p - x) * 1000.0 - 0.5:
            return False
    return True


def timetable_dwell(env):
    """⑤ 標準停車（30秒）が済み、ダイヤの発車時刻になったら発車（line_cascade_ymulti.timetable_dwell と同じ。指令交信は見ない）。"""
    e = env.dwell_elapsed + CFG.DWELL_TIME_STEP
    sched_dep = env.sched_departure[env.dwell_station_index]
    # 【2026-12-04】標準停車は駅ごと（山形はどの駅も30秒＝今までどおり。東西線は 60・55・55・70秒）
    return P_ if (e >= CFG.std_dwell(env.dwell_station_index) and env.t + CFG.DWELL_TIME_STEP >= sched_dep) else B_


class ATOPolicy:
    """既存の ATO に準ずる運転（モジュールの説明の①〜⑤）。`act(env)` が操作を返し、`state` に今の状態の名前（ATO_STATES の鍵）を置く。"""

    def __init__(self, sig_brake=SIG_BRAKE_KMH, sig_release=SIG_RELEASE_KMH, reaccel=REACCEL_KMH, rise=RISE_KMH,
                 sig_margin=SIG_MARGIN_KMH, repower=REPOWER_KMH, band=BAND_KMH, min_power_s=MIN_POWER_S):
        self.sig_brake, self.sig_release, self.reaccel, self.rise = sig_brake, sig_release, reaccel, rise
        self.sig_margin, self.repower, self.band, self.min_power_s = sig_margin, repower, band, min_power_s
        self.reset()

    def settings(self):
        return {"sig_brake_kmh": self.sig_brake, "sig_release_kmh": self.sig_release, "reaccel_kmh": self.reaccel,
                "rise_kmh": self.rise, "sig_margin_kmh": self.sig_margin, "repower_kmh": self.repower,
                "band_kmh": self.band, "min_power_s": self.min_power_s}

    def reset(self):
        self.state = "標準"
        self.station_brake = False   # 駅の制動曲線に乗った（止まるまで制動）
        self.powering = False        # 標準運転曲線に戻す力行の途中
        self.prev_sig = None         # 1歩前の信号現示（下がり続けているかを見る）
        self.sig_hold = None         # 止まって待ち始めたときの信号現示
        self.last = None             # 1歩前に選んだ操作

    def _can_power(self, env, no_power, s_power):
        """力行してよいか: 禁止されていない・新しく力行を始めるなら min_power_s 秒続けられる（④）。"""
        if no_power or s_power:
            return False
        return self.last == P_ or power_room_ok(env, self.min_power_s)

    def act(self, env):
        a = self._act(env)
        self.last = a
        return a

    def _act(self, env):
        if env.is_dwelling:
            self.reset()
            self.state = "停車"
            a = timetable_dwell(env)
            if a == P_ and not power_room_ok(env, self.min_power_s):
                a = B_                                    # 出発信号が開くまで（停止限界まで3秒以上力行できるまで）待つ
            return a
        if self.state == "停車":                          # 発車した直後は①から
            self.state = "標準"
        v, x, sec = env.speed, env.position, env.section
        vstd = env.v_std_table.v_std(sec, x)
        vsig = env.cbtc_signal_speed                       # CBTC の信号現示（先行がいなければ制限速度）
        falling = self.prev_sig is not None and vsig < self.prev_sig - 0.05
        self.prev_sig = vsig
        no_power, no_coast = env._cbtc_forbid()           # CBTC の1歩の先読み（環境の forbidden_action と同じ）
        s_power, s_coast = env._station_forbid()          # 駅の停止の1歩の先読み
        # ① 駅に止まる: 制動曲線に乗った・駅の先読みが惰行を禁じた → 止まるまで制動
        if self.station_brake or SP.brake_needed(env) or s_coast:
            self.station_brake = True
            self.state = "駅停止"
            return B_
        # ② 信号に従って減速
        if self.state != "信号減速" and (v > vsig - self.sig_brake or no_coast):
            self.state = "信号減速"
            self.powering = False
        if self.state == "信号減速":
            if (v > 0.05 and (falling or v > vsig - self.sig_release)) or no_coast:
                return B_
            self.state = "信号待ち"
            self.sig_hold = None
        # ③ 減速したあと: 信号現示が上がるまで待つ（動いていれば惰行・止まっていれば制動で止めておく）
        if self.state == "信号待ち":
            if v <= 0.5:
                if self.sig_hold is None:
                    self.sig_hold = vsig
                ok = vsig - v >= self.reaccel and vsig >= self.sig_hold + self.rise
            else:
                self.sig_hold = None
                ok = vsig - v >= self.reaccel
            if ok and self._can_power(env, no_power, s_power):
                self.state = "再加速"
            else:
                return B_ if v <= 0.5 else C_
        tgt = min(max(vstd, SP.V_MIN_KMH), vsig - self.sig_margin)
        if self.state == "再加速":
            if v >= tgt - self.band or not self._can_power(env, no_power, s_power):
                # 目標に達した: 標準運転曲線に戻ったなら①へ、信号に抑えられているなら③の条件を待つ
                self.state = "標準" if vstd <= vsig - self.sig_margin else "信号待ち"
                self.sig_hold = None
                return C_
            return P_
        # ① 標準運転曲線に従う
        if x < rf.std_accel_end(sec):                     # 標準運転曲線の加速区間は全力で力行
            return P_ if self._can_power(env, no_power, s_power) else C_
        self.powering = (v < tgt - self.band) if self.powering else (v < tgt - self.repower)
        if self.powering and self._can_power(env, no_power, s_power):
            return P_
        self.powering = False
        return C_


def safe_action(env, a):
    """禁止された操作を置き換える（走行中: 力行→惰行→制動、停車中: 発車→待機）。"""
    f = env.forbidden_action
    if not f[a]:
        return a
    if env.is_dwelling:
        return B_ if not f[B_] else P_
    if a == P_ and not f[C_]:
        return C_
    return B_ if not f[B_] else next(i for i in range(3) if not f[i])


# =============================================================================
# 走らせる（ATO）・再生する（DQN）
# =============================================================================
def make_env(stop_mode, reward="rule"):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        env = EnvironmentYMulti(load_reward_predictor=(reward == "nn"), reward_mode=reward, stop_mode=stop_mode,
                                long_dwell_obs=True)
    if reward == "nn" and env.reward_mode != "nn":
        raise RuntimeError("報酬NN を読み込めませんでした（--reward rule で回してください）")
    return env


def _record(env, k, a, a_ato, state, dw, sec0, v0, dt, r):
    raw = env.last_raw_state or {}
    f, b = env.fowerd_train, env.backward_train
    return {"k": k, "t": float(env.t), "dt": dt, "section": sec0, "x": float(raw.get("position", env.position)),
            "v": float(env.speed), "v0": v0, "a": int(a), "a_ato": int(a_ato), "dwelling": bool(dw), "state": state,
            "mode": str(env.current_mode), "phase": str(raw.get("phase", "")),
            "v_std": float(raw.get("v_std") or 0.0), "signal": float(raw.get("signal_speed") or 0.0),
            "limit": float(raw.get("speed_limit") or 0.0), "dist_m": float(raw.get("dist_to_next_station") or 0.0),
            "stop_limit_m": float(raw["dist_to_stop_limit"]) if raw.get("dist_to_stop_limit") is not None else np.nan,
            "fx": None if f is None else float(f.position), "fv": None if f is None else float(f.speed),
            "bx": None if b is None else float(b.position),
            "reward": float(r), "eval": float(env.last_llm_reward), "delay": float(env.total_delay)}


def run_case(env, kw, policy=None, notches=None, positions=None, max_steps=12000):
    """1ケースを走らせる。policy（ATO）か、記録したノッチ（notches・positions。DQN の再生）のどちらか。
    戻り値: (1歩ごとの記録の DataFrame, 結果の辞書, headway_measure_ymulti.Tracker)"""
    env.reset(**kw)
    if policy is not None:
        policy.reset()
    tr = HM.Tracker(env, kw)
    rows, replaced, mismatch = [], 0, None
    n = len(notches) if notches is not None else max_steps
    for k in range(n):
        dw, sec0, v0, dt = bool(env.is_dwelling), int(env.section), float(env.speed), float(env.time_step)
        if notches is None:
            a_ato = policy.act(env)
            a = safe_action(env, a_ato)
            replaced += int(a != a_ato)
            state = policy.state
        else:
            a = a_ato = int(notches[k])
            state = ""
        _s, r, done = env.step(a)
        tr.record(env)
        rows.append(_record(env, k, a, a_ato, state, dw, sec0, v0, dt, r))
        if positions is not None and abs(env.last_raw_state["position"] - float(positions[k])) > 1e-6:
            mismatch = k
            break
        if done:
            break
    tr.continue_after_arrival(env)
    res = {"goal": bool(env.goal_reached), "suspended": bool(getattr(env, "suspended", False)),
           "failed": bool(env.failed), "reason": env.fail_reason, "t_end": float(env.t),
           "dwell_log": [dict(d) for d in env.dwell_log], "replaced": replaced, "mismatch": mismatch,
           "stop_mode": env.stop_mode, "reward_mode": env.reward_mode}
    return pd.DataFrame(rows), res, tr


# =============================================================================
# 指標
# =============================================================================
def power_w(v_kmh):
    """その速度で力行しているときの仕事率[W]（plot_energy_delay_ymulti.power_w と同じ）。"""
    return GSC.tractive_force(v_kmh) * GSC.TRAIN_WEIGHT * GSC.GRAVITY * (v_kmh / 3.6)


def _segments(d):
    """走行中の記録（1区間）→ ノッチの相 [(ノッチ, 始めの行の位置, 秒)]"""
    out = []
    for i, (a, dt) in enumerate(zip(d["a"].to_numpy(), d["dt"].to_numpy())):
        if out and out[-1][0] == a:
            out[-1][2] += dt
        else:
            out.append([int(a), i, float(dt)])
    return out


def result_text(res):
    if res["goal"]:
        return "到着"
    if res["suspended"]:
        return "運転見合わせ"
    return f"失敗（{res['reason'] or '不明'}）"


def stop_episodes(df, stations_x, window_m):
    """駅間で止まった所 [(位置[km], 秒, うち先行に止められた秒)]（連続した歩をまとめる）"""
    run = df[~df["dwelling"]]
    out, cur = [], None
    for r in run.itertuples():
        # 発車した駅のホーム（5m 以内。環境の DEPART_PLATFORM_M と同じ）と、次の駅の到着の範囲の中は数えない
        stopped = (r.v <= CFG.STOP_SPEED_KMH and r.dist_m > window_m
                   and (r.x - stations_x[int(r.section)]) * 1000.0 > PLATFORM_M)
        if stopped:
            held = (not np.isnan(r.stop_limit_m) and r.stop_limit_m <= 50.0) or r.signal <= 1.0
            if cur is None:
                cur = [r.x, 0.0, 0.0]
            cur[1] += r.dt
            cur[2] += r.dt if held else 0.0
        elif cur is not None:
            out.append(tuple(cur))
            cur = None
    if cur is not None:
        out.append(tuple(cur))
    return out


def metrics(df, res, tr, stations_x, names):
    """1回の走行の指標（DQN と ATO で同じ式）。"""
    sa, sd = CFG.scheduled_arrival_times(), CFG.scheduled_departure_times()
    window_m = (CFG.ROUGH_STOP_WINDOW_BEFORE_KM if res["stop_mode"] == "rough" else CFG.STOP_WINDOW_BEFORE_KM) * 1000.0
    out = {"結果": result_text(res)}
    mid = next((d for d in res["dwell_log"] if d.get("station") == names[1]), None)
    out["白兎着の遅れ[秒]"] = round(mid["arrive_t"] - sa[1], 1) if mid else np.nan
    departed = bool(((df["section"] == 1) & (~df["dwelling"])).any())      # 白兎を発車した（見合わせ・停滞で終わっていない）
    out["白兎発の遅れ[秒]"] = (round(mid["arrive_t"] + mid["dwell"] - sd[1], 1)
                           if (mid and mid.get("dwell") is not None and departed) else np.nan)
    out["蚕桑着の遅れ[秒]"] = round(res["t_end"] - sa[-1], 1) if res["goal"] else np.nan
    eps = stop_episodes(df, stations_x, window_m)
    out["駅間で止まった秒"] = round(sum(e[1] for e in eps), 1)
    out["うち先行に止められた秒"] = round(sum(e[2] for e in eps), 1)
    out["駅間で止まった回数"] = len(eps)
    run = df[~df["dwelling"]]
    pw = run[run["a"] == P_]
    e_sec = {s: float(sum(0.5 * (power_w(r.v0) + power_w(r.v)) * r.dt for r in pw[pw["section"] == s].itertuples()) / 3.6e6)
             for s in range(len(stations_x) - 1)}
    out["力行エネルギー[kWh]"] = round(sum(e_sec.values()), 4)
    for s, e in e_sec.items():
        out[f"力行エネルギー_区間{s}[kWh]"] = round(e, 4)
    sw = short = pbp = midb = 0
    for s in range(len(stations_x) - 1):
        d = run[run["section"] == s].reset_index(drop=True)
        if d.empty:
            continue
        sg = _segments(d)
        last_b = len(sg) - 1 if sg[-1][0] == B_ else None
        sw += len(sg) - 1
        sh = [k for k, (a, i0, L) in enumerate(sg) if L < 5.0 - 1e-9 and k != 0 and k != last_b]
        short += len(sh)
        pbp += sum(1 for k in sh if sg[k][0] == B_ and 0 < k < len(sg) - 1 and sg[k - 1][0] == P_ and sg[k + 1][0] == P_)
        for k, (a, i0, L) in enumerate(sg):
            if a != B_ or k == 0 or k == last_b:
                continue
            r0 = d.iloc[i0]
            if r0["dist_m"] > 300.0 and r0["signal"] >= r0["limit"] - 0.5 and not str(r0["phase"]).startswith("駅出発"):
                midb += 1
    out["ノッチの切り替え[回]"] = sw
    out["5秒未満のノッチ操作[回]"] = short
    out["力行→5秒未満の制動→力行[回]"] = pbp
    out["区間途中の制動[回]"] = midb
    out["最高速度[km/h]"] = round(float(run["v"].max()), 1) if len(run) else np.nan
    sl = run["stop_limit_m"][run["fx"].notna()]
    out["停止限界までの最小距離[m]"] = round(float(sl.min()), 1) if len(sl) else np.nan
    out["報酬の合計"] = round(float(df["reward"].sum()), 2)
    out["置き換えた歩[回]"] = int(res.get("replaced") or 0)
    for r in tr.intervals():
        if r["駅"] in ("白兎", "蚕桑") and r["種別"] == "到着":
            for key, col in (("先行→自列車[s]", "先行→自列車"), ("自列車→後続[s]", "自列車→後続"), ("間隔の差[s]", "間隔の差")):
                v = r.get(key)
                out[f"{r['駅']}の到着間隔_{col}[秒]"] = round(float(v), 1) if v is not None else np.nan
    return out


# =============================================================================
# 図
# =============================================================================
def _station_names(jp):
    return [CFG.STATION_NAMES_JA[i] if jp else str(i) for i in CFG.STATION_INDICES]


def _draw_route(ax, stations_x, secs, jp):
    for k, p in enumerate(stations_x):
        ax.axvline(p, color="k", lw=2.5)
        ax.text(p, 76, _station_names(jp)[k], ha="center", va="bottom", fontsize=11)
    for sec in secs:
        ax.plot([sec["start"], sec["start"] + sec["distance"]], [sec["speed_limit"]] * 2, "k-", lw=1)
    std = rcp._v_std_curves()
    if std:
        for i, (xs, vs) in enumerate(std):
            ax.plot(xs, vs, color="gray", lw=1.2, ls="--", label="標準運転曲線（遅れなし）" if i == 0 else None)


def _draw_signal(ax, df, color, label):
    """信号現示（先行に抑えられて制限速度より下がっている所だけ）"""
    run = df[~df["dwelling"]]
    sig = np.where(run["signal"].to_numpy() < run["limit"].to_numpy() - 0.5, run["signal"].to_numpy(), np.nan)
    if np.isfinite(sig).any():
        ax.plot(run["x"].to_numpy(), sig, color=color, lw=1.0, ls=":", label=label)


def _draw_stops(ax, eps, color, who, y):
    for x, sec, held in eps:
        if sec < 1.0:
            continue
        ax.plot([x], [0.8], marker="v", color=color, ms=7, zorder=5)
        ax.annotate(f"{who} 停止{sec:.0f}秒", xy=(x, 0.8), xytext=(x, y), ha="center", fontsize=8, color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.6))


def _draw_mode_curve(ax, df):
    """DQN の運転曲線をモードで色分けして描く（rcp.plot_run_curve と同じ）。"""
    run = df[~df["dwelling"]]
    xs, vs, ms = run["x"].tolist(), run["v"].tolist(), run["mode"].tolist()
    n, i, seen = len(xs), 0, set()
    while i < n - 1:
        m = ms[i] if ms[i] in rcp.MODE_COLORS else "normal"
        j = i
        while j < n - 1 and (ms[j] if ms[j] in rcp.MODE_COLORS else "normal") == m:
            j += 1
        lbl = None
        if m not in seen:
            seen.add(m)
            lbl = f"DQN（{rcp.MODE_LABELS.get(m, m)}）"
        ax.plot(xs[i:j + 1], vs[i:j + 1], color=rcp.MODE_COLORS[m], lw=1.4, label=lbl)
        i = j


def _draw_state_curve(ax, df):
    """ATO の運転曲線を ATO の状態で色分けして描く（ATO だけの図）。"""
    run = df[~df["dwelling"]]
    xs, vs, ss = run["x"].tolist(), run["v"].tolist(), run["state"].tolist()
    n, i, seen = len(xs), 0, set()
    while i < n - 1:
        s = ss[i] if ss[i] in ATO_STATES else "標準"
        j = i
        while j < n - 1 and (ss[j] if ss[j] in ATO_STATES else "標準") == s:
            j += 1
        lbl = None
        if s not in seen:
            seen.add(s)
            lbl = f"既存ATO: {ATO_STATES[s][0]}"
        ax.plot(xs[i:j + 1], vs[i:j + 1], color=ATO_STATES[s][1], lw=1.5, label=lbl)
        i = j


def _figure(n_foot, caption):
    foot_h = (0.34 + 0.26 * n_foot) if n_foot else 0.0
    cap_h = rcp.CAPTION_H_IN if caption else 0.0
    fig_h = 7.0 + foot_h + cap_h
    fig, ax = plt.subplots(figsize=(12, fig_h), dpi=160)
    return fig, ax, foot_h, cap_h, fig_h


def _finish(fig, ax, title, footer, caption, foot_h, cap_h, fig_h, path, legend_loc="upper right"):
    ax.set_xlabel("位置 [km]")
    ax.set_ylabel("速度 [km/h]")
    ax.set_ylim(0, 82)
    ax.grid(alpha=0.3)
    ax.legend(loc=legend_loc, bbox_to_anchor=(1.0, 0.92), fontsize=8.5)
    ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    if footer or cap_h:
        bottom = (foot_h + cap_h) / fig_h
        fig.subplots_adjust(bottom=bottom + 0.055)
        if footer:
            fig.add_artist(plt.Line2D([0.045, 0.955], [bottom, bottom], transform=fig.transFigure, color="0.7", lw=0.8))
            for i, line in enumerate(footer):
                fig.text(0.045, bottom - 0.012 - (0.26 / fig_h) * (i + 0.42), line, fontsize=9.0, va="top", color="0.15")
    rcp.draw_caption(fig, caption, fig_h)
    fig.savefig(path)
    plt.close(fig)


def _fmt(v, unit="秒", sign=True, nd=0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}") + unit


def footer_line(who, m):
    res = m["結果"].replace("失敗（", "失敗:").replace("（駅の手前で停止）", "")
    res = res[:-1] if res.startswith("失敗:") and res.endswith("）") else res
    return (f"{who}: {res} ｜ 遅れ 白兎着 {_fmt(m['白兎着の遅れ[秒]'])}・発 {_fmt(m['白兎発の遅れ[秒]'])}・"
            f"蚕桑着 {_fmt(m['蚕桑着の遅れ[秒]'])} ｜ 駅間停止 {m['駅間で止まった秒']:.0f}秒"
            f"（先行に止められた {m['うち先行に止められた秒']:.0f}秒） ｜ 力行 {m['力行エネルギー[kWh]']:.3f}kWh ｜ "
            f"切替 {m['ノッチの切り替え[回]']}回（5秒未満 {m['5秒未満のノッチ操作[回]']}・途中の制動 {m['区間途中の制動[回]']}）")


def diff_line(md, ma):
    if md.get("結果") != "到着" or ma.get("結果") != "到着":
        return "差（DQN − 既存ATO）: —（どちらかが蚕桑まで走り切っていないので比べない）"

    def d(k, unit, nd=0):
        a, b = md.get(k), ma.get(k)
        if a is None or b is None or (isinstance(a, float) and np.isnan(a)) or (isinstance(b, float) and np.isnan(b)):
            return "—"
        return f"{a - b:+.{nd}f}{unit}"
    e_pct = (f"（{(md['力行エネルギー[kWh]'] / ma['力行エネルギー[kWh]'] - 1) * 100:+.1f}%）"
             if ma.get("力行エネルギー[kWh]") else "")
    return (f"差（DQN − 既存ATO）: 蚕桑着 {d('蚕桑着の遅れ[秒]', '秒')} ｜ 駅間停止 {d('駅間で止まった秒', '秒')} ｜ "
            f"力行 {d('力行エネルギー[kWh]', 'kWh', 3)}{e_pct} ｜ 切替 {d('ノッチの切り替え[回]', '回')}・"
            f"5秒未満 {d('5秒未満のノッチ操作[回]', '回')}")


def interval_line(who, m):
    parts = []
    for st in ("白兎", "蚕桑"):
        fe, eb, df_ = (m.get(f"{st}の到着間隔_{c}[秒]") for c in ("先行→自列車", "自列車→後続", "間隔の差"))
        if all(v is None or (isinstance(v, float) and np.isnan(v)) for v in (fe, eb)):
            continue
        s = f"{st} 先行→自 {_fmt(fe, sign=False)}・自→後続 {_fmt(eb, sign=False)}"
        if df_ is not None and not (isinstance(df_, float) and np.isnan(df_)):
            s += f"（差 {_fmt(df_)}）"
        parts.append(s)
    return f"{who} の到着間隔: " + "　".join(parts) if parts else None


def plot_compare_curve(path, title, dqn, ato, md, ma, stations_x, secs, caption, window_m):
    jp = rcp.setup_japanese_font()
    footer = [footer_line("DQN    ", md), footer_line("既存ATO", ma), diff_line(md, ma)]
    footer += [s for s in (interval_line("DQN", md), interval_line("既存ATO", ma)) if s]
    fig, ax, foot_h, cap_h, fig_h = _figure(len(footer), caption)
    _draw_route(ax, stations_x, secs, jp)
    _draw_signal(ax, ato[0], COL_ATO_SIG, "既存ATO が受けた信号現示（先行に抑えられた所）")
    run_a = ato[0][~ato[0]["dwelling"]]
    ax.plot(run_a["x"], run_a["v"], color=COL_ATO, lw=1.8, ls=(0, (6, 2)), label="既存ATO（このテストケース）")
    _draw_mode_curve(ax, dqn[0])
    _draw_stops(ax, stop_episodes(dqn[0], stations_x, window_m), COL_DQN, "DQN", 12)
    _draw_stops(ax, stop_episodes(ato[0], stations_x, window_m), COL_ATO, "ATO", 5)
    _finish(fig, ax, title, footer, caption, foot_h, cap_h, fig_h, path)


def plot_ato_curve(path, title, ato, ma, stations_x, secs, caption, window_m):
    jp = rcp.setup_japanese_font()
    footer = [footer_line("既存ATO", ma)] + [s for s in (interval_line("既存ATO", ma),) if s]
    fig, ax, foot_h, cap_h, fig_h = _figure(len(footer), caption)
    _draw_route(ax, stations_x, secs, jp)
    _draw_signal(ax, ato[0], COL_ATO_SIG, "信号現示（先行に抑えられた所）")
    _draw_state_curve(ax, ato[0])
    _draw_stops(ax, stop_episodes(ato[0], stations_x, window_m), COL_ATO, "ATO", 5)
    _finish(fig, ax, title, footer, caption, foot_h, cap_h, fig_h, path)


def plot_compare_diagram(path, title, runs, stations_x, footer, caption):
    """runs = [(名前, 自列車の色, 後続の色, Tracker), ...]。先行は同じ走行表なので、いちばん長く描ける Tracker のものを使う。"""
    jp = rcp.setup_japanese_font()
    cap_h = rcp.CAPTION_H_IN if caption else 0.0
    fig_h = 7.0 + 0.30 * len(footer) + 0.3 + cap_h
    fig, ax = plt.subplots(figsize=(11, fig_h), dpi=160)
    for k, p in enumerate(stations_x):
        ax.axhline(p, color="k", lw=1.0, ls="--", alpha=0.6)
        ax.text(0, p, _station_names(jp)[k], ha="left", va="bottom", fontsize=10)
    trs = [tr for _n, _c, _b, tr in runs]
    fw = max(trs, key=lambda tr: len(tr.fwd["t"]))
    if fw.fwd["t"]:
        ax.plot(fw.fwd["t"], fw.fwd["x"], color="dimgray", lw=1.4, ls="--", label="先行列車")
        for k, e in fw.ev["fwd"].items():
            if k and e.get("arr") is not None:
                ax.plot(e["arr"], stations_x[k], "o", color="dimgray", ms=5)
            if k and e.get("dep") is not None:
                ax.plot(e["dep"], stations_x[k], "o", mfc="white", color="dimgray", ms=5)
    los = [stations_x[0]]
    for name, col, bcol, tr in runs:
        if tr.bwd["t"]:
            # 後続が自列車に抑えられないと2本が重なるので、DQN の場合を太く下に、ATO の場合を細く上に描く
            ax.plot(tr.bwd["t"], tr.bwd["x"], color=bcol, lw=3.0 if name == "DQN" else 1.3,
                    ls="-" if name == "DQN" else "-.", alpha=0.7 if name == "DQN" else 1.0, label=f"後続列車（{name}の場合）")
            los.append(min(tr.bwd["x"]))
        ax.plot(tr.ego["t"], tr.ego["x"], color=col, lw=1.8, ls="-" if name == "DQN" else (0, (6, 2)), label=f"自列車（{name}）")
        if tr.post["t"]:
            ax.plot(tr.post["t"], tr.post["x"], color=col, lw=1.2, ls=":", label=None)
        for who, c in (("ego", col), ("bwd", bcol)):
            for k, e in tr.ev[who].items():
                if k == 0:
                    continue
                if e.get("arr") is not None:
                    ax.plot(e["arr"], stations_x[k], "o", color=c, ms=5)
                if e.get("dep") is not None:
                    ax.plot(e["dep"], stations_x[k], "o", mfc="white", color=c, ms=5)
    ax.plot(CFG.scheduled_arrival_times(), stations_x, color="black", lw=1.0, ls=":", marker="o", ms=3, label="標準ダイヤ")
    ax.plot([], [], "o", color="black", ms=5, label="駅に到着（●）")
    ax.plot([], [], "o", mfc="white", color="black", ms=5, label="駅を発車（○）")
    ax.set_ylim(min(los) - 0.1, stations_x[-1] + 0.8)
    ax.set_xlabel("時刻 [s]（自列車の標準発車を0）")
    ax.set_ylabel("位置 [km]")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(title, fontsize=10.5)
    fig.tight_layout()
    bottom = (0.3 + 0.30 * len(footer) + cap_h) / fig_h
    fig.subplots_adjust(bottom=bottom + 0.06)
    for i, ln in enumerate(footer):
        fig.text(0.045, bottom - 0.01 - (0.30 / fig_h) * (i + 0.4), ln, fontsize=8.5, va="top", color="0.15")
    rcp.draw_caption(fig, caption, fig_h)
    fig.savefig(path)
    plt.close(fig)


def _interval_text(who, tr):
    return [f"{who}  {ln}" for ln in HM.interval_text(tr.intervals())]


def plot_overview(path, df, title, compare):
    """全ケースの棒グラフ: 蚕桑着の遅れ・駅間で止まった秒・力行エネルギー・ノッチの切り替え（DQN と既存 ATO）。"""
    rcp.setup_japanese_font()
    whos = [("DQN", COL_DQN), ("既存ATO", COL_ATO)] if compare else [("既存ATO", COL_ATO)]
    cases = df["ケース"].tolist()
    labels = [f"test{c} {d}" for c, d in zip(cases, df["名前"])]
    panels = [("蚕桑着の遅れ[秒]", "蚕桑着の遅れ [秒]"), ("駅間で止まった秒", "駅間で止まった秒"),
              ("力行エネルギー[kWh]", "力行エネルギー [kWh]"), ("ノッチの切り替え[回]", "ノッチの切り替え [回]（濃い所が5秒未満の操作）")]
    n = len(cases)
    fig, axes = plt.subplots(1, 4, figsize=(19, 0.30 * n + 2.0), dpi=130, sharey=True)
    y = np.arange(n)
    h = 0.38 if compare else 0.6
    for ax, (key, xl) in zip(axes, panels):
        for j, (who, col) in enumerate(whos):
            off = (j - (len(whos) - 1) / 2) * h
            vals = pd.to_numeric(df[f"{key}_{who}"], errors="coerce").to_numpy(float)
            ok = ~np.isnan(vals)
            ax.barh(y[ok] + off, vals[ok], height=h, color=col, alpha=0.85, label=who)
            if key == "ノッチの切り替え[回]":
                sh = pd.to_numeric(df[f"5秒未満のノッチ操作[回]_{who}"], errors="coerce").to_numpy(float)
                ax.barh(y[ok] + off, sh[ok], height=h, color="black", alpha=0.35)
            if key == "蚕桑着の遅れ[秒]":
                for yy in y[~ok]:
                    res = str(df[f"結果_{who}"].iloc[yy])
                    ax.text(0, yy + off, "× " + res.replace("失敗（", "").rstrip("）")[:14], va="center", fontsize=6.5, color=col)
        if key == "力行エネルギー[kWh]" and STD_STD_KWH:
            ax.axvline(STD_STD_KWH, color="gray", ls="--", lw=1.0, label=f"標準運転曲線（遅れなし）{STD_STD_KWH:.3f}kWh")
        ax.set_xlabel(xl)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    axes[0].set_ylim(n - 0.5, -0.5)                     # 上から test0（棒の上下に余白を空けない）
    # 凡例は図の上に1つだけ（棒に重ねない）
    hs, ls_ = [], []
    for ax in axes:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            if l_ not in ls_:
                hs.append(h_)
                ls_.append(l_)
    fh = fig.get_size_inches()[1]
    top = 1.0 - 0.75 / fh
    fig.suptitle(title, fontsize=12, y=1.0 - 0.12 / fh)
    fig.legend(hs, ls_, loc="upper center", ncol=len(ls_), fontsize=9, bbox_to_anchor=(0.5, 1.0 - 0.38 / fh))
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path)
    plt.close(fig)


# =============================================================================
# 1ケース（並列で回す）
# =============================================================================
_W = {}


def _worker_init(stop_mode, reward, settings):
    import warnings
    warnings.filterwarnings("ignore")
    _W["env"] = make_env(stop_mode, reward)
    _W["env"].reset()
    _W["settings"] = settings


def _route(env):
    stations_x = [s["position"] for s in env.stations]
    secs, pos = [], stations_x[0]
    for s in env.train.track.get_front_sections(stations_x[0], stations_x[-1]):
        secs.append({"start": pos, "distance": s["distance"], "speed_limit": s["speed_limit"]})
        pos += s["distance"]
    return stations_x, secs


def do_case(job):
    """job = {ci, desc, kw, out, cycle, log（DQN の記録のパス・無ければ None）, plot}。戻り値: 指標の行と注意"""
    env = _W["env"]
    pol = ATOPolicy(**_W["settings"])
    env.reset()
    stations_x, secs = _route(env)
    names = [s["name"] for s in env.stations]
    window_m = (CFG.ROUGH_STOP_WINDOW_BEFORE_KM if env.stop_mode == "rough" else CFG.STOP_WINDOW_BEFORE_KM) * 1000.0
    ci, desc, kw = job["ci"], job["desc"], job["kw"]
    notes = []
    ato = run_case(env, kw, policy=pol)
    ma = metrics(*ato, stations_x, names)
    row = {"ケース": ci, "名前": desc, "説明": rcp.case_caption(ci, desc, kw)}
    row.update({f"{k}_既存ATO": v for k, v in ma.items()})
    os.makedirs(os.path.join(job["out"], "ATO走行") if job["log"] else job["out"], exist_ok=True)
    csv_path = (os.path.join(job["out"], "ATO走行", f"{ci}.csv") if job["log"] else os.path.join(job["out"], f"{ci}.csv"))
    d = ato[0].copy()
    d["notch"] = d["a"].map(NOTCH_JA)
    d.to_csv(csv_path, index=False, encoding="utf-8-sig")
    caption = rcp.case_caption(ci, desc, kw)
    if job["log"]:
        log = pd.read_csv(job["log"], usecols=["current_notch", "position"], low_memory=False, encoding="utf-8-sig")
        dqn = run_case(env, kw, notches=[HM.NOTCH[n] for n in log["current_notch"]], positions=log["position"].to_numpy(float))
        if dqn[1]["mismatch"] is not None:
            notes.append(f"test{ci}: DQN の再生が {dqn[1]['mismatch']} 歩目で記録と食い違ったので、そこまでで比べます")
        md = metrics(*dqn, stations_x, names)
        row.update({f"{k}_DQN": v for k, v in md.items()})
        both = md["結果"] == "到着" and ma["結果"] == "到着"      # 差は両方が蚕桑まで走り切ったときだけ
        for k in ("蚕桑着の遅れ[秒]", "駅間で止まった秒", "力行エネルギー[kWh]", "ノッチの切り替え[回]", "5秒未満のノッチ操作[回]",
                  "区間途中の制動[回]", "報酬の合計"):
            a_, b_ = md.get(k), ma.get(k)
            row[f"{k}_差(DQN−ATO)"] = (round(a_ - b_, 3) if both and a_ is not None and b_ is not None
                                     and not (isinstance(a_, float) and np.isnan(a_)) and not (isinstance(b_, float) and np.isnan(b_))
                                     else np.nan)
        if job["plot"]:
            title = f"test{ci}: {desc} ／ DQN（サイクル {job['cycle']}）と既存ATO（同じ条件で走らせた運転曲線）"
            plot_compare_curve(os.path.join(job["out"], f"{job['cycle']}_{ci}_運転曲線.png"), title, dqn, ato, md, ma,
                               stations_x, secs, caption, window_m)
            foot = _interval_text("DQN    ", dqn[2]) + _interval_text("既存ATO", ato[2])
            plot_compare_diagram(os.path.join(job["out"], f"{job['cycle']}_{ci}_ダイヤ.png"),
                                 f"test{ci}: {desc} ／ ダイヤ（DQN サイクル {job['cycle']} と既存ATO）",
                                 [("DQN", COL_DQN, COL_DQN_BWD, dqn[2]), ("既存ATO", COL_ATO, COL_ATO_BWD, ato[2])],
                                 stations_x, foot, caption)
    elif job["plot"]:
        title = f"test{ci}: {desc} ／ 既存ATO（このテストケースの条件で走らせた運転曲線）"
        plot_ato_curve(os.path.join(job["out"], f"{ci}_運転曲線.png"), title, ato, ma, stations_x, secs, caption, window_m)
        HM.plot_diagram_ext(os.path.join(job["out"], f"{ci}_ダイヤ.png"), ato[2], f"test{ci}: {desc} ／ 既存ATO のダイヤ",
                            caption=caption)
    if ma["置き換えた歩[回]"]:
        notes.append(f"test{ci}: 既存ATO の操作を環境の先読みで {ma['置き換えた歩[回]']} 歩置き換えました")
    if ma["結果"] != "到着":
        notes.append(f"test{ci}: 既存ATO が {ma['結果']}")
    return row, notes


# =============================================================================
# main
# =============================================================================
def test_cases():
    """今のテストケース（apex_ymulti.TEST_CASES）。apex_ymulti は読み込むときに引数を読むので sys.argv を外して読む"""
    argv, sys.argv = sys.argv, [sys.argv[0]]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            import apex_ymulti as A
    finally:
        sys.argv = argv
    return [(i, t["desc"], t["kw"]) for i, t in enumerate(A.TEST_CASES)]


def latest_cycle(run):
    cs = sorted(int(m.group(1)) for p in glob.glob(os.path.join(run, "*_summary.json"))
                if (m := re.match(r"(\d+)_summary\.json$", os.path.basename(p))))
    return cs[-1] if cs else None


def main():
    global STD_STD_KWH
    ap = argparse.ArgumentParser(description="既存の ATO を模倣した運転曲線をテストケースごとに作り、DQN のテスト走行と比べる")
    ap.add_argument("run", nargs="?", default=None, help="比べる DQN の run（data_ymulti/<日時>_split）。省略すると既存 ATO の運転曲線だけを作る")
    ap.add_argument("cycle", nargs="?", type=int, default=None, help="サイクル（既定はテストが最後まで終わった最新）")
    ap.add_argument("--cases", nargs="+", type=int, default=None, help="ケースの番号（既定は全部）")
    ap.add_argument("--stop-mode", choices=["auto", "rough", "precise"], default="auto",
                    help="停止のモード（auto: run の run_config.json・run が無ければ rough）")
    ap.add_argument("--reward", choices=["rule", "nn"], default="rule", help="報酬の合計を採点する報酬（nn は今の本番の報酬NN・CPU）")
    ap.add_argument("--workers", type=int, default=4, help="並列の数（既定4）")
    ap.add_argument("--out", default=None, help="出力先（既定: <run>/ATOとの比較/<cycle>/ か ato_curve_ymulti/<停止のモード>/）")
    ap.add_argument("--no-plot", action="store_true", help="図を描かない（表だけ）")
    ap.add_argument("--sig-brake", type=float, default=SIG_BRAKE_KMH)
    ap.add_argument("--sig-release", type=float, default=SIG_RELEASE_KMH)
    ap.add_argument("--reaccel", type=float, default=REACCEL_KMH)
    ap.add_argument("--rise", type=float, default=RISE_KMH)
    ap.add_argument("--sig-margin", type=float, default=SIG_MARGIN_KMH)
    ap.add_argument("--repower", type=float, default=REPOWER_KMH)
    ap.add_argument("--min-power", type=float, default=MIN_POWER_S)
    a = ap.parse_args()
    settings = dict(sig_brake=a.sig_brake, sig_release=a.sig_release, reaccel=a.reaccel, rise=a.rise,
                    sig_margin=a.sig_margin, repower=a.repower, min_power_s=a.min_power)
    try:
        meta = json.load(open(os.path.join(CFG.STANDARD_CURVE_DIR, "meta.json"), encoding="utf-8"))
        STD_STD_KWH = sum(float(s["energy_kwh"]) for s in meta["sections"])
    except Exception:
        STD_STD_KWH = None

    jobs = []
    if a.run:
        run = os.path.normpath(a.run)
        cfg = json.load(open(os.path.join(run, "run_config.json"), encoding="utf-8")) if os.path.exists(os.path.join(run, "run_config.json")) else {}
        cycle = a.cycle or latest_cycle(run)
        if cycle is None:
            raise SystemExit(f"{run} にテストのまとめ（*_summary.json）がありません")
        stop_mode = cfg.get("stop_mode", "precise") if a.stop_mode == "auto" else a.stop_mode
        out = a.out or os.path.join(run, OUT_NAME, str(cycle))
        metas = sorted(glob.glob(os.path.join(run, f"{cycle}_*_meta.json")), key=lambda p: int(os.path.basename(p).split("_")[1]))
        for mp in metas:
            m = json.load(open(mp, encoding="utf-8"))
            ci = int(m["case"])
            if a.cases is not None and ci not in a.cases:
                continue
            if m.get("stop_mode") and a.stop_mode == "auto":
                stop_mode = m["stop_mode"]
            jobs.append({"ci": ci, "desc": m["desc"], "kw": m.get("kw", {}), "out": out, "cycle": cycle,
                         "log": os.path.join(run, f"{cycle}_{ci}.csv"), "plot": not a.no_plot})
        if not jobs:
            raise SystemExit(f"サイクル {cycle} のテストの記録（*_meta.json）がありません")
        label = f"run {os.path.basename(run)}・サイクル {cycle}"
    else:
        stop_mode = "rough" if a.stop_mode == "auto" else a.stop_mode
        out = a.out or os.path.join(ATO_ONLY_DIR, stop_mode)
        for ci, desc, kw in test_cases():
            if a.cases is not None and ci not in a.cases:
                continue
            jobs.append({"ci": ci, "desc": desc, "kw": kw, "out": out, "cycle": None, "log": None, "plot": not a.no_plot})
        label = "今のテストケース（apex_ymulti.TEST_CASES）"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "ATOの設定.json"), "w", encoding="utf-8") as f:
        json.dump({"ato": settings, "stop_mode": stop_mode, "reward": a.reward, "source": label,
                   "説明": "既存の ATO を模倣した運転（ato_curve_ymulti.py の説明の①〜⑤）"}, f, ensure_ascii=False, indent=2)
    print(f"{label}・{len(jobs)} ケース・停止 {stop_mode}・報酬 {a.reward}・既存ATO の設定 {settings}")
    print(f"出力先: {out}")

    rows, notes = [], []
    # spawn で起こす（--reward nn の TensorFlow や、ATO だけのときに読む apex_ymulti の TensorFlow を fork で引き継がない）
    with ProcessPoolExecutor(max(1, a.workers), mp_context=multiprocessing.get_context("spawn"),
                             initializer=_worker_init, initargs=(stop_mode, a.reward, settings)) as ex:
        for row, nt in ex.map(do_case, jobs):
            rows.append(row)
            notes += nt
            print(f"  test{row['ケース']:>2d} {row['名前']:<34s} 既存ATO {row['結果_既存ATO']}"
                  + (f"・DQN {row['結果_DQN']}" if "結果_DQN" in row else ""), flush=True)
    df = pd.DataFrame(rows).sort_values("ケース").reset_index(drop=True)
    df.to_csv(os.path.join(out, "まとめ.csv"), index=False, encoding="utf-8-sig")
    compare = "結果_DQN" in df
    if not a.no_plot:
        title = (f"DQN（{label}）と既存ATO（同じ条件で走らせた運転曲線）" if compare else f"既存ATO の運転曲線（{label}・停止 {stop_mode}）")
        plot_overview(os.path.join(out, "まとめ.png"), df, title, compare)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    cols = ["ケース", "名前"]
    for k in ("結果", "蚕桑着の遅れ[秒]", "駅間で止まった秒", "力行エネルギー[kWh]", "ノッチの切り替え[回]", "5秒未満のノッチ操作[回]"):
        cols += [f"{k}_DQN", f"{k}_既存ATO"] if compare else [f"{k}_既存ATO"]
    show = df[cols].copy()
    show.columns = [c.replace("[秒]", "").replace("[kWh]", "").replace("[回]", "").replace("_既存ATO", "_ATO") for c in cols]
    print(show.to_string(index=False))
    if notes:
        print("\n[注意]")
        for s in notes:
            print("  " + s)
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
