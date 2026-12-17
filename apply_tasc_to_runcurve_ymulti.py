# -*- coding: utf-8 -*-
"""複数駅間・山形版（羽前成田→白兎→蚕桑）の走行ログにTASC制御を後処理で適用する。

【背景】設計メモ §30・§33
    実車の停止位置制御はTASC（自動列車停止位置制御装置）が担うため、DQNに停止まで
    学習させる必要はない。しかしTASCを学習ループに入れると、TASC作動中は3行動が
    すべて同じ結果になり、Q学習のmax演算子が過大評価を累積してQ値が膨張し方策が破綻する。
    そこで**学習ループにはTASCを入れず、学習後の走行ログにだけ後処理で適用する**。

【既存 apply_tasc_to_runcurve.py との違い】
    既存版は単一区間（environment2・観測30次元・駅1つ・列名 raw_speed/action）専用で、
    `data_ymulti/` のログ（107列・列名 current_speed/current_notch・2区間・停車フェーズ）には
    そのまま使えない。本スクリプトは既存版を**一切変更せず**別ファイルとして用意したもので、
    次の3点が複数駅間版に固有の処理になる。
      ① **区間ごとにTASCを接ぎ木する**（白兎への接近と蚕桑への接近の2回）
      ② **駅停車フェーズを保持する**（停車時間はエージェントの判断そのものなので変えない。
         TASCで到着時刻がずれた分だけ以降の時刻を平行移動する）
      ③ **先行列車がいる区間では、CBTC停止限界が駅より手前にある間は引き継がない**
         （信号で駅の手前に停まるべき場面でTASCが駅まで走らせてしまうのを防ぐ）

【制動パターン】
    `brake_curve_ymulti.get_brake_curve()`（駅から実勾配・実曲線で逆積分した制動曲線）を
    そのまま使う。先行列車生成でも同じ曲線を使っており停止位置誤差は数cm。

【使い方】
    uv run python apply_tasc_to_runcurve_ymulti.py data_ymulti/<run> <cycle>
    uv run python apply_tasc_to_runcurve_ymulti.py data_ymulti/<run>            # cycle省略=最新
    uv run python apply_tasc_to_runcurve_ymulti.py data_ymulti/<run> <cycle> --cases 0 4 22
    uv run python apply_tasc_to_runcurve_ymulti.py data_ymulti/<run> --cycles 8000 16000 32000
    uv run python apply_tasc_to_runcurve_ymulti.py --csv data_ymulti/<run>/32000_0.csv

【出力】 `<run>/TASC制御/`
    <cycle>_<ci>_tasc.csv      … 上書き後の走行ログ（本編と同一107列 + source列）
    <cycle>_<ci>_tasc.png      … 運転曲線（上書き前のDQN曲線を灰色破線で重ね描き）
    <cycle>_<ci>_tasc_diagram.png … 時刻-位置ダイアグラム
    <cycle>_summary_tasc.json  … そのcycleの全ケースの引き継ぎ情報・停止位置誤差
"""

import argparse
import csv
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")

import config_ymulti as CFG
import reward_features_ymulti as rf
import runcurve_plot_ymulti as rcp
from actions import Actions
from train import Train
import generate_standard_curve as _gsc   # 引張力・車両重量（読み取り専用）
from brake_curve_ymulti import get_brake_curve
from environment_ymulti import EnvironmentYMulti

TASC_SUB_DT = 0.01        # TASC作動中の制御周期[s]（train.pyの積分刻みと同じ下限）
HOLD_DT = 0.1             # 引き継ぎ後〜パターン到達までの制御周期[s]
CSV_DT = 0.1              # CSVに書き出す間隔[s]（環境の駅前 time_step と同じ）
SPEED_LIMIT_MARGIN = 0.1  # 制限速度・信号現示に対する力行の停止余裕[km/h]
STALL_SPEED = 5.0         # これを下回ったら駅間停車を避けるため力行に切り替える[km/h]
MIN_TAIL_SPEED = 3.0      # 「最後の制動の開始点」を探すとき末尾の停車部分を飛ばす閾値[km/h]
MIN_ENGAGE_SPEED = 10.0   # これ未満での「パターン到達」は引き継ぎとみなさない[km/h]
EXTEND_BACK_M = 600.0     # パターンに届かない場合に遡る最大距離[m]

NOTCH_FROM_STR = {"力行（加速）中": int(Actions.acceleration),
                  "ブレーキ（減速）中": int(Actions.deceleration),
                  "惰行中": int(Actions.coasting)}
ACTION_NAMES = {0: "惰行", 1: "力行", 2: "制動"}


# =====================================================================================
# ログの読み込みとブロック分割
# =====================================================================================
def load_case(csv_path):
    """Tester出力CSV（data_ymulti形式）を読み、列辞書と軌跡の配列を返す。"""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r and any(x != "" for x in r)]
    col = {name: i for i, name in enumerate(header)}
    need = ("time", "section", "position", "current_speed", "current_notch", "is_dwelling")
    missing = [k for k in need if k not in col]
    if missing:
        raise ValueError(f"data_ymulti形式のログではありません（列 {missing} が無い）: {csv_path}")

    tr = {
        "time": [float(r[col["time"]]) for r in rows],
        "section": [int(float(r[col["section"]])) for r in rows],
        "position": [float(r[col["position"]]) for r in rows],
        "speed": [float(r[col["current_speed"]]) for r in rows],
        "notch": [NOTCH_FROM_STR.get(r[col["current_notch"]], int(Actions.coasting)) for r in rows],
        "dwell": [float(r[col["is_dwelling"]]) >= 0.5 for r in rows],
        "dwell_elapsed": [float(r[col["dwell_elapsed"]]) for r in rows],
        "mode": [r[col["mode"]] for r in rows],
    }
    return header, col, rows, tr


def split_blocks(tr):
    """走行ログを (走行 / 停車) のブロックへ分ける。

    区間・停車フェーズの境目は `section` と `is_dwelling` の組が変わる点。
    到着行（停止窓に入った行）は `_enter_dwell()` の**前**に生成されるので走行ブロック側に入り、
    発車行は `_leave_dwell()` の**前**なので停車ブロック側に入る（環境の実装と一致）。
    """
    blocks = []
    for i in range(len(tr["time"])):
        key = (tr["section"][i], tr["dwell"][i])
        if not blocks or blocks[-1]["key"] != key:
            blocks.append({"key": key, "kind": "dwell" if tr["dwell"][i] else "run",
                           "section": tr["section"][i], "i0": i, "i1": i + 1})
        else:
            blocks[-1]["i1"] = i + 1
    return blocks


# =====================================================================================
# 先行列車・許容速度
# =====================================================================================
def sync_env_to(env, t, position=None, speed=None):
    """envを時刻t（必要なら位置・速度も）へ流し込む。先行列車も同じ時刻へ同期する。"""
    env.t = t
    if position is not None:
        env.train.set_states(0.0 if speed is None else speed, position)
    env._sync_forward(0.0)


def allowed_speed(env, t, position, speed):
    """その時刻・位置における許容速度[km/h]（路線の制限速度とCBTC現示の低い方）。"""
    sync_env_to(env, t, position, speed)
    return min(env.current_speed_limit, env.cbtc_signal_speed)


def station_is_binding(env, t, station):
    """時刻tにおいて「駅が停止目標になっている」か（CBTC停止限界が駅以遠にあるか）。

    先行列車が次駅に停まっている間は停止限界が駅より手前にあるので、そこでTASCへ
    引き継ぐと駅まで走って追突する。引き継ぎ判定にこの条件を掛ける。
    """
    sync_env_to(env, t)
    fp = env.fowerd_train_position
    if fp is None:
        return True
    return (fp - CFG.CBTC_HEAD_MARGIN_KM) >= station - 1e-9


# =====================================================================================
# 引き継ぎ点の決定
# =====================================================================================
def find_splice_index(env, tr, i0, i1, bc, station, back_m=EXTEND_BACK_M):
    """走行ブロック [i0, i1) の中でTASCへ引き継ぐ**絶対index**と理由を返す。

      1. **pattern** … DQNの軌跡が制動パターンに最初に到達した点＝実車のTASC作動点。
         記録は巡航中1秒刻みなので、到達を検知した点は既にパターンを最大19m
         行き過ぎている可能性がある（69km/hで1秒＝19.2m）。制動は最大減速なので
         行き過ぎは回復できないため、1つ手前（まだパターンの下）から再現する。
         停止直前（MIN_ENGAGE_SPEED未満）は自列車も制動パターンも0へ収束するので
         必ず「到達」してしまう。ここを引き継ぎ点にしても意味がないため除外する。
      2. **extend** … パターンに一度も届かない（早く減速しすぎた）場合は、
         駅から `back_m` 以内で**最後の速度ピーク**（そこから駅まで速度が二度と上回らない点）
         まで遡る。ここから先はDQNが自力で停止制御をしていた区間なので、TASCに委ねる。
         その時点で駅がまだ停止目標でなければ（先行が次駅に在線）、そのあと駅が停止目標になった最初の点から引き継ぐ（2026-10-16）。

    いずれも「駅が停止目標になっている」時刻に限る（先行が次駅に居座っている間は引き継がない）。
    """
    pos, spd, notch, times = tr["position"], tr["speed"], tr["notch"], tr["time"]
    for i in range(i0, i1):
        if pos[i] >= station:
            break
        if spd[i] < MIN_ENGAGE_SPEED:
            continue
        if spd[i] >= bc.speed_at(pos[i]) and station_is_binding(env, times[i], station):
            return max(i - 1, i0), "pattern"

    # --- パターンに達していない → 駅から back_m 以内の最後の速度ピークまで遡る ---
    cand = [i for i in range(i0, i1)
            if 0.0 < (station - pos[i]) * 1000.0 <= back_m and spd[i] >= MIN_TAIL_SPEED]
    if cand:
        run_max = -1.0
        peak = cand[-1]
        for i in reversed(cand):
            if spd[i] >= run_max:
                run_max = spd[i]
                peak = i
        if station_is_binding(env, times[peak], station):
            return peak, "extend"
        # 【2026-10-16】速度の山の時点ではまだ先行が次駅にいて（停止限界が駅の手前）、そのあと先行が出て駅が止まる目標に
        # なったなら、その最初の点から引き継ぐ。以前はここで引き継がず、DQN が早めに制動して止まった停止がそのまま残っていた
        # （ざっくり停止の検証で、制動の開始点を補正しない場合に駅への接近76回のうち51回）
        for i in cand:
            if i > peak and station_is_binding(env, times[i], station):
                return i, "extend"
    return None, "skip"


def choose_hold_notch(env, station, bc, p0, v0, t0, dqn_notch):
    """引き継ぎ点からパターンに達するまで保持するノッチを決める。

    既定はDQNがその時点で使っていたノッチ（制動なら「制動を始める直前の行動」の意図で惰行）。
    ただしそのまま走ってもパターンに届かない（＝TASCが作動しないまま駅に着いてしまう）場合は
    **力行**に切り替える。既存版が「速度ピークまで遡って力行を延長し制限速度を超過した」不具合を
    避けつつ、遅すぎる接近では実車と同じく「パターンまで加速して待つ」挙動を再現するため。
    """
    hold = int(dqn_notch)
    if hold == int(Actions.deceleration):
        hold = int(Actions.coasting)
    tr = Train(station, p0, v0, env.wc)
    guard = 0
    while tr.position < station and guard < 20000:
        guard += 1
        if tr.speed >= bc.speed_at(tr.position + (tr.speed / 3600.0) * HOLD_DT):
            return hold, False        # 届く → そのままでよい
        if tr.speed <= 0.5:
            break
        tr.step(Actions(hold), HOLD_DT)
    if hold == int(Actions.acceleration):
        return hold, False
    return int(Actions.acceleration), True


# =====================================================================================
# TASC区間の再シミュレーション
# =====================================================================================
def simulate_tasc_tail(env, station, bc, p0, v0, hold_notch, t0, v_hold=None):
    """(p0, v0, t0) から「パターン到達まで hold_notch を継続 → TASC制動で停止」を再現する。

    延長中の安全弁は既存版と同じ2つ。
      ・速度超過の防止: 力行は「路線の制限速度」と「CBTC現示」の低い方を超えない範囲でのみ許す
      ・駅間停車の防止: 惰行を続けて失速する場合（上り勾配）は力行へ切り替える

    戻り値: dict(times, positions, speeds, actions, csv_mark, engage_speed, hold_notch)
    """
    tr = Train(station, p0, v0, env.wc)
    out = {"times": [], "positions": [], "speeds": [], "actions": [], "csv_mark": []}
    t = t0
    engaged = False
    engage_speed = None
    next_csv_t = t0
    guard = 0
    while tr.speed > 0.001 and guard < 400000:
        guard += 1
        if not engaged:
            # 次ステップで通り過ぎる分を先読みして判定する（遅れると制動では回復できない）
            x_next = tr.position + (tr.speed / 3600.0) * HOLD_DT
            if tr.speed >= bc.speed_at(x_next) or tr.position >= station:
                engaged = True
                engage_speed = tr.speed
        if engaged:
            # TASC: パターンを上回れば制動、下回れば惰行
            a = Actions.deceleration if tr.speed >= bc.speed_at(tr.position) else Actions.coasting
            dt = TASC_SUB_DT
        else:
            a = Actions(hold_notch)
            lim = allowed_speed(env, t, tr.position, tr.speed)
            if v_hold is not None:
                lim = min(lim, v_hold)      # 標準運転曲線の定速保持速度を超えて加速しない
            if a == Actions.acceleration and tr.speed >= lim - SPEED_LIMIT_MARGIN:
                a = Actions.coasting                                   # 速度超過の防止
            elif a != Actions.acceleration and tr.speed < STALL_SPEED \
                    and tr.speed < lim - SPEED_LIMIT_MARGIN:
                a = Actions.acceleration                               # 駅間停車の防止
            dt = HOLD_DT
        mark = t >= next_csv_t - 1e-9
        if mark:
            next_csv_t = t + CSV_DT
        out["times"].append(t); out["positions"].append(tr.position)
        out["speeds"].append(tr.speed); out["actions"].append(int(a)); out["csv_mark"].append(mark)
        tr.step(a, dt)
        t += dt
    out["times"].append(t); out["positions"].append(tr.position)
    out["speeds"].append(0.0); out["actions"].append(int(Actions.deceleration))
    out["csv_mark"].append(True)
    out["engage_speed"] = engage_speed
    out["hold_notch"] = int(hold_notch)
    out["stop_error_m"] = (out["positions"][-1] - station) * 1000.0
    return out


def station_name(k):
    """STATION_INDICES 上の k 番目の駅の日本語名（Station.csvはローマ字表記のため）。"""
    try:
        return CFG.STATION_NAMES_JA[CFG.STATION_INDICES[k]]
    except Exception:
        return str(k)


def section_v_hold(env, section):
    """区間の標準運転曲線の定速保持速度[km/h]（＝v_stdの最大値）。力行延長の上限に使う。"""
    a = env.stations[section]["position"]
    b = env.stations[section + 1]["position"]
    n = 200
    return max(env.v_std_table.v_std(section, a + (b - a) * i / n) for i in range(n + 1))


# =====================================================================================
# 行の生成（envへ状態を流し込んで本編と同一定義の生状態を作る）
# =====================================================================================
class RowWriter:
    """上書き後の走行ログを本編と同じ107列で組み立てる。"""

    def __init__(self, env, header, col, src_rows, n_obs):
        self.env = env
        self.header = list(header) + ["source"]
        self.col = col
        self.src_rows = src_rows
        self.n_obs = n_obs
        self.rows = []
        self.curve = {"t": [], "p": [], "v": [], "mode": [], "delay": []}
        # 指標（ノッチ切替・エネルギー）用の系列。CSVに書く解像度（0.1〜1.0秒）で持つ
        self.series = []
        self._prev_t = None
        self._last_mode = "normal"
        self._last_delay = 0.0

    def emit(self, t, position, speed, notch, source, src_index=None, plot_only=False):
        """1ステップ分を記録する。

        plot_only=True の点は運転曲線の描画にだけ使う（TASC区間は0.01秒刻みで
        1万点規模になるため、生状態の再構成はCSVに書く0.1秒刻みの点だけに限る）。
        """
        env = self.env
        if plot_only:
            self.curve["t"].append(t); self.curve["p"].append(position)
            self.curve["v"].append(speed); self.curve["mode"].append(self._last_mode)
            self.curve["delay"].append(self._last_delay)
            return
        dt = 0.0 if self._prev_t is None else max(0.0, t - self._prev_t)
        self._prev_t = t
        env.t = t
        env.train.set_states(speed, position)
        env._sync_forward(0.0)
        action_enum = Actions(notch)
        # 【2026-10-09】ノッチの履歴は状態を記録する前に更新する（environment_ymulti の修正と同じ順番）
        env._update_notch_history(action_enum, dt)
        raw = env._build_raw_state(action_enum)
        raw["mode"] = mode = rf.decide_mode(raw)
        self._last_mode = mode

        self._last_delay = float(raw.get("total_delay") or 0.0)
        self.curve["t"].append(t); self.curve["p"].append(position)
        self.curve["v"].append(speed); self.curve["mode"].append(mode)
        self.curve["delay"].append(self._last_delay)
        self.series.append(dict(t=t, pos=position, v=speed, notch=int(notch),
                                sec=int(env.section), dwell=bool(env.is_dwelling),
                                src=source, dt=dt))
        row = [raw.get(c, "") for c in rf.RAW_COLS]
        # Q値・報酬はDQNが実際に出した値をそのまま持ち回る（TASC区間は空欄）
        tail = ["", "", "", "", ""]
        obs = [""] * self.n_obs
        if src_index is not None:
            s = self.src_rows[src_index]
            tail = [s[self.col[k]] for k in ("q_coasting", "q_acceleration", "q_deceleration",
                                             "step_reward", "llm_reward")]
        try:
            obs = [f"{v:.6f}" for v in env.normalized_state]
        except Exception:
            pass
        self.rows.append(row + tail + obs + [source])

    def emit_dwell(self, t, dwell_elapsed, notch, source, src_index):
        """停車中の1ステップ。位置・速度は駅・0km/hのまま、停車経過だけ進める。"""
        env = self.env
        env.dwell_elapsed = dwell_elapsed
        self.emit(t, env.position, 0.0, notch, source, src_index)


# =====================================================================================
# 走行指標（グラフ下部に併記する）
# =====================================================================================
def _std_curve_meta():
    """標準運転曲線の meta.json（区間ごとの力行エネルギー等）。無ければ None。"""
    p = os.path.join(CFG.STANDARD_CURVE_DIR, "meta.json")
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def _energy_kwh(series):
    """力行仕事[kWh]。`generate_standard_curve` と同一の式で積算する。

        力行仕事[J] = 引張力[kgf/t] × 重量[t] × g × 速度[m/s] × 時間[s]

    標準運転曲線は0.01秒刻みで積分しているが、ここは走行ログの刻み（0.1〜1.0秒）
    なので厳密には粗い。比較の基準として使える程度の精度。
    """
    j = 0.0
    for r in series:
        if r["notch"] != int(Actions.acceleration) or r["dt"] <= 0.0:
            continue
        j += (_gsc.tractive_force(r["v"]) * _gsc.TRAIN_WEIGHT * _gsc.GRAVITY
              * (r["v"] / 3.6) * r["dt"])
    return j / 3.6e6


def _notch_changes(series):
    """ノッチ切替回数。全体と、DQN区間／TASC区間の内訳を返す。"""
    tot = dqn = tasc = 0
    for a, b in zip(series, series[1:]):
        if a["dwell"] or b["dwell"]:
            continue                       # 停車中の「発車／待機」は運転操作ではないので数えない
        if a["notch"] != b["notch"]:
            tot += 1
            if b["src"] == "TASC":
                tasc += 1
            else:
                dqn += 1
    return tot, dqn, tasc


def build_footer(w, events, meta):
    """グラフ下部に並べる指標の行を作る。"""
    ser = w.series
    sched_arr = CFG.scheduled_arrival_times()
    sched_dep = CFG.scheduled_departure_times()
    L = []

    # --- 到着・出発（遅延つき）---
    a_parts, d_parts = [], []
    for k in range(1, len(CFG.STATION_INDICES)):
        t = events["arrive"].get(k)
        if t is None:
            continue
        a_parts.append(f"{station_name(k)} {t:6.1f}s({t - sched_arr[k]:+.1f})")
    for k in range(0, len(CFG.STATION_INDICES) - 1):
        t = events["depart"].get(k)
        if t is None:
            continue
        base = sched_dep[k]
        d_parts.append(f"{station_name(k)} {t:6.1f}s({t - base:+.1f})")
    if a_parts:
        L.append("到着時刻[標準からの遅延]  " + " / ".join(a_parts))
    if d_parts:
        L.append("出発時刻[標準からの遅延]  " + " / ".join(d_parts))

    # --- 停車時間 ---
    if events["dwell"]:
        L.append("駅停車時間                " + " / ".join(
            f"{station_name(k)} {v:.0f}s（標準{CFG.STD_DWELL:.0f}s・{v - CFG.STD_DWELL:+.0f}s）"
            for k, v in sorted(events["dwell"].items())))

    # --- 停止位置誤差 ---
    if events["stop_err"]:
        L.append("停止位置誤差              " + " / ".join(
            f"{station_name(k)} {v:+.2f}m" for k, v in sorted(events["stop_err"].items())))

    # --- ノッチ切替 ---
    tot, dqn, tasc = _notch_changes(ser)
    per_sec = []
    for sec in (0, 1):
        sub = [r for r in ser if r["sec"] == sec and not r["dwell"]]
        c = sum(1 for a, b in zip(sub, sub[1:]) if a["notch"] != b["notch"])
        if sub:
            per_sec.append(f"区間{sec} {c}回")
    L.append(f"ノッチ切替回数            合計 {tot}回（DQN区間 {dqn} / TASC区間 {tasc}）"
             + ("　" + " / ".join(per_sec) if per_sec else ""))

    # --- 力行エネルギー ---
    # 【重要】標準運転曲線との比較は**走り切った区間だけ**で取る。
    # 途中で終わったログ（白兎でオーバーラン等）を通算の標準値と比べると不当に低く見える。
    e = _energy_kwh(ser)
    done_secs = sorted({r["sec"] for r in ser if not r["dwell"]}
                       & {k - 1 for k in events["arrive"]})
    sm = _std_curve_meta()
    if sm and done_secs:
        std = {x["section"]: x.get("energy_kwh", 0.0) for x in sm.get("sections", [])}
        es = sum(std.get(k, 0.0) for k in done_secs)
        per = []
        for k in done_secs:
            sub = [r for r in ser if r["sec"] == k and not r["dwell"]]
            per.append(f"区間{k} {_energy_kwh(sub):.3f}/{std.get(k, 0.0):.3f}")
        rng = "＋".join(f"区間{k}" for k in done_secs)
        L.append(f"力行エネルギー            {e:.3f} kWh"
                 f"（標準運転曲線の{rng} {es:.3f} kWh・{(e / es - 1.0) * 100:+.1f}%）"
                 + ("　" + " / ".join(per) if len(per) > 1 else ""))
    else:
        L.append(f"力行エネルギー            {e:.3f} kWh（区間を走り切っていないため標準との比較なし）")
    return L


# =====================================================================================
# 1テストケースの処理
# =====================================================================================
def build_env(meta):
    """meta.json の kw でテストケースを再現した環境を返す（報酬NNは読まない）。"""
    # 停止のモード（2026-10-16〜の記録にある。無ければ従来の precise）。ざっくり停止の走行は駅手前も1.0秒刻み
    env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule",
                            stop_mode=meta.get("stop_mode", "precise"))
    kw = dict(meta.get("kw") or {})
    env.reset(**kw)
    return env


def process_case(csv_path, run_dir, out_dir, quiet=False, back_m=EXTEND_BACK_M):
    base = os.path.splitext(os.path.basename(csv_path))[0]
    m = re.match(r"^(.*)_(\d+)$", base)
    cycle_name, ci = (m.group(1), int(m.group(2))) if m else (base, 0)

    meta_path = os.path.join(run_dir, f"{base}_meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}

    header, col, src_rows, tr = load_case(csv_path)
    if len(src_rows) < 5:
        return None
    n_obs = sum(1 for h in header if h.startswith("obs_"))
    env = build_env(meta)
    blocks = split_blocks(tr)
    w = RowWriter(env, header, col, src_rows, n_obs)

    goal = bool(meta.get("goal")) if meta else True
    t_shift = 0.0
    splices = []
    # グラフ下部に併記する指標のためのイベント記録
    events = {"arrive": {}, "depart": {}, "dwell": {}, "stop_err": {}}

    for bi, blk in enumerate(blocks):
        i0, i1 = blk["i0"], blk["i1"]
        if blk["kind"] == "dwell":
            # --- 停車フェーズ: 停車時間はエージェントの判断なので変えない ---
            for i in range(i0, i1):
                w.emit_dwell(tr["time"][i] + t_shift, tr["dwell_elapsed"][i],
                             tr["notch"][i], "DQN", i)
            events["dwell"][blk["section"]] = float(tr["dwell_elapsed"][i1 - 1])
            # 最終行が発車行（力行）なら発車させる
            if tr["notch"][i1 - 1] == int(Actions.acceleration) or \
                    (i1 < len(tr["time"]) and not tr["dwell"][i1]):
                env.t = tr["time"][i1 - 1] + t_shift
                env._leave_dwell()
            continue

        # --- 走行フェーズ ---
        events["depart"].setdefault(blk["section"], float(tr["time"][i0] + t_shift))
        station = env.arrival_station["position"]
        has_dwell_after = (bi + 1 < len(blocks) and blocks[bi + 1]["kind"] == "dwell")
        reached = max(tr["position"][i0:i1]) >= station - 0.05
        # 駅の手前で終わった区間（運転見合わせ・タイムオーバー）はTASCを掛けずそのまま残す。
        # **オーバーランで失敗した区間には掛ける**（停止位置制御はまさにTASCの担当範囲であり、
        #  「TASCがあれば正しく停まれたか」を見るのが本スクリプトの目的のため）。
        apply_tasc = has_dwell_after or reached

        b, reason = (find_splice_index(env, tr, i0, i1, get_brake_curve(station), station,
                                       back_m=back_m)
                     if apply_tasc else (None, "skip"))
        if b is None:
            for i in range(i0, i1):
                w.emit(tr["time"][i] + t_shift, tr["position"][i], tr["speed"][i],
                       tr["notch"][i], "DQN", i)
            splices.append({"section": blk["section"], "reason": reason,
                            "station": station_name(blk["section"] + 1)})
            if reached:
                events["arrive"][blk["section"] + 1] = float(tr["time"][i1 - 1] + t_shift)
                events["stop_err"][blk["section"] + 1] = \
                    float((tr["position"][i1 - 1] - station) * 1000.0)
            continue

        for i in range(i0, b):
            w.emit(tr["time"][i] + t_shift, tr["position"][i], tr["speed"][i],
                   tr["notch"][i], "DQN", i)

        bc = get_brake_curve(station)
        hold, boosted = choose_hold_notch(env, station, bc, tr["position"][b], tr["speed"][b],
                                          tr["time"][b] + t_shift,
                                          tr["notch"][b - 1] if b > i0 else int(Actions.coasting))
        tail = simulate_tasc_tail(env, station, bc,
                                  tr["position"][b], tr["speed"][b], hold,
                                  tr["time"][b] + t_shift, v_hold=section_v_hold(env, blk["section"]))
        for k in range(len(tail["times"])):
            w.emit(tail["times"][k], tail["positions"][k], tail["speeds"][k],
                   tail["actions"][k], "TASC", None, plot_only=not tail["csv_mark"][k])

        t_shift = tail["times"][-1] - tr["time"][i1 - 1]
        events["arrive"][blk["section"] + 1] = float(tail["times"][-1])
        events["stop_err"][blk["section"] + 1] = float(tail["stop_error_m"])
        splices.append({"section": blk["section"], "station": station_name(blk["section"] + 1),
                        "reason": reason, "engage_speed": tail["engage_speed"],
                        "hold_notch": ACTION_NAMES.get(tail["hold_notch"], "?"),
                        "hold_boosted": boosted,
                        "splice_dist_m": (station - tr["position"][b]) * 1000.0,
                        "stop_error_m": tail["stop_error_m"],
                        "dqn_stop_error_m": (tr["position"][i1 - 1] - station) * 1000.0,
                        "arrival_shift_s": t_shift})
        # 中間駅なら停車フェーズへ遷移（環境の _enter_dwell と同じ手順）
        if has_dwell_after:
            env.t = tail["times"][-1]
            env.train.set_states(0.0, tail["positions"][-1])
            env._enter_dwell()

    # ---------------- 出力 ----------------
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{base}_tasc.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        cw = csv.writer(f)
        cw.writerow(w.header)
        cw.writerows(w.rows)

    station_positions = [s["position"] for s in env.stations]
    limit_sections = env.train.track.get_front_sections(station_positions[0], station_positions[-1])
    secs, p = [], station_positions[0]
    for s in limit_sections:
        secs.append({"start": p, "distance": s["distance"], "speed_limit": s["speed_limit"]})
        p += s["distance"]

    last = splices[-1] if splices else {}
    err = last.get("stop_error_m")
    dqn_err = last.get("dqn_stop_error_m")
    last_pos = w.curve["p"][-1]
    if abs(last_pos - station_positions[-1]) < 0.05:
        when = (f"到着 {w.curve['t'][-1]:.0f}s"
                f"（標準 {CFG.total_scheduled_time():.0f}s／DQN {tr['time'][-1]:.0f}s）")
    else:
        # 終端まで走り切っていないログ（オーバーラン失敗・運転見合わせなど）
        name = station_name(min(range(len(env.stations)),
                                 key=lambda k: abs(env.stations[k]["position"] - last_pos)))
        when = f"{name}で終了 {w.curve['t'][-1]:.0f}s（DQNの終了事由: {meta.get('reason') or '—'}）"
    stop_txt = "-" if err is None else \
        f"{err:+.2f}m" + ("" if dqn_err is None else f"（DQN {dqn_err:+.2f}m）")
    title = f"[TASC] {meta.get('desc', base)} / {when} / 停止誤差 {stop_txt}"
    # グラフ下部に書くテストケースの説明（2026-10-29 利用者の依頼）
    caption = (rcp.case_caption(meta.get("case", ci), meta["desc"], meta.get("kw")) if meta.get("desc") else None)

    rcp.plot_run_curve(os.path.join(out_dir, f"{base}_tasc.png"),
                       w.curve["p"], w.curve["v"],
                       w.curve["mode"],     # 実際に適用されたモードで塗る（2026-10-13）
                       station_positions, secs, title,
                       compare=(tr["position"], tr["speed"]), compare_label="上書き前（DQN）",
                       footer=build_footer(w, events, meta), caption=caption)
    f_times, f_positions = [], []
    if env.fowerd_train_controls:
        for t in w.curve["t"]:
            sync_env_to(env, t)
            f_times.append(t); f_positions.append(env.fowerd_train.position)
    rcp.plot_diagram(os.path.join(out_dir, f"{base}_tasc_diagram.png"),
                     w.curve["t"], w.curve["p"], station_positions, title,
                     f_times or None, f_positions or None, caption=caption)

    tot_nc, dqn_nc, tasc_nc = _notch_changes(w.series)
    info = {"case": ci, "desc": meta.get("desc", ""), "goal": goal,
            "arrive": events["arrive"], "depart": events["depart"],
            "dwell": events["dwell"], "stop_err": events["stop_err"],
            "notch_changes": tot_nc, "energy_kwh": round(_energy_kwh(w.series), 4),
            "failed": bool(meta.get("failed")), "suspended": bool(meta.get("suspended")),
            "rows": len(w.rows), "arrival_t": w.curve["t"][-1],
            "dqn_arrival_t": tr["time"][-1], "splices": splices}
    if not quiet:
        head = f"  {base:>16s} {meta.get('desc', ''):<26s}"
        if not splices:
            print(head + " : TASC適用なし")
        for s in splices:
            if s.get("reason") == "skip":
                print(head + f" : 区間{s['section']}→{s['station']} 引き継ぎなし"
                             f"（駅に接近しないまま終了／先行が次駅に在線）")
            else:
                eng = s.get("engage_speed")
                print(head + f" : 区間{s['section']}→{s['station']} "
                             f"引き継ぎ={s['reason']:7s} 残{s['splice_dist_m']:7.1f}m "
                             f"延長ノッチ={s['hold_notch']}{'*' if s.get('hold_boosted') else ' '} "
                             f"作動速度={'-' if eng is None else f'{eng:5.1f}'}km/h "
                             f"停止誤差 DQN{s['dqn_stop_error_m']:+6.2f}m → "
                             f"TASC{s['stop_error_m']:+6.2f}m")
            head = " " * len(head)
    return info


# =====================================================================================
# バッチ処理
# =====================================================================================
def list_cycles(run_dir):
    cycles = set()
    for p in glob.glob(os.path.join(run_dir, "*_*.csv")):
        m = re.match(r"^(\d+)_(\d+)$", os.path.splitext(os.path.basename(p))[0])
        if m:
            cycles.add(int(m.group(1)))
    return sorted(cycles)


def process_cycle(run_dir, cycle, cases, out_root, quiet=False, back_m=EXTEND_BACK_M):
    paths = sorted(glob.glob(os.path.join(run_dir, f"{cycle}_*.csv")),
                   key=lambda p: int(re.search(r"_(\d+)\.csv$", p).group(1)))
    paths = [p for p in paths if re.search(r"_(\d+)\.csv$", p)]
    if cases is not None:
        paths = [p for p in paths if int(re.search(r"_(\d+)\.csv$", p).group(1)) in cases]
    if not paths:
        print(f"[TASC] cycle {cycle} のテストケースCSVが見つかりません: {run_dir}")
        return []
    print(f"[TASC] {run_dir} cycle={cycle} テストケース{len(paths)}件")
    infos, errs = [], []
    for p in paths:
        try:
            info = process_case(p, run_dir, out_root, quiet=quiet, back_m=back_m)
        except Exception as ex:
            print(f"  {os.path.basename(p)} : 失敗 {type(ex).__name__}: {ex}")
            continue
        if info is None:
            continue
        infos.append(info)
        for s in info["splices"]:
            if s.get("stop_error_m") is not None:
                errs.append(abs(s["stop_error_m"]))
    with open(os.path.join(out_root, f"{cycle}_summary_tasc.json"), "w", encoding="utf-8") as f:
        json.dump(infos, f, ensure_ascii=False, indent=2)
    if errs:
        print(f"[TASC] cycle={cycle} 完了: 停止 {len(errs)}回 "
              f"誤差 平均{sum(errs) / len(errs) * 100:.1f}cm 最大{max(errs) * 100:.1f}cm")
    return infos


def main():
    ap = argparse.ArgumentParser(
        description="複数駅間・山形版のDQN走行ログにTASC制御を適用して運転曲線とCSVを出力する")
    ap.add_argument("run", nargs="?", help="学習フォルダ（例: data_ymulti/20260903041216）")
    ap.add_argument("cycle", nargs="?", help="cycle番号（省略時は最新cycle）")
    ap.add_argument("--cycles", nargs="*", type=int, default=None,
                    help="複数のcycleをまとめて処理する（例: --cycles 8000 16000 32000）")
    ap.add_argument("--every", type=int, default=None,
                    help="この間隔のcycleをすべて処理する（例: --every 8000）")
    ap.add_argument("--cases", nargs="*", type=int, default=None,
                    help="処理するテストケース番号（既定: 全ケース）")
    ap.add_argument("--csv", default=None, help="単一のログCSVだけを処理する")
    ap.add_argument("--out", default=None, help="出力先（既定: <run>/TASC制御）")
    ap.add_argument("--back", type=float, default=EXTEND_BACK_M,
                    help=f"制動パターンに届かない場合に遡る最大距離[m]（既定 {EXTEND_BACK_M:.0f}）")
    ap.add_argument("--quiet", action="store_true", help="1件ごとの明細を出さない")
    args = ap.parse_args()

    if args.csv:
        run_dir = os.path.dirname(os.path.abspath(args.csv))
        out_root = args.out or os.path.join(run_dir, "TASC制御")
        os.makedirs(out_root, exist_ok=True)
        print(f"[TASC] 単一ファイル: {args.csv}")
        process_case(args.csv, run_dir, out_root, back_m=args.back)
        print(f"[TASC] → {out_root}")
        return

    if not args.run:
        ap.error("学習フォルダを指定してください（または --csv）")
    run_dir = args.run.rstrip("/\\")
    if not os.path.isdir(run_dir):
        raise SystemExit(f"学習フォルダがありません: {run_dir}")
    avail = list_cycles(run_dir)
    if not avail:
        raise SystemExit(f"テストケースCSVが見つかりません: {run_dir}")

    if args.cycles:
        cycles = [c for c in args.cycles if c in avail] or args.cycles
    elif args.every:
        cycles = [c for c in avail if c % args.every == 0] or [avail[-1]]
        if avail[-1] not in cycles:
            cycles.append(avail[-1])
    elif args.cycle:
        cycles = [int(args.cycle)]
    else:
        cycles = [avail[-1]]

    out_root = args.out or os.path.join(run_dir, "TASC制御")
    os.makedirs(out_root, exist_ok=True)
    for c in cycles:
        process_cycle(run_dir, c, set(args.cases) if args.cases is not None else None,
                      out_root, quiet=args.quiet, back_m=args.back)
    print(f"[TASC] 出力先: {out_root}")


if __name__ == "__main__":
    main()
