# -*- coding: utf-8 -*-
"""
複数列車のシミュレータ（マルチエージェント化 M0・2026-11-16・利用者の依頼・`docs_マルチエージェント_設計.md` §4）。

山形の羽前成田→白兎→蚕桑（今の2区間）を3〜4本、または5駅（YMULTI_ROUTE=ext5・→鮎貝→四季の郷。2026-11-25〜）を5本前後の列車が同時に走る。各列車は1秒ごとに同時に動く（ヤコビ型の同時更新。設計図 §4.2）:

  1. 全列車が時刻 T の観測で行動を決める（前後の列車は時刻 T の状態で見る）
  2. 全列車が自分だけ1秒動く（列車の運動は自分のノッチだけで決まる）
  3. 全列車が時刻 T+1 の前後の列車で、生の状態・報酬・失敗・到着を作る

実装は「前の列車から順に、決めて動かす」を回し、前後の列車は**その列車が見たい時刻の状態**（`Unit.state_at`）を読む。
各列車は動くたびに時刻つきの状態を公開するので、前の列車がもう T+1 に動いていても、後ろの列車は T の状態を読める
（DQN の観測は単独版と同じく前後とも T）。ルール貪欲（お手本）だけは、各ノッチを1歩試すときに前の列車の T+1 を読む（設計図 §4.6）。

列車の一生（設計図 §4.1）:
    あやめ公園 ─進入（今の後続モデル BackwardTrain の規則）→ 羽前成田（ここから運転者〔DQN など〕・停車の判断から）
    → 白兎 → 蚕桑（今の2区間の終着。ext5 は → 鮎貝 → 四季の郷。運転者のエピソードは終着で終わる）→ 退出（停車30秒＋外乱 → CBTC を守って走り抜け）
  進入の開始は、ダイヤの到着（発車−30秒）＋初期の遅れに着くように決める（進入の所要 R は後続モデルを単独で走らせて測る）。

先頭の前には**走行表の先行**（今の CSV の再生。`ReplayUnit`）、最後尾の後ろには**ルールの後続**（`TailUnit`）を置ける。
単独版との一致テスト用に、本体の環境の走行表・後続モデルを動かすだけの `PrivFwdUnit`・`PrivBwUnit` もある（特権あり）。

外乱（設計図 §4.4）: 駅での発車できない時間（最低停車時間を延ばす。本人にも後ろにも知らせない）・初期の遅れ・乗降の延び β・指令。
指令は当該の列車の当該駅の最低停車時間を指令の時間に延ばし、当該の列車が1つ手前の駅を発車したときに、**後ろの全列車**へ配る
（2026-11-18 利用者の判断。k 本後ろの列車には「前の列車が止まる駅 S−(k−1)」を当該駅として渡し、1駅ずつ手前で待たせる。
後ろの列車がまだ進入の途中なら後続モデル〔ChainBT〕に前の列車が留まる駅を渡し、羽前成田で運転者に替わるときに環境へ渡す）。

失敗した列車は以後 ATO に運転を任せて走らせ続ける（記録には残す。設計図 §4.5）。運転見合わせ（人身事故の指令）なら全列車を打ち切る。

列車間隔の乖離の標準（2026-11-26・利用者の判断「案A」・設計図 §18.7）: hw_std="ma" なら、マルチのシミュレータで全列車が標準運転・定時のときの
H_f − H_b（ma_headway_table_ymulti。運転間隔ごと・停車中は停車してからの秒ごと）を標準にし、全列車が等間隔・定時なら乖離0にする。
列車ごとの運転間隔は planned_spacing（前後の列車とのダイヤの間隔の平均）。既定は 5駅 "ma"・今の2区間 "single"（本体の表のまま）。

実行: 部品なので単体では動かさない（`uv run python eval_ma_ymulti.py` から使う）。
"""
import math
import copy

import numpy as np

import config_ymulti as CFG
import required_speed_ymulti as rsm
import backward_train_ymulti as BT
from backward_train_ymulti import BackwardTrain
from environment_ymulti import EnvironmentYMulti, BACKWARD_PREWARM_S
from train import Train
from actions import Actions
from train_agent_env_ymulti import TrainAgentEnv, ForwardProxy, FollowerProxy, FollowerProxyTozai

C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
# 【2026-11-25 利用者の依頼「協調運転について5駅バージョンを作成」】駅の並び・ダイヤは路線の設定（YMULTI_ROUTE）から作る。
# 今の2区間（base）は今までの値と同じ（[あやめ公園, 羽前成田, 白兎, 蚕桑]・着 −30/180/340・発 0/210/370）。
# ext5 は [あやめ公園, 羽前成田, 白兎, 蚕桑, 鮎貝, 四季の郷]・着 −30/180/340/610/720・発 0/210/370/640/750。
TOZAI = CFG.LINE == "tozai"
if TOZAI:
    # 【2026-12-04 東西線・利用者の依頼「マルチエージェント化…の変更を東西線にも適用」】東陽町は始発駅（11/21 利用者の判断。手前は走らない・
    # 後続モデル BackwardTrainTozai と同じ）。各列車は東陽町のホームに現れて（ダイヤの発車 − 標準停車60秒＋初期の遅れ。前の列車がホームを出て
    # 停止限界〔先頭から250m〕より先に進んでから）運転者が停車の判断から運転する。経路の番号を山形とそろえるため（1＝始発駅）、0 に東陽町の
    # 手前の仮想の点（後続モデルの11/20 の版の仮想の駅と同じ1.2km 手前）を置く（列車はそこを走らない）
    ROUTE = [CFG.station_positions()[0] - CFG.BACKWARD_RUNOFF_KM] + list(CFG.station_positions())
    ROUTE_NAMES = ["（東陽町の手前）"] + [CFG.STATION_NAMES_JA[i] for i in CFG.STATION_INDICES]
else:
    ROUTE = BT._station_positions()                 # [あやめ公園, 羽前成田, …, 終着] の位置[km]（経路の番号 ridx は 0=あやめ公園 1=羽前成田 …）
    ROUTE_NAMES = ["あやめ公園"] + [CFG.STATION_NAMES_JA[i] for i in CFG.STATION_INDICES]
LAST = len(ROUTE) - 1                           # 終着（運転者のエピソードが終わる駅）の経路の番号（base 3・ext5 5）
_SCHED = CFG.scheduled_arrival_times()          # [0（羽前成田の発車）, 白兎の着, …, 終着の着]
SCHED_ARR_REL = {1: -CFG.std_dwell(0), **{r: float(_SCHED[r - 1]) for r in range(2, LAST + 1)}}   # ダイヤの到着（羽前成田の発車＝0 からの秒）
SCHED_DEP_REL = {1: 0.0, **{r: float(_SCHED[r - 1]) + CFG.std_dwell(r - 1) for r in range(2, LAST + 1)}}  # ダイヤの発車（終着は着＋標準停車）
EXIT_CRUISE_KMH = 65.0          # 退出の列車の速度の上限（今の先行の走行表の惰行ポイントと同じ）
EXIT_PHYSICS_END_KM = 29.5      # これより先は線路のデータを使わず一定の速度で進める（70km/h の区間は 30.13km まで。ext5 の終着 四季の郷は 28.654km）
if TOZAI:
    # 東西線: 日本橋の先（大手町・竹橋・九段下）も線路のデータ（勾配・ATC 現示）がある。九段下までは 15000系の物理と ATC の先読みの線で走らせる
    import config_tozai as _CT
    EXIT_PHYSICS_END_KM = float(_CT.STATIONS[-1]["position"])
HIST_KEEP = 6
_R_APPROACH = None


def _new_exit_train(target, pos, speed=0.0):
    """退出・走行表の先行の入れ物の列車（山形 train.Train・東西線 train_tozai.TrainTozai）。"""
    if TOZAI:
        from train_tozai import TrainTozai
        return TrainTozai(target, pos, speed)
    return Train(target, pos, speed, 1.0)


def _exit_cap_line(x):
    """退出の列車の線路の上限[km/h]（山形は後続モデルの制限速度の先読み・東西線は ATC の先読みの線）。"""
    if TOZAI:
        return float(rsm.atc_pattern_speed(x))
    return BT.limit_cap(x)


def approach_run_time():
    """進入（後続モデル）があやめ公園を出てから羽前成田に着くまでの所要[秒]（前に列車がいないとき・1秒刻み）。東西線は進入なし（0）。"""
    global _R_APPROACH
    if TOZAI:
        return 0.0
    if _R_APPROACH is None:
        bt = BackwardTrain(dwell=CFG.STD_DWELL)
        bt.track_gap = False
        t, t_dep = 0.0, None
        while t < 2000.0:
            was = bt.departed
            bt.step(1.0, 1000.0, None, 0.0)
            t += 1.0
            if bt.departed and not was:
                t_dep = t
            if bt.next_idx >= 2 and bt.dwelling:
                break
        _R_APPROACH = t - t_dep
    return _R_APPROACH


def ridx_of(km):
    """駅の位置[km] → 進入の経路の番号（0=あやめ公園 1=羽前成田 2=白兎 3=蚕桑 4=鮎貝 5=四季の郷）。駅でなければ None。"""
    for i, p in enumerate(ROUTE):
        if abs(p - km) < 1e-6:
            return i
    return None


class ChainBT(BackwardTrain):
    """進入・最後尾の後続モデル（BackwardTrain）に、**前の列車が指令で止まる駅**を知らせる版（2026-11-18・利用者の判断）。

    利用者（11/18）:「指令交信は全列車が観測することができ、駅間に停車しないよう、前の列車の手前の駅で停車するようにします」。
    本体の後続モデルの指令（dispatch）は「自列車〔＝前の列車〕の先行が当該駅に止まり、前の列車はその手前＝後続の次駅に留まる」
    という1本ぶんの見方なので、2本以上後ろの列車には合わない。ここでは前の列車が留まる駅（経路の番号 hold_ridx）を直接持ち、
    それが自分の次駅のときだけ「前の列車がこの駅を発車するまで、手前の駅で待つ」（本体と同じ EGO_HOLD_UNKNOWN_S の扱い）。
    前の列車がその駅を発車したら、シミュレータが hold_ridx を消す。

    あわせて、前の列車が同じ駅（あやめ公園の進入の始まり）にまだ止まっているあいだは発車しない（同じ駅に2本はいられない）。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hold_ridx = None
        self.hold_type = None

    def _dispatch_hold_dwell(self):
        if self.hold_ridx is None or self.next_idx >= len(self.stations) or self.next_idx != self.hold_ridx:
            return 0.0
        d = CFG.DISPATCH_TYPES.get(self.hold_type or "none")
        if not d or not d.get("hold_recommended"):
            return 0.0
        return float(d.get("forward_dwell") or CFG.STD_DWELL)

    def step(self, dt, ego_position, ego_dwell_station=None, ego_dwell_elapsed=0.0):
        if (self.dwelling and ego_dwell_station is not None and self.next_idx >= 1
                and abs(ego_dwell_station - self.stations[self.next_idx - 1]) <= 1e-6):
            # 前の列車がまだ同じ駅にいる: 時計だけ進めて待つ（本体の step の停車中と同じ数え方）
            self.time += dt
            self.dwell_elapsed += dt
            self.notch = int(Actions.deceleration)
            return
        super().step(dt, ego_position, ego_dwell_station, ego_dwell_elapsed)


if TOZAI:
    from backward_train_ymulti import BackwardTrainTozai

    class ChainBTTozai(BackwardTrainTozai):
        """【2026-12-04 東西線】最後尾の後ろの後続モデル（BackwardTrainTozai。東陽町が始発・自分の時刻表に対して遅延回復・時刻表より早く出ない）に、
        ChainBT と同じく**前の列車が指令で止まる駅**（経路の番号 hold_ridx）を知らせる版。時計はシミュレータの通算時刻で、時刻表は
        東陽町のダイヤの発車 D（通算時刻）から作る（本体の版は自列車の東陽町の発車＝0 の時計で、運転間隔ぶん後ろ）。
        後続モデルの駅の番号（next_idx。0＝東陽町）と経路の番号（0＝東陽町の手前の仮想の点）は RIDX_OFFSET（1）だけずれる。"""
        RIDX_OFFSET = 1

        def __init__(self, D, delay=0.0, dwell_extra=0.0, T0=0.0):
            super().__init__(delay=delay, dwell_extra=dwell_extra, dispatch=None, ego_start_t=float(T0))
            arr, dep = CFG.scheduled_arrival_times(), CFG.scheduled_departure_times()
            self.sched_arr = [float(D) + float(a) for a in arr]
            self.sched_dep = [float(D) + float(d if d is not None else arr[k] + CFG.std_dwell(k)) for k, d in enumerate(dep)]
            self.sched_dep_origin = self.sched_dep[0] + self.delay
            self.hold_ridx = None
            self.hold_type = None

        def _dispatch_hold_dwell(self):
            if (self.hold_ridx is None or self.next_idx >= len(self.stations)
                    or self.next_idx + self.RIDX_OFFSET != self.hold_ridx):
                return 0.0
            d = CFG.DISPATCH_TYPES.get(self.hold_type or "none")
            if not d or not d.get("hold_recommended"):
                return 0.0
            return float(d.get("forward_dwell") or CFG.std_dwell(self.next_idx))

        def step(self, dt, ego_position, ego_dwell_station=None, ego_dwell_elapsed=0.0):
            if (self.dwelling and ego_dwell_station is not None and self.next_idx >= 1
                    and abs(ego_dwell_station - self.stations[self.next_idx - 1]) <= 1e-6):
                self.time += dt                 # 前の列車がまだ同じ駅にいる（ChainBT と同じ）
                self.dwell_elapsed += dt
                self.notch = int(Actions.deceleration)
                return
            super().step(dt, ego_position, ego_dwell_station, ego_dwell_elapsed)


def _spacing_dep(u):
    """列車間隔の標準の基準にする羽前成田の発車（通算時刻）: 走行表の先行は実際に羽前成田を出た時刻（base。D はいつも先頭の120秒前）、
    ほかはダイヤ（D。初期の遅れは含めない＝遅れは乖離に出る）。"""
    return float(u.base) if isinstance(u, ReplayUnit) else float(u.D)


def planned_spacing(u):
    """列車 u の予定の間隔[秒]＝（前の列車との間隔＋後ろの列車との間隔）÷ 2（片方しかいなければその間隔。どちらもいなければ None）。
    【2026-11-26】マルチの間隔の標準表（ma_headway_table_ymulti）を引く運転間隔。等間隔なら運転間隔そのもの、M5_10 の
    90・150秒の交互なら 120秒（前後の差が乖離に出る）。"""
    hs = []
    if u.leader is not None:
        hs.append(_spacing_dep(u) - _spacing_dep(u.leader))
    if u.follower is not None:
        hs.append(_spacing_dep(u.follower) - _spacing_dep(u))
    return (sum(hs) / len(hs)) if hs else None


def w_wait(times):
    """続く列車の時刻の列 → 乗客の平均待ち時間 W＝Σh²/(2Σh)[秒]（間隔が無ければ None）。"""
    t = sorted(x for x in times if x is not None)
    h = [b - a for a, b in zip(t[:-1], t[1:])]
    s = sum(h)
    return None if s <= 0 else sum(x * x for x in h) / (2.0 * s)


# =============================================================================
# 列車（シミュレータの中の1本）
# =============================================================================
class UnitBase:
    """シミュレータの中の1本。時刻つきの状態（hist）と着発の記録（events）を公開する。"""
    kind = "base"

    def __init__(self, name, D, delay0=0.0):
        self.name = name
        self.D = float(D)              # ダイヤの羽前成田の発車（通算時刻）
        self.delay0 = float(delay0)    # 初期の遅れ（知られている量）
        self.hist = []
        self.events = []               # (時刻, "arr"/"dep", 経路の番号)
        self.traj = []                 # (時刻, 位置, 速度, 局面, モード, ノッチ) 図と表のため
        self.leader = None
        self.follower = None
        self.sched0 = self.D - CFG.STD_DWELL - approach_run_time()     # あやめ公園のダイヤの発車

    # ---- 公開する状態 ----
    def push(self, st):
        if self.hist and abs(self.hist[-1]["T"] - st["T"]) < 1e-9:
            self.hist[-1] = st
        else:
            self.hist.append(st)
            if len(self.hist) > HIST_KEEP:
                del self.hist[0]

    def state_at(self, Tq):
        for st in reversed(self.hist):
            if st["T"] <= Tq + 1e-9:
                return st
        return self.hist[0]

    def add_event(self, T, kind, ridx):
        if self.event(kind, ridx) is None:
            self.events.append((float(T), kind, int(ridx)))

    def event(self, kind, ridx, Tq=None):
        for (T, k, r) in self.events:
            if k == kind and r == ridx and (Tq is None or T <= Tq + 1e-9):
                return T
        return None

    def sched_dep(self, ridx):
        return self.sched0 if ridx == 0 else self.D + SCHED_DEP_REL[ridx]

    def sched_arr(self, ridx):
        return self.D + SCHED_ARR_REL[ridx]

    def delay_last(self, Tq):
        """最後に発車した駅での遅れ[秒]（まだどこも発車していなければ初期の遅れ）。"""
        best = None
        for (T, k, r) in self.events:
            if k == "dep" and T <= Tq + 1e-9 and (best is None or r > best[1]):
                best = (T, r)
        if best is None:
            return self.delay0
        return best[0] - self.sched_dep(best[1])

    def origin_departure(self, Tq):
        return self.event("dep", 1, Tq)

    def remaining_hold(self, Tq):
        """駅を発車するまでの残りの推定[秒]: max(標準停車30秒−経過, ダイヤの発車−今)＋指令で待つ分（停車予定の秒は使わない）。"""
        st = self.state_at(Tq)
        if not st["dw"]:
            return 0.0
        r = st.get("ridx")
        sched = (self.sched0 + self.delay0) if r == 0 else (self.sched_dep(r) if r in SCHED_DEP_REL else Tq)
        base = CFG.std_dwell(r - 1) if (r is not None and r >= 1) else CFG.STD_DWELL     # 【2026-12-04】駅ごとの標準停車（山形はどの駅も30秒）
        return max(0.0, base + float(st.get("hold", 0.0)) - st["dw_el"], sched - Tq)

    def departure_delay(self, ridx, Tq):
        """経路の駅 ridx を発車したときの遅れ[秒]（まだ発車していなければ None）。"""
        t = self.event("dep", ridx, Tq)
        return None if t is None else t - self.sched_dep(ridx)

    # ---- 1歩 ----
    def decide_move(self, sim, T, dt):
        raise NotImplementedError

    def finish(self, sim, T1):
        pass

    @property
    def finished(self):
        return True


class ReplayUnit(UnitBase):
    """走行表の先行（今の CSV の再生。自分の後ろに反応しない）。base は走行表の時刻0（羽前成田を出た時刻）の通算時刻。"""
    kind = "replay"

    def __init__(self, name, controls, base, D_sched):
        super().__init__(name, D_sched, delay0=base - D_sched)
        self.controls = controls
        self.base = float(base)
        self.train = _new_exit_train(ROUTE[-1], controls[0]["position"], controls[0]["speed"])
        for ridx in range(1, LAST + 1):
            a, d = _csv_arr_dep(controls, ROUTE[ridx])
            if a is not None:
                self.add_event(self.base + a, "arr", ridx)
            if d is not None:
                self.add_event(self.base + d, "dep", ridx)

    def origin_departure(self, Tq):
        return self.base if self.base <= Tq + 1e-9 else None

    def departure_delay(self, ridx, Tq):
        if ridx == 1:
            return (self.base - self.D) if self.base <= Tq + 1e-9 else None
        return super().departure_delay(ridx, Tq)

    def delay_last(self, Tq):
        best = None
        for (T, k, r) in self.events:
            if k == "dep" and r >= 2 and T <= Tq + 1e-9 and (best is None or r > best[1]):
                best = (T, r)
        if best is None:
            return self.base - self.D
        return best[0] - self.sched_dep(best[1])

    def place(self, T):
        tau = T - self.base
        ctr = self.controls
        i = int(tau)
        if i < 0:
            p, v = ctr[0]["position"], 0.0
        elif i >= len(ctr) - 1:
            p, v = ctr[-1]["position"], ctr[-1]["speed"]
        else:
            f = tau - i
            p = ctr[i]["position"] + (ctr[i + 1]["position"] - ctr[i]["position"]) * f
            v = ctr[i]["speed"] + (ctr[i + 1]["speed"] - ctr[i]["speed"]) * f
        self.train.set_states(v, p)
        dw, r = False, None
        for ridx in range(1, LAST + 1):
            a, d = self.event("arr", ridx, T), self.event("dep", ridx, T)
            if a is not None and d is None:
                dw, r = True, ridx
        st = {"T": T, "x": p, "v": v, "dw": dw, "dw_km": ROUTE[r] if dw else None,
              "dw_el": (T - self.event("arr", r, T)) if dw else 0.0, "ridx": r, "dep0": True, "phase": "replay"}
        self.push(st)
        self.traj.append((T, p, v, "replay", "", -1))

    def decide_move(self, sim, T, dt):
        self.place(T + dt)


def _csv_arr_dep(ctr, P):
    """走行表で、駅 P に着いた時刻・発車した時刻（行の番号＝秒）。環境の _forward_arrive_time_at / _forward_depart_time_at と同じ判定。"""
    arr = dep = None
    stopped = False
    for c in ctr:
        if abs(c["position"] - P) < 0.05 and c["speed"] < 0.5:
            if arr is None:
                arr = float(c["time"])
            stopped = True
        elif stopped and c["speed"] > 0.5 and c["position"] >= P - 0.05:
            dep = float(c["time"])
            break
    return arr, dep


_STD_LEAD = None


def std_lead_controls():
    """【2026-11-25】5駅の協調のテストの「ダイヤどおりの先行」の走行表（1秒ごとの位置・速度。read_controls と同じ形）。

    標準運転（standard_policy_ymulti。v_std に沿って走り、各駅30秒停車）で、羽前成田の発車から終着まで先行・後続なしで走った記録を
    1秒ごとにし、終着で標準停車したあと退出の列車と同じく 65km/h まで加速して走り抜ける。5駅の走行表の CSV（惰行65km/h）は
    蚕桑→鮎貝の急な下りで76km/h まで出て鮎貝に49秒・四季の郷に58秒早着し、駅でダイヤの発車時刻まで待つ版は「到着から30秒を
    過ぎても止まっている＝先行の停車の延び（遅延）」に見えるため（設計メモ §17.5・§18）。工程の中で1回だけ作る（作るのは約1秒）。"""
    global _STD_LEAD
    if _STD_LEAD is None:
        import standard_policy_ymulti as SP
        env = EnvironmentYMulti(1.0, load_reward_predictor=False, reward_mode="rule", stop_mode="rough", long_dwell_obs=True)
        env.reset()
        st = {}
        ts, xs, vs = [float(env.t)], [float(env.position)], [float(env.speed)]
        t_dep0 = None if env.is_dwelling else float(env.t)
        for _ in range(20000):
            was_dw = env.is_dwelling
            a = SP.follow_action(env, st)
            if not env.is_dwelling:
                a = SP.safe(env, a)
            _o, _r, done = env.step(a)
            if t_dep0 is None and was_dw and not env.is_dwelling:
                t_dep0 = float(env.t) - CFG.DWELL_TIME_STEP      # 【2026-12-04 東西線】東陽町に停車した状態から始まる。発車した時刻を0にする
            ts.append(float(env.t))
            xs.append(float(env.position))
            vs.append(float(env.speed))
            if done:
                break
        if not env.goal_reached:
            raise RuntimeError(f"標準運転の先行が終着に着きませんでした（{env.fail_reason}）")
        t_arr = ts[-1]
        t0 = 0.0 if not TOZAI else float(t_dep0)
        tq = np.arange(t0, math.floor(t_arr) + 1.0)
        ctr = [{"time": int(i), "position": float(np.interp(t, ts, xs)), "speed": float(np.interp(t, ts, vs))}
               for i, t in enumerate(tq)]
        P = ROUTE[LAST]
        ctr[-1]["position"], ctr[-1]["speed"] = P, 0.0
        for _ in range(int(CFG.std_dwell(LAST - 1))):          # 終着の標準停車
            ctr.append({"time": len(ctr), "position": P, "speed": 0.0})
        tr = _new_exit_train(EXIT_PHYSICS_END_KM + 0.5, P, 0.0)     # 退出（LifeUnit._exit_step と同じ決め方・前に列車はいない）
        for _ in range(300):
            x, v = tr.position, tr.speed
            if x >= EXIT_PHYSICS_END_KM:
                tr.set_states(v, x + v / 3600.0)
            else:
                cap = min(_exit_cap_line(x), EXIT_CRUISE_KMH)
                n = B_ if v > cap + 0.5 else (P_ if v < cap - 3.0 else C_)
                tr.step(n, 1.0)
            ctr.append({"time": len(ctr), "position": float(tr.position), "speed": float(tr.speed)})
        _STD_LEAD = ctr
    return [dict(c) for c in _STD_LEAD]


def read_controls(env, csv_path, forward_dwell=None):
    """走行表を読み、駅の停車を変える（環境の reset と同じ手順。env は読むためだけに使う）。"""
    ctr = env.read_csv(csv_path)
    rows = [{"time": i, "position": float(ctr["position"][i]), "speed": float(ctr["speed"][i])}
            for i in range(len(ctr))]
    for si, sec in dict(forward_dwell or {}).items():
        _apply_dwell(rows, env.stations[int(si)]["position"], float(sec))
    return rows


def _apply_dwell(ctr, P, seconds):
    """environment_ymulti._apply_forward_dwell と同じ（止まっている行を足し引きして、以降の時刻をずらす）。"""
    stop = [i for i, c in enumerate(ctr) if abs(c["position"] - P) < 0.05 and c["speed"] < 0.5]
    if not stop:
        return
    i0 = i1 = stop[0]
    while i1 + 1 < len(ctr) and abs(ctr[i1 + 1]["position"] - P) < 0.05 and ctr[i1 + 1]["speed"] < 0.5:
        i1 += 1
    cur, new = i1 - i0 + 1, max(int(round(seconds)), 1)
    if new > cur:
        ctr[i1 + 1:i1 + 1] = [dict(ctr[i1]) for _ in range(new - cur)]
    elif new < cur:
        del ctr[i0 + new:i1 + 1]
    for i, c in enumerate(ctr):
        c["time"] = i


def _timetable_holds(ctr, base, D_sched):
    """【2026-12-04 東西線】走行表の先行も時刻表より早く発車しない（本体の環境の _apply_forward_timetable_holds と同じ）。走行表の時刻0＝通算時刻 base に
    始発駅を出る。各駅で、走行表の発車がダイヤの発車（D_sched＋SCHED_DEP_REL）より早ければ、ダイヤの発車まで停車を延ばす（遅れている先行は待たない）。"""
    for ridx in range(2, LAST + 1):
        P = ROUTE[ridx]
        a, d = _csv_arr_dep(ctr, P)
        if a is None or d is None:
            continue
        sd = (D_sched + SCHED_DEP_REL[ridx]) - base          # 走行表の時刻で表したダイヤの発車
        if d < sd - 0.5:
            _apply_dwell(ctr, P, sd - a)


class _BTUnitMixin:
    """後続モデル（BackwardTrain）を前の列車の時刻 T の状態で1歩動かし、着発を記録する。"""

    def _bt_step(self, bt, T, dt):
        # 前の列車が指令で留まっていた駅を発車したら、手前で待つのをやめる（ChainBT）
        hr = getattr(bt, "hold_ridx", None)
        if hr is not None and self.leader is not None and self.leader.event("dep", hr, T) is not None:
            bt.hold_ridx = None
        ld = self.leader.state_at(T) if self.leader is not None else None
        if ld is None:
            ex, dk, de = 1000.0, None, 0.0
        else:
            ex = ld["x"]
            dk = ld["dw_km"] if ld["dw"] else None
            de = ld["dw_el"] if ld["dw"] else 0.0
        was_dw, was_dep, was_idx = bt.dwelling, bt.departed, bt.next_idx
        bt.step(dt, ex, dk, de)
        T1 = T + dt
        off = getattr(bt, "RIDX_OFFSET", 0)      # 【2026-12-04】東西線の後続モデルは駅の番号が経路の番号より1つ小さい
        if was_dw and not bt.dwelling:
            self.add_event(T1, "dep", was_idx - 1 + off)
        if bt.dwelling and bt.next_idx != was_idx:
            self.add_event(T1, "arr", bt.next_idx - 1 + off)
        return T1

    def _bt_state(self, bt, T, phase):
        r = (bt.next_idx - 1 + getattr(bt, "RIDX_OFFSET", 0)) if bt.dwelling else None
        return {"T": T, "x": bt.position, "v": bt.speed, "dw": bt.dwelling, "dw_km": ROUTE[r] if bt.dwelling else None,
                "dw_el": bt.dwell_elapsed if bt.dwelling else 0.0, "ridx": r, "dep0": bt.departed,
                "hold": bt._dispatch_hold_dwell() if bt.dwelling else 0.0, "phase": phase}


class TailUnit(UnitBase, _BTUnitMixin):
    """最後尾の後ろのルールの後続（今の後続モデル。あやめ公園から終着まで、前の列車に CBTC で追従）。"""
    kind = "tail"

    def __init__(self, name, D, delay0, bt, sched0=None):
        super().__init__(name, D, delay0)
        self.bt = bt
        if sched0 is not None:
            self.sched0 = float(sched0)

    def start(self, T0, dep0_T=None):
        self.push(self._bt_state(self.bt, T0, "tail"))
        if self.bt.departed:
            self.add_event(T0 if dep0_T is None else dep0_T, "dep", 0)

    def decide_move(self, sim, T, dt):
        T1 = self._bt_step(self.bt, T, dt)
        self.push(self._bt_state(self.bt, T1, "tail"))
        self.traj.append((T1, self.bt.position, self.bt.speed, "tail", "", self.bt.notch))


class PrivFwdUnit(UnitBase):
    """一致テスト1（特権あり）: 本体の環境が持つ走行表の先行を、本体と同じ式で動かすだけ。"""
    kind = "priv_fwd"

    def __init__(self, env):
        super().__init__("先行(走行表)", 0.0)
        self.env = env

    def decide_move(self, sim, T, dt):
        # 本体の _sync_forward と同じ式。自列車の時刻ではなくシミュレータの時刻 T で求める（この列は自列車のあとに動かす。
        # 本体は自列車の禁止・正確な制動の判定を先行が動く前に行うため）
        env = self.env
        ctr = env.fowerd_train_controls
        tau = T + dt + (env.headway if env.headway is not None else 0.0)
        i = int(tau)
        if i >= len(ctr) - 1:
            env.fowerd_train.set_states(ctr[-1]["speed"], ctr[-1]["position"])
        else:
            fr = tau - i
            p = ctr[i]["position"] + (ctr[i + 1]["position"] - ctr[i]["position"]) * fr
            v = ctr[i]["speed"] + (ctr[i + 1]["speed"] - ctr[i]["speed"]) * fr
            env.fowerd_train.set_states(v, p)
        f = env.fowerd_train
        self.push({"T": T + dt, "x": f.position, "v": f.speed, "dw": False, "dw_km": None, "dw_el": 0.0,
                   "ridx": None, "dep0": True, "phase": "replay"})
        self.traj.append((T + dt, f.position, f.speed, "replay", "", -1))


class PrivBwUnit(UnitBase):
    """一致テスト1（特権あり）: 本体の環境が持つ後続モデルを、自列車の時刻 T の状態で本体と同じく1歩動かすだけ。"""
    kind = "priv_bw"

    def __init__(self, env):
        super().__init__("後続(モデル)", 0.0)
        self.env = env

    def decide_move(self, sim, T, dt):
        ld = self.leader.state_at(T)
        self.env.backward_train.step(dt, ld["x"], ld["dw_km"] if ld["dw"] else None, ld["dw_el"] if ld["dw"] else 0.0)
        b = self.env.backward_train
        self.push({"T": T + dt, "x": b.position, "v": b.speed, "dw": b.dwelling, "dw_km": None, "dw_el": 0.0,
                   "ridx": None, "dep0": b.departed, "phase": "tail"})
        self.traj.append((T + dt, b.position, b.speed, "tail", "", b.notch))


# =============================================================================
# 前後の列車を読む窓口（環境の fwd_link / bwd_link）
# =============================================================================
class Link:
    def __init__(self, unit, owner, role):
        self.unit = unit
        self.owner = owner                    # 読む側の環境（その時刻 view_time で読む）
        self.route = ROUTE
        # 【2026-12-04 東西線】後ろの列車の見え方は駅ごとの標準停車の和を持つ版（本体の BackwardTrainTozai と同じ H_b）
        self.proxy = ForwardProxy(self) if role == "fwd" else (FollowerProxyTozai(self) if TOZAI else FollowerProxy(self))

    def state(self, Tq):
        return self.unit.state_at(Tq)

    def arr_dep(self, P, Tq):
        r = ridx_of(P)
        if r is None:
            return None, None
        return self.unit.event("arr", r, Tq), self.unit.event("dep", r, Tq)

    def delay_last(self, Tq):
        return self.unit.delay_last(Tq)

    def origin_departure(self, Tq):
        return self.unit.origin_departure(Tq)

    def remaining_hold(self, Tq):
        return self.unit.remaining_hold(Tq)

    def departure_delay(self, ridx, Tq):
        return self.unit.departure_delay(ridx, Tq)


# =============================================================================
# 運転者のつく列車（進入 → 運転者 → 退出）
# =============================================================================
class LifeUnit(UnitBase, _BTUnitMixin):
    kind = "life"

    def __init__(self, name, D, delay0=0.0, extra=None, driver=None):
        super().__init__(name, D, delay0)
        self.extra = {int(k): float(v) for k, v in dict(extra or {}).items()}   # {STATION_INDICES の位置: 秒} 発車できない時間の足し
        self.driver = driver
        self.driver_name = getattr(driver, "name", "?")
        self.phase = "wait"
        self.bt = None
        self.env = None
        self.exit_train = None
        self.exit_need = None
        self.exit_arr_T = None
        self.takeover = False
        self.fail = None            # (時刻, 理由)
        self.suspended = False
        self.goal_T = None
        self.recs = []
        self.trans = []             # 学習用の遷移（sim.record_trans のとき）
        self.pending_dispatch = None
        self.dwell_min = {}
        self._conv = False
        self._prev_obs = None
        self.hw_H = None            # 【2026-11-26】予定の間隔（planned_spacing。運転者に替わるときに決める）
        # 【2026-12-17 利用者のテストケース案】東陽町の最小の間隔＝前の列車が東陽町を発車してから自列車が東陽町に着くまでの最小[秒]
        # （CBTC 60秒・ATC 90秒）。None なら今までどおり（前の列車が停止限界より先へ進めば現れる）。シナリオの "origin_gap" を setup が入れる
        self.origin_gap = None
        # 【2026-12-17】東陽町のホームの判定の直し（CFG.TOZAI_PLATFORM_FIX）をこの列車で使うか（None なら設定のまま）。
        # 新しいテストケース（TC7_xx・TC8_xx）と、その場面を入れた学習のエピソードは8時台でも直した判定を使う（シナリオの "platform_fix"）
        self.platform_fix = None

    def attach_env(self, env, T0, exit_after_goal=False):
        """一致テスト用: 進入をとばし、reset 済みの環境で運転者から始める（exit_after_goal=False なら着いたら終わり）。"""
        self.env = env
        self.phase = "agent"
        self.exit_after_goal = bool(exit_after_goal)
        self.driver.reset()
        st = env.public_state(T0)
        st.update({"dep0": True, "hold": env.hold_for_dispatch(), "phase": "agent"})
        self.push(st)

    def _pub_hold(self, sim, env):
        """公開する「指令で留まる見込みの停車」[秒]（UnitBase.remaining_hold が標準停車に足し、前の列車の H_b に入る）。
        指令の駅の手前で待つ列車（env.hold_for_dispatch）に加え、【2026-11-26 v28】指令の当該の列車が当該駅に止まっている間は
        指令の種類の目安の停車 − 標準停車（急病人・非常停止ボタン 300秒・人身事故・ドア点検 420秒。運転調整は指令の時間）。
        前を走る列車が、後ろの列車が長く止まることを知って駅で間隔をそろえ始められるように（以前は H_b に入らず、前の列車は
        後ろが離れていくのを走りながら見てからしか分からなかった。M5_32 の B は蚕桑を乖離 −19秒で発車）"""
        h = env.hold_for_dispatch()
        if CFG.V28_PUB_DISPATCH_HOLD and env.is_dwelling and env.dwell_station_index is not None:
            for d in getattr(sim, "dispatches", []):
                if d.get("unit") is self and int(d["station"]) == int(env.dwell_station_index):
                    info = CFG.DISPATCH_TYPES[d["type"]]
                    typ = float(info["forward_dwell"]) if info.get("forward_dwell") else float(d["dwell"])
                    if TOZAI:
                        typ += CFG.std_dwell(int(d["station"])) - 30.0      # 【2026-12-04 東西線】指令の停車は「山形の値＋（駅の標準停車−30秒）」
                    h = max(h, typ - CFG.std_dwell(int(d["station"])))
        return h

    @property
    def planned_dep0(self):
        """あやめ公園を発車する予定（通算時刻）＝ダイヤの到着＋初期の遅れに羽前成田へ着くように。"""
        return self.sched0 + self.delay0

    def start(self, sim, T0):
        if TOZAI:
            # 【2026-12-04 東西線】進入は走らせない。東陽町のホームに現れるまでは「東陽町で発車を待っている（まだ出ていない）」として公開する
            # （本体の後続モデル BackwardTrainTozai と同じ見え方。前の列車の環境は後続の位置ではなく発車までの残りで見る）
            self.phase = "wait"
            self.push(self._wait_state(T0))
            return
        off = self.planned_dep0 - T0
        self.bt = ChainBT(dwell=CFG.STD_DWELL, dispatch=None, start_offset_s=max(0.0, off))
        self.bt.track_gap = False
        self.phase = "approach"
        self.push(self._bt_state(self.bt, T0, "approach"))

    def _wait_state(self, T):
        """東西線: 東陽町のホームに現れる前の公開する状態（東陽町にいて、まだ発車していない）。"""
        return {"T": T, "x": ROUTE[1], "v": 0.0, "dw": True, "dw_km": ROUTE[1], "dw_el": 0.0, "ridx": 1, "dep0": False,
                "hold": 0.0, "phase": "wait"}

    def _platform_free(self, T):
        """東西線: 前の列車が東陽町のホームを出て、停止限界（先頭から250m）より先に進んだか（本体の環境の _start_dwell_time と同じ判定）。"""
        if self.leader is None:
            return True
        ld = self.leader.state_at(T)
        fix = self.platform_fix if self.platform_fix is not None else getattr(CFG, "TOZAI_PLATFORM_FIX", False)
        if fix:
            # 【2026-12-17】前の列車の先頭が東陽町から停止限界（250m）＋10m より先に進んでいれば現れてよい（止まっている駅は問わない）。
            # 前の判定（not dw）は前の列車が木場などほかの駅に止まっているあいだも現れず、間隔が前の列車の東陽町→木場の運転時分を超えると
            # 後ろの列車が遅れて現れた（7時台は約140秒から・8時台は約160秒から）。CFG.TOZAI_PLATFORM_FIX（7時台の型は既定で入れる）
            return ld["x"] >= ROUTE[1] + CFG.CBTC_HEAD_MARGIN_KM + 0.010
        return (not ld["dw"]) and ld["x"] >= ROUTE[1] + CFG.CBTC_HEAD_MARGIN_KM + 0.010

    def _gap_eff(self):
        """東陽町の最小の間隔の実際に使う値[秒]: min(最小の間隔, 時刻表の間隔〔前の列車のダイヤの発車 → 自列車のダイヤの着〕)。
        8時台の時刻表は 140秒間隔・東陽町の停車60秒で、前の列車の発車から次の列車の着まで80秒しかない。ATC の90秒をそのまま当てると、
        遅れの無い列車まで1本ごとに10秒ずつ遅れていく（時刻表そのものが成り立たない）ので、時刻表の間隔より広くはしない。"""
        g = float(self.origin_gap)
        if self.leader is not None:
            g = min(g, max(0.0, self.sched0 - float(self.leader.D)))
        return g

    def _gap_ready(self, Tq):
        """東陽町の最小の間隔から決まる、東陽町に着いてよい最も早い時刻（origin_gap が無ければ None）。
        前の列車がまだ東陽町を出ていなければ、その発車の見込み（今＋発車までの残り）から数える。"""
        if self.origin_gap is None or self.leader is None:
            return None
        ld = self.leader
        t = ld.origin_departure(Tq)
        if t is None:
            if isinstance(ld, ReplayUnit):
                t = max(Tq, ld.base)
            else:
                t = Tq + max(0.0, float(ld.remaining_hold(Tq)))
        return t + self._gap_eff()

    def remaining_hold(self, Tq):
        st = self.state_at(Tq)
        if st.get("phase") == "wait":
            dep = self.D + self.delay0
            g = self._gap_ready(Tq)
            if g is not None:
                # 【2026-12-17】東陽町に着けるのは前の列車の発車＋最小の間隔から。着いたあと東陽町の標準停車をしてから発車する
                dep = max(dep, max(g, self.planned_dep0) + CFG.std_dwell(0))
            return max(0.0, dep - Tq)
        if st.get("phase") == "approach" and st["dw"] and st.get("ridx") == 0:
            return max(0.0, CFG.STD_DWELL + float(st.get("hold", 0.0)) - st["dw_el"], self.planned_dep0 - Tq)
        return super().remaining_hold(Tq)

    # ---- 1歩 ----
    def decide_move(self, sim, T, dt):
        T1 = T + dt
        if self.phase == "wait":
            # 【2026-12-04 東西線】ダイヤの発車 − 標準停車（＋初期の遅れ）になり、前の列車がホームを出ていれば、東陽町に現れて運転者に替わる
            self.push(self._wait_state(T1))
            g = self._gap_ready(T)
            if T1 >= self.planned_dep0 - 1e-9 and self._platform_free(T) and (g is None or T1 >= g - 1e-9):
                self._conv = True
                self.add_event(T1, "arr", 1)          # 東陽町のホームに現れた時刻を着として記録する（山形は進入の後続モデルが記録する）
            return
        if self.phase == "approach":
            self._bt_step(self.bt, T, dt)
            st = self._bt_state(self.bt, T1, "approach")
            self.push(st)
            self.traj.append((T1, st["x"], st["v"], "approach", "", self.bt.notch))
            if self.bt.dwelling and self.bt.next_idx >= 2:
                self._conv = True
            return
        if self.phase == "agent":
            env = self.env
            a = (self.ato if self.takeover else self.driver).act(env, self, sim)
            pre = {"T": T, "obs": None, "dw": env.is_dwelling, "a": int(a),
                   "dt": CFG.DWELL_TIME_STEP if env.is_dwelling else env.time_step, "dw_el": env.dwell_elapsed}
            if sim.record_trans and not self.takeover:
                pre["obs"] = env.normalized_state
                pre["forb"] = np.array(env.forbidden_action, dtype=bool)     # 【2026-11-29】今の状態の禁止フラグ（アドバンテージ学習）
            self._pre = pre
            env.begin_step(a)
            env.advance()
            if env.will_arrive:
                P = env.arrival_station["position"]
                r = env.section + 2
                self.add_event(T1, "arr", r)
                self.push({"T": T1, "x": P, "v": 0.0, "dw": True, "dw_km": P, "dw_el": 0.0, "ridx": r,
                           "dep0": True, "hold": 0.0, "phase": "agent"})
            elif env.will_depart:
                r = env.dwell_station_index + 1
                self.add_event(T1, "dep", r)
                self.push({"T": T1, "x": env.position, "v": 0.0, "dw": False, "dw_km": None, "dw_el": 0.0,
                           "ridx": None, "dep0": True, "hold": 0.0, "phase": "agent"})
            else:
                st = env.public_state(T1)
                st.update({"dep0": True, "hold": self._pub_hold(sim, env), "phase": "agent"})
                self.push(st)
            return
        if self.phase == "exit":
            self._exit_step(T, dt)

    def finish(self, sim, T1):
        if self.phase in ("approach", "wait") and self._conv:
            self._conv = False
            self._to_agent(sim, T1)
            return
        if self.phase != "agent" or getattr(self, "_pre", None) is None:
            return
        env = self.env
        pre, self._pre = self._pre, None
        was_dw = pre["dw"]
        obs, r, done = env.finish_step()
        raw = env.last_raw_state
        if not self.takeover:
            self.recs.append(_rec(self, env, raw, pre, r, T1, sim))
            if sim.record_trans and getattr(self.driver, "record", True):
                self.trans.append(sim.make_trans(self, env, pre, r, obs, done, was_dw))
        self.traj.append((T1, env.position, env.speed, "agent" if not self.takeover else "takeover",
                          env.current_mode, pre["a"]))
        # 駅に着いて停車に入った: 乗降の延び（β）を最低停車時間に足す
        if env.is_dwelling and not was_dw:
            k = env.dwell_station_index
            self.dwell_min[k] = self._dwell_need(sim, k + 1, T1)
            env.dwell_min_by_station[k] = self.dwell_min[k]
        if done:
            if env.suspended:
                self.suspended = True
                sim.suspended = True
                sim.suspend_reason = f"{self.name}: 運転見合わせ"
            elif env.goal_reached:
                self.goal_T = T1
                if getattr(self, "exit_after_goal", True):
                    self._to_exit(sim, T1)
                else:
                    self.phase = "done"
            elif env.failed and getattr(self, "stop_on_fail", False):
                self.fail = (T1, env.fail_reason)
                self.phase = "done"
            elif env.failed and not self.takeover:
                self.fail = (T1, env.fail_reason)
                self._to_takeover(sim, T1)
        st = env.public_state(T1) if self.phase == "agent" else self.hist[-1]
        if self.phase == "agent":
            st.update({"dep0": True, "hold": self._pub_hold(sim, env), "phase": "agent"})
            self.push(st)

    def _dwell_need(self, sim, ridx, T_arr):
        """この駅で発車できるまでの最低停車時間: 30秒＋外乱の足し＋乗降の延び β×（前の列車の発車から自分の到着まで − 標準）。"""
        k = ridx - 1
        need = CFG.std_dwell(k) + self.extra.get(k, 0.0)       # 【2026-12-04】駅ごとの標準停車（山形はどの駅も30秒）
        if sim.dispatch_dwell.get((self.name, k)) is not None:
            need = max(need, sim.dispatch_dwell[(self.name, k)])
        if sim.beta > 0.0 and self.leader is not None:
            t_dep = self.leader.event("dep", ridx, T_arr)
            if t_dep is not None:
                std_gap = self.sched_arr(ridx) - self.leader.sched_dep(ridx)
                need += sim.beta * max(0.0, (T_arr - t_dep) - std_gap)
        return need

    def _to_agent(self, sim, T1):
        env = sim.pool_get()
        self.env = env
        self.dwell_min = {}
        fl = Link(self.leader, env, "fwd") if self.leader is not None else None
        bl = Link(self.follower, env, "bwd") if self.follower is not None else None
        disp, dT = (self.pending_dispatch or (None, None))
        self.dwell_min[0] = self._dwell_need(sim, 1, T1)
        # 【2026-11-26】マルチの間隔の標準表（hw_std="ma"）なら、列車ごとの予定の間隔で引く
        self.hw_H = planned_spacing(self)
        hw = (sim.hw_table, self.hw_H) if (sim.hw_table is not None and self.hw_H is not None) else None
        env.reset_live(T1, self.D, fl, bl, dwell_min_by_station={0: self.dwell_min[0]}, dispatch=disp, dispatch_T=dT,
                       hw_std=hw)
        self.phase = "agent"
        self.driver.reset()
        st = env.public_state(T1)
        st.update({"dep0": True, "hold": self._pub_hold(sim, env), "phase": "agent"})
        self.push(st)
        self.traj.append((T1, env.position, 0.0, "agent", "hold_at_station", B_))

    def _to_takeover(self, sim, T1):
        """失敗したので、以後は ATO に運転を任せる（オーバーランは駅に据えて到着とみなす）。"""
        env = self.env
        self.takeover = True
        env.takeover = True
        self.ato = sim.make_ato()
        if (not env.is_dwelling) and env.position > env.arrival_station["position"] + CFG.STOP_WINDOW_AFTER_KM:
            env.train.set_states(0.0, env.arrival_station["position"])
            if env.section >= env.n_sections - 1:
                env.goal_reached = True
                self._to_exit(sim, T1)
            else:
                env._enter_dwell()

    def _to_exit(self, sim, T1):
        env = self.env
        self.phase = "exit"
        if self.event("arr", LAST) is None:
            self.add_event(T1, "arr", LAST)
        self.exit_arr_T = T1
        self.exit_need = self._dwell_need(sim, LAST, T1)
        self.exit_train = _new_exit_train(EXIT_PHYSICS_END_KM + 0.5, ROUTE[LAST], 0.0)
        self.push({"T": T1, "x": ROUTE[LAST], "v": 0.0, "dw": True, "dw_km": ROUTE[LAST], "dw_el": 0.0, "ridx": LAST,
                   "dep0": True, "hold": 0.0, "phase": "exit"})
        sim.pool_put(env)
        self.env = None

    def _exit_step(self, T, dt):
        T1 = T + dt
        tr = self.exit_train
        dwelling = self.event("dep", LAST) is None
        if dwelling:
            el = T1 - self.exit_arr_T
            if el >= self.exit_need:
                self.add_event(T1, "dep", LAST)
                dwelling = False
            else:
                self.push({"T": T1, "x": ROUTE[LAST], "v": 0.0, "dw": True, "dw_km": ROUTE[LAST], "dw_el": el, "ridx": LAST,
                           "dep0": True, "hold": 0.0, "phase": "exit"})
                self.traj.append((T1, ROUTE[LAST], 0.0, "exit", "", B_))
                return
        x, v = tr.position, tr.speed
        if x >= EXIT_PHYSICS_END_KM:
            x2 = x + v * dt / 3600.0
            tr.set_states(v, x2)
            n = C_
        else:
            cap_line = _exit_cap_line(x)
            cap = min(cap_line, EXIT_CRUISE_KMH)
            ld = self.leader.state_at(T) if self.leader is not None else None
            if ld is not None:
                cap = min(cap, rsm.cbtc_signal_speed(x, ld["x"] - CFG.CBTC_GUARD_KM, cap_line))
            n = B_ if v > cap + 0.5 else (P_ if v < cap - 3.0 else C_)
            tr.step(n, dt)
        self.push({"T": T1, "x": tr.position, "v": tr.speed, "dw": False, "dw_km": None, "dw_el": 0.0, "ridx": None,
                   "dep0": True, "hold": 0.0, "phase": "exit"})
        self.traj.append((T1, tr.position, tr.speed, "exit", "", n))

    @property
    def finished(self):
        return self.phase in ("exit", "done") or self.suspended


def _rec(u, env, raw, pre, r, T1, sim):
    """1歩の記録（表・図・物差しのため）。"""
    rec = {"T": T1, "train": u.name, "driver": u.driver_name, "x": env.position, "v": env.speed, "a": pre["a"],
           "dw": 1 if pre["dw"] else 0, "mode": env.current_mode, "val": float(env.last_llm_reward), "r": float(r),
           "section": env.section, "delay": float(raw.get("total_delay", 0.0)),
           "clear": float(raw.get("forward_clear_remaining_time", 0.0)),
           "hdev": float(raw.get("headway_deviation", 0.0)), "hf": float(raw.get("headway_forward", 0.0)),
           "hb": float(raw.get("headway_backward", 0.0)), "sig": float(raw.get("signal_speed", 0.0)),
           "vstd": float(raw.get("v_std", 0.0)), "held": 1 if env.held_by_signal else 0,
           "fwd_gap_m": (env.fowerd_train_remaining_distance * 1000.0) if env.fowerd_train is not None else np.nan,
           "dwell_min": float(raw.get("dwell_min", CFG.DWELL_MIN)), "dwell_el": float(raw.get("dwell_elapsed", 0.0)),
           "phase": raw.get("phase", ""), "limit": float(raw.get("speed_limit", 0.0)),
           # 【2026-11-26】dw は動く前の状態。raw_sec・raw_x・raw_dw は生の状態（hf・hb・hdev と同じもの）の区間・位置・停車中か
           # （着いた歩の生の状態は停車に入る前の値で作られ、section＝env.section〔停車に入ったあと〕と食い違う。間隔の標準表はこの3つで引く）。
           # hstd は使った標準の偏り、hdev_single は本体の表（単独版）で引いた乖離（hw_std="single" なら hdev と同じ）
           "raw_sec": int(raw.get("section", env.section)), "raw_x": float(raw.get("position", env.position)),
           "raw_dw": 1 if float(raw.get("is_dwelling", 0.0)) >= 0.5 else 0, "hstd": float(raw.get("headway_std_imbalance", 0.0)),
           "hdev_single": (float(raw.get("headway_forward", 0.0)) - float(raw.get("headway_backward", 0.0))
                           - env.headway_table.standard(int(raw.get("section", env.section)), float(raw.get("position", env.position))))
                          if env.backward_train is not None else 0.0}
    if sim.rule_score:
        import rule_reward_ymulti as rr
        rec["rule"] = float(rr.evaluate(dict(raw)))
    return rec


# =============================================================================
# シミュレータ
# =============================================================================
class MultiTrainSim:
    def __init__(self, reward_predictor=None, est_method="tstd", stop_mode="rough", rule_score=False,
                 record_trans=False, ato_factory=None, hw_std=None):
        """hw_std: 列車間隔の乖離の標準。"ma"＝マルチの間隔の標準表（全列車が標準運転・定時なら0）・"single"＝本体の表（単独版の場面で作った表）・
        None＝路線の既定（ma_headway_table_ymulti.default_mode。5駅 "ma"・今の2区間 "single"）。2026-11-26"""
        import ma_headway_table_ymulti as MHT
        self.hw_std = MHT.default_mode() if hw_std is None else str(hw_std)
        if self.hw_std not in ("ma", "single"):
            raise ValueError(f"hw_std は 'ma' か 'single': {hw_std!r}")
        self.hw_table = MHT.MAHeadwayTable() if self.hw_std == "ma" else None
        self.predictor = reward_predictor
        self.est_method = est_method
        self.stop_mode = stop_mode
        self.rule_score = bool(rule_score)
        self.record_trans = bool(record_trans)
        self._pool = []
        self._ato_factory = ato_factory
        self.units = []
        self.T = 0.0
        self.dt = 1.0

    # ---- 環境の使い回し（報酬NN・路線の表を1つに） ----
    def pool_get(self):
        if self._pool:
            return self._pool.pop()
        return TrainAgentEnv(1.0, reward_predictor=self.predictor, stop_mode=self.stop_mode, long_dwell_obs=True,
                             est_method=self.est_method)

    def pool_put(self, env):
        self._pool.append(env)

    def make_ato(self):
        return self._ato_factory()

    def make_trans(self, u, env, pre, r, obs, done, was_dw):
        """学習用の1遷移（学習の Actor が差し替える。既定は素の組）。"""
        return (pre["obs"], pre["a"], float(r), obs, bool(done), np.array(env.forbidden_action),
                float(pre["dt"]), bool(was_dw), bool(env.is_dwelling))

    # ---- 組み立て ----
    def setup(self, scen, drivers):
        """scen（ma_scenarios_ymulti のシナリオ）と、運転者の列（列車ごと。足りなければ最後のものを繰り返す）で組む。"""
        for u in self.units:
            if isinstance(u, LifeUnit) and u.env is not None:
                self.pool_put(u.env)
        self.scen = scen
        self.beta = float(scen.get("beta", 0.0))
        self.suspended = False
        self.suspend_reason = ""
        self.dispatch_dwell = {}
        self.units = []
        trains = scen["trains"]
        lives = []
        for i, tr in enumerate(trains):
            drv = drivers[min(i, len(drivers) - 1)]
            lives.append(LifeUnit(tr["name"], tr["D"], tr.get("delay", 0.0), tr.get("extra"), drv))
            if scen.get("origin_gap") is not None:
                lives[-1].origin_gap = float(scen["origin_gap"])      # 【2026-12-17】東陽町の最小の間隔（テストケース案）
            if scen.get("platform_fix") is not None:
                lives[-1].platform_fix = bool(scen["platform_fix"])
        head_D = lives[0].D
        if scen.get("replay"):
            rp = scen["replay"]
            if rp.get("std_lead"):
                # 【2026-11-25】5駅の「ダイヤどおりの先行」は標準運転の走行表（std_lead_controls）
                ctr = std_lead_controls()
                for si, sec in dict(rp.get("forward_dwell") or {}).items():
                    _apply_dwell(ctr, ROUTE[int(si) + 1], float(sec))
            else:
                tmp = self.pool_get()
                ctr = read_controls(tmp, rp["csv"], rp.get("forward_dwell"))
                self.pool_put(tmp)
            base = head_D - float(rp["headway"])
            D_rp = head_D - CFG.STD_DEPARTURE_INTERVAL
            if TOZAI and rp.get("lead"):
                # 【2026-12-04 東西線】先頭の前の「ダイヤどおりの先行」は、そのケースの間隔で遅れなく走る列車にする（ダイヤ＝実際に東陽町を出た時刻）。
                # 山形のように運転間隔140秒前をダイヤにすると、110秒のケースでは先行が30秒遅れて見え、先行の遅れで分かれる規則（v31）が変わる
                D_rp = base
            if TOZAI and not rp.get("std_lead"):
                _timetable_holds(ctr, base, D_rp)
            self.units.append(ReplayUnit("先行(走行表)", ctr, base, D_rp))
        self.units += lives
        if scen.get("tail"):
            tl = scen["tail"]
            D_t = lives[-1].D + float(tl.get("interval", CFG.STD_DEPARTURE_INTERVAL))
            dl = float(tl.get("delay", 0.0))
            tu = TailUnit("後続(モデル)", D_t, dl, None)
            if TOZAI:
                # 【2026-12-04 東西線】後続モデルは BackwardTrainTozai（東陽町が始発・時刻表より早く出ない・自分の時刻表に対して遅延回復）
                tu.bt = ChainBTTozai(D_t, delay=dl, dwell_extra=float(tl.get("dwell_extra", 0.0)))
            else:
                tu.bt = ChainBT(dwell=float(tl.get("dwell", CFG.STD_DWELL)), dispatch=None, start_offset_s=0.0)
            tu.bt.track_gap = False
            self.units.append(tu)
        for a, b in zip(self.units[:-1], self.units[1:]):
            a.follower, b.leader = b, a
        # 指令
        self.dispatches = []
        d = scen.get("dispatch")
        if d:
            dtype, st = d["type"], int(d["station"])
            info = CFG.DISPATCH_TYPES[dtype]
            dwell = d.get("dwell")
            if dwell is None:
                dwell = info["forward_dwell"] if info["forward_dwell"] else (CFG.STD_DWELL + info["clear_bonus"])
                if TOZAI:
                    # 【2026-12-04 東西線】指令の停車は「山形の値＋（駅の標準停車−30秒）」（単独の学習の場面 apex_ymulti.sample_scenario と同じ）
                    dwell = (info["forward_dwell"] if info["forward_dwell"] else (30.0 + info["clear_bonus"])) + CFG.std_dwell(st) - 30.0
            target = d.get("train", 0)
            if target == "replay":
                rp = self.units[0]
                _apply_dwell(rp.controls, ROUTE[st + 1], float(dwell))
                rp.events = []
                for ridx in range(1, LAST + 1):
                    a_, d_ = _csv_arr_dep(rp.controls, ROUTE[ridx])
                    if a_ is not None:
                        rp.add_event(rp.base + a_, "arr", ridx)
                    if d_ is not None:
                        rp.add_event(rp.base + d_, "dep", ridx)
                aff = rp
            else:
                aff = lives[int(target)]
                self.dispatch_dwell[(aff.name, st)] = float(dwell)
            self.dispatches.append({"type": dtype, "station": st, "unit": aff, "done": False, "dwell": float(dwell),
                                    "text": d.get("text")})
        # 時計: 最も早い進入の発車の60秒前から
        T0 = min(u.planned_dep0 for u in lives) - 60.0
        if self.units[0].kind == "replay":
            T0 = min(T0, self.units[0].base - 1.0)
        self.T = math.floor(T0)
        self.T_end = max(u.D + u.delay0 for u in lives) + CFG.total_scheduled_time() + CFG.TIME_OVER_MARGIN_S + 120.0
        for u in self.units:
            if isinstance(u, LifeUnit):
                u.start(self, self.T)
            elif isinstance(u, ReplayUnit):
                u.place(self.T)
            elif isinstance(u, TailUnit):
                u.bt.start_offset_s = max(0.0, (u.sched0 + u.delay0) - self.T)
                if TOZAI:
                    u.bt.time = float(self.T)            # 東西線の後続モデルはシミュレータの通算時刻で動く（ChainBTTozai）
                u.start(self.T)
        self._deliver_dispatches(self.T)
        return self

    def setup_units(self, units, T0, T_end):
        """一致テスト用: 組んだ列車の列でそのまま始める（leader/follower はつないでおくこと）。"""
        self.units = units
        self.beta = 0.0
        self.suspended = False
        self.suspend_reason = ""
        self.dispatch_dwell = {}
        self.dispatches = []
        self.T = float(T0)
        self.T_end = float(T_end)
        return self

    # ---- 指令を配る ----
    def _deliver_dispatches(self, T):
        """当該の列車が当該駅の1つ手前の駅を発車した時刻に、**後ろの全列車**へ指令を配る（2026-11-18・利用者の判断）。

        利用者（11/18）:「指令交信は全列車が観測することができ、駅間に停車しないよう、前の列車の手前の駅で停車するようにします。
        運転再開後列車の到着間隔をそろえながら運転を行えるのがベストです」。当該の列車が当該駅 S に止まると、すぐ後ろの列車は S の手前、
        その後ろは「前の列車が止まる駅」の手前……と1駅ずつ手前で待つ。当該の列車から k 本後ろの列車にとって、前の列車が止まる駅は S−(k−1)。
        各列車の環境には、本体と同じ意味（先行が当該駅に止まる）で「当該駅 = S−(k−1)」の指令を渡す（指令の種類は当該の列車のもの。
        DQN の観測は種類の one-hot と「当該駅が次駅か・2駅以上先か」だけ）。当該駅が羽前成田以前になる列車（まだ進入中）は、
        後続モデル（ChainBT）に「前の列車が留まる駅」を渡して、その手前で待たせる。当該の列車より前の列車には配らない
        （本体の指令は「先行が止まる」の意味しか持たず、前の列車には関係がない）。
        11/16 までは、すぐ後ろの列車にだけ配っていた（2本後ろの列車は前の列車の後ろで駅間に止まった。MA20 で354〜377秒）。"""
        for d in self.dispatches:
            if d["done"]:
                continue
            aff = d["unit"]
            t_dep = aff.event("dep", d["station"], T)     # 当該駅の1つ手前の駅（経路の番号は station）
            if t_dep is None:
                continue
            d["done"] = True
            S = int(d["station"])
            # 待つ指令（急病人・ドア・非常停止ボタン・人身事故）だけ1駅ずつ手前へずらす。出発してよい指令（運転調整）は誰も手前で待たないので、
            # 全列車に当該駅 S のまま配る（本体の v24: 出発したあと当該駅が次駅のあいだは団子運転の帯）
            hold = bool(CFG.DISPATCH_TYPES[d["type"]]["hold_recommended"])
            i = self.units.index(aff)
            k = 0
            prev, st_prev = aff, S
            for u in self.units[i + 1:]:
                if not isinstance(u, (LifeUnit, TailUnit)):
                    continue
                k += 1
                # この列車の前の列車が止まる駅（STATION_INDICES の番号。0=羽前成田）。待つ指令なら1本ごとに1駅ずつ手前へ（S−(k−1)）。
                # 【2026-11-25・5駅】ただし前の列車が、指令を受けた時点で自分の待つ駅（st_prev−1。経路の番号は st_prev）をもう出ていたら、
                # 前の列車は st_prev の手前の駅間で止まるので、この列車は前の列車が出た駅（st_prev−1）で待つ（st_k = st_prev）。
                # 利用者の決めた「前の列車の手前の駅で停車」を、前の列車が実際に止まる所で数える。今の2区間の固定のケース（MA19〜MA23）は
                # どの列車も待つ駅を出る前に指令を受けるので変わらない。5駅の M5_19 では、羽前成田を10秒前に出た D の後ろの E が
                # 羽前成田で待たずに出て駅間で止まっていた（328秒）
                if not hold or k == 1:
                    st_k = S
                elif prev.event("dep", st_prev, T) is not None:
                    st_k = st_prev
                else:
                    st_k = st_prev - 1
                prev, st_prev = u, st_k
                msg = {"type": d["type"], "station": st_k}
                if d.get("text"):
                    msg["text"] = d["text"]
                if isinstance(u, LifeUnit) and u.phase == "agent":
                    if st_k >= 1 and not u.takeover:
                        u.env.deliver_dispatch(msg, t_dep)
                elif isinstance(u, LifeUnit) and u.phase in ("wait", "approach"):
                    if u.bt is not None:
                        u.bt.hold_ridx, u.bt.hold_type = (st_k + 1 if st_k >= -1 else None), d["type"]
                    # 【2026-12-04 東西線】ホームに現れる前の列車（後続モデルなし）は、当該駅が東陽町なら前の列車がホームを出るまで現れない
                    # （_platform_free）ので、当該駅が木場より先の指令だけ運転者に替わるときに渡す
                    if st_k >= 1:
                        u.pending_dispatch = (msg, t_dep)
                elif isinstance(u, TailUnit):
                    u.bt.hold_ridx, u.bt.hold_type = (st_k + 1 if st_k >= -1 else None), d["type"]
                d.setdefault("chain", []).append((u.name, k, st_k))

    # ---- 1歩 ----
    def step(self):
        T, dt = self.T, self.dt
        for u in self.units:
            u.decide_move(self, T, dt)
        self._deliver_dispatches(T + dt)
        for u in self.units:
            u.finish(self, T + dt)
        self.T = T + dt

    @property
    def done(self):
        if self.suspended or self.T >= self.T_end:
            return True
        return all(u.finished for u in self.units if isinstance(u, LifeUnit))

    def run(self, max_steps=20000, until_tail=False):
        """until_tail=True（評価用・2026-12-04）なら、最後尾の後ろの後続モデルが終着に着くまで走らせる（W の各駅の間隔に後続を数えるため。
        走らせた列車が終着に着いた時点で止めると、後続モデルの遅れが大きいケース〔M5_16〕では鮎貝・四季の郷で最後尾と後続の間隔が数えられなかった）。"""
        n = 0
        while not self.done and n < max_steps:
            self.step()
            n += 1
        # 退出の列車を、最後の列車が着いてから少し走らせる（終着の発車の記録のため）
        tail_steps = 0
        while not self.suspended and tail_steps < 90 and any(
                isinstance(u, LifeUnit) and u.phase == "exit" and u.event("dep", LAST) is None for u in self.units):
            self.step()
            tail_steps += 1
        if until_tail:
            n2 = 0
            while (not self.suspended and n2 < max_steps and self.T < self.T_end + 600.0 and any(
                    u.kind == "tail" and u.event("arr", LAST) is None for u in self.units)):
                self.step()
                n2 += 1
        return self

    # ---- ルール貪欲（お手本・基準）----
    def rule_greedy(self, u):
        """許されるノッチを1歩ずつ試し、ルール報酬が最も高いもの（同じ値なら今のノッチ。停車中は待機）。
        試す歩は、前の列車はもう動いた T+1、後ろの列車はまだ T の状態で見る（設計図 §4.6）。"""
        env = u.env
        snap = env.snapshot()
        forb = list(env.forbidden_action)
        if env.is_dwelling:
            order = [B_, P_]
        else:
            last = int(env.pre_action)
            order = [last] + [a for a in (C_, P_, B_) if a != last]
        best, bv = None, -1e9
        for a in order:
            if forb[a]:
                continue
            env.restore(snap)
            env.reward_mode = "rule"
            env.begin_step(a)
            env.advance()
            env.finish_step()
            v = float(env.last_llm_reward)
            if v > bv + 1e-9:
                best, bv = a, v
        env.restore(snap)
        return best if best is not None else B_
