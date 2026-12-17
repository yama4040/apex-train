# -*- coding: utf-8 -*-
"""
複数駅間版の Apex DQN（**走行用と停車用でQネットワークを分ける版**・2026-10-05）。

`apex_ymulti.py`（Q網1つ）は残してあり、結果を比べられる。出力は同じ `data_ymulti/` に
`<日時>_split` という名前で書く。シナリオ・テストケース・リプレイ・テスト出力の書式は
`apex_ymulti.py` のものをそのまま使う。

■ 設計（B案）
  1. **Q網を2つに分ける**
       走行用 … 観測58次元 → 3行動（惰行 / 力行 / 制動）
       停車用 … 観測58次元 → 2行動（待機 / 発車）
     停車中はもともと3ノッチを2択に読み替えて惰行を禁止していた。網を分けると、
     1秒刻みで最大420歩続く停車の遷移と、0.1秒刻みの駅接近の遷移が同じ網を奪い合わなくなる。
  2. **区間と停車の境目では、もう一方の網の値を引き継いで学習する**（エピソードは通しのまま）
       白兎に着いた遷移の目標値 … r + γ・max Q_停車(着いた状態)
       駅を発車した遷移の目標値 … r + γ・max Q_走行(発車直後の状態)
     境目で打ち切る（done にする）と、各区間が目先の報酬だけを最適化し、
     「白兎に遅れて着くと後が苦しい」「停車判断が次の区間の機外停車に響く」を学べない。
  3. **学習の開始点を散らす**
     Actor は自分が走ったエピソードの「白兎に着いた瞬間」と「駅を発車した瞬間」の環境を
     `EnvironmentYMulti.snapshot()` で保存しておき、`--seg-start-prob`（既定0.4）の確率で
     そこから再開する。**先行・後続は前の区間や停車で実際に進んだ位置・速度のまま**引き継がれる。
     保存が無いうち（学習の最初）は通常どおり羽前成田から始める。
     再開したエピソードも終点まで走る（境目での価値の引き継ぎを保つため）。

■ リプレイ
  走行用と停車用で別々に持つ。停車用の優先度補正（発車判断の窓・待ち続けの尾・発車の遷移）と
  停車中だけのnステップリターンは `apex_ymulti.py` と同じ。

■ 規則どおりの走りの経験を混ぜる・走行中も n ステップ（2026-11-10・利用者の判断・設計メモ §10.93〜§10.94）
  `--demo-prob`（既定0.2）の確率で、エピソードの途中から終点まで**規則どおりの走り**（ルール報酬の1歩貪欲。停車中も
  規則どおり）に切り替える。切り替える歩は 0〜`--demo-switch-max`（既定300）の一様乱数（0 なら最初から規則どおり）。
  それまでは DQN が今までどおり走るので、**DQN が実際に通る状態から規則どおりに続けたときの経験**が入る
  （加速の途中の「力行1歩 − 制動1歩」は、DQN の走りで続けると同点・規則どおりに続けると +3 で、DQN は後者を経験していなかった）。
  行動は制限しない（DQN が選ぶ歩・テストは今までどおり。規則どおりの走りは経験を足すだけ）。走行中の遷移も
  `--run-nstep`（既定3。Ape-X の既定）歩先までの実際の報酬で学ぶ（以前は停車中だけ5歩）。
  `--demo-prob 0 --run-nstep 1` で 11/10 までと同じ。学習の記録（到達率・平均報酬・history.csv）は DQN だけで走ったエピソードで数える。

使い方:
    uv run python apex_ymulti_split.py --stop-mode rough       # 11/10 からの既定（規則どおりの走りの経験を混ぜる・走行中も3ステップ）
    uv run python apex_ymulti_split.py --stop-mode rough --demo-prob 0 --run-nstep 1   # 11/10 までと同じ
    uv run python apex_ymulti_split.py                         # 既定（Actor 6並列・Double DQN）
    uv run python apex_ymulti_split.py --reward rule           # 報酬NN無しで構造を検証
    uv run python apex_ymulti_split.py --seg-start-prob 0      # 途中開始なし（網の分割だけ）
"""
import os
import sys
import gc
import csv
import json
import time
import ctypes
import random
import argparse
import datetime
from collections import deque, Counter

import numpy as np
# 【2026-10-12】`uv run` で起動すると、Ray が「uv の環境をワーカーにも用意する」ためにプロジェクトのフォルダ全体を
# 固めて送ろうとし、上限 512MB を超えて ray.init() が失敗する（評価済みデータやバックアップが増えて 552MB になった）。
# 1台のマシンで同じ仮想環境を使うので送る必要はない。Ray の uv 連携を切っておく（import ray より前に設定する必要がある）
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
import ray
import tensorflow as tf

import apex_ymulti as base
from apex_ymulti import (sample_scenario, TEST_CASES, Replay, free_ray_refs, run_test_cases,
                         NUM_STATES, DWELL_PRIORITY, DWELL_TAIL_PRIORITY, DWELL_DEPART_PRIORITY,
                         DWELL_DECISION_WINDOW, DWELL_NSTEP)
from actions import Actions
from model_ymulti import QNetworkN

import config_ymulti as CFG
from environment_ymulti import EnvironmentYMulti

try:
    import psutil
except ImportError:
    psutil = None

NUM_RUN_ACTIONS = 3
# 停車用の網の行動 → 環境に渡す行動（0=待機, 1=発車）
DWELL_ACTIONS = [int(Actions.deceleration), int(Actions.acceleration)]
NUM_DWELL_ACTIONS = len(DWELL_ACTIONS)

SEG_START_PROB = 0.4        # 保存した境目から再開する確率
POOL_SIZE = 64              # Actor ごとに保存しておく境目の数（種類ごと）
RUN_BATCHES, RUN_BATCH_SIZE = 64, 512      # 1サイクルあたり（apex_ymulti と同じ）
DWELL_BATCHES, DWELL_BATCH_SIZE = 16, 256  # 停車用（遷移が少ないので小さめ）
TARGET_SYNC = 10            # 【2026-10-29】ターゲットネットを何サイクルごとに同期するか（以前は毎サイクル＝1）
# 【2026-11-10 利用者の判断・設計メモ §10.93〜§10.94】規則どおりの走りの経験を混ぜる・走行中も n ステップ
RUN_NSTEP = 3               # 走行中の遷移の n ステップ（Ape-X の既定。以前は1）
DEMO_PROB = 0.2             # エピソードの途中から終点まで規則どおりの走りに切り替える確率（0 で今までどおり）
DEMO_SWITCH_MAX = 300       # 切り替える歩は 0〜この値の一様乱数（0 なら最初から規則どおり）


def _hide_gpu():
    """Actor・Tester は CPU で動かす（Ray では各部品が別プロセスなので必ず成功する）。"""
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass        # 同じプロセスで既に初期化済み（Rayを使わない試験のときだけ起きる）


def dwell_mask(forbidden3):
    """環境の [惰行, 力行, 制動] 禁止フラグ → 停車用の網の [待機, 発車] 禁止フラグ。"""
    f = np.asarray(forbidden3, dtype=bool)
    return f[..., [2, 1]]


def to_dwell_index(env_action):
    return 1 if int(env_action) == int(Actions.acceleration) else 0


def failure_value_known(env):
    """失敗した歩を評価できる報酬か（ルール報酬、または特徴量に fail_end を持つ報酬NN。2026-10-23 v12）。"""
    if env.reward_predictor is None:
        return True
    return "fail_end" in (getattr(env.reward_predictor, "state_cols", None) or [])


def episode_end_target(env, reward, done, gamma_step, gamma_1s, absorb_s, fail_known):
    """終わり方の扱い（2026-10-23 v12・利用者の判断）。返り値は (遷移に書く報酬, 目標値で done として扱うか)。

    運転見合わせ（suspended）は**打ち切り**: エピソードは終えるが、目標値は次の状態の価値を引き継ぐ（done にしない）。
        以前は done で、その先の正の報酬を失うため、人身事故で留まるべき列車が状況③でも発車していた。
    失敗は、失敗した状態に**その評価のまま absorb_s 秒留まった**とみなした値を足す（評価は失敗を知る報酬NN〔LLM の評価〕か
        ルール報酬の値。知らない旧い報酬NNなら FAIL_RULE_VALUE）。1歩分の評価だけでは、打ち切りで失う正の報酬より小さく効かない。
        評価が中立（0.5）を超えても、失敗のあとを得にはしない（0.5で頭打ち）。評価0.0・180秒なら約 −72.6。
    """
    if not done:
        return reward, False
    if getattr(env, "suspended", False) and not env.failed:
        return reward, False
    if env.failed:
        v = env.last_llm_reward if fail_known else CFG.FAIL_RULE_VALUE
        v = min(float(v), 0.5)
        n = max(int(round(absorb_s)), 0)
        tail = (v - 0.5) * (1.0 - gamma_1s ** n) / (1.0 - gamma_1s)
        return reward + gamma_step * tail, True
    return reward, True


def ontime_dwell_action(env):
    """白兎の停車で、ルール報酬が高い方（定刻に発車。塞がれている・指令で待つなら待機）を選ぶ（2026-10-23・利用者の判断）。

    区間1の通常運転の経験を増やすため。DQN は白兎で発車を10秒ほど遅らせて遅延回復モードに入る局所解に落ち、
    定刻に発車した区間1をほとんど走っていなかった（設計メモ §10.52）。同じ値なら待機（最低停車の前は発車できない）。
    """
    import rule_reward_ymulti as RR
    snap = env.snapshot()
    best, bv = int(Actions.deceleration), -1e9
    for a in (int(Actions.deceleration), int(Actions.acceleration)):
        if env.forbidden_action[a]:
            continue
        env.restore(snap)
        env.step(a)
        v = RR.evaluate(dict(env.last_raw_state))
        if v > bv + 1e-9:
            best, bv = a, v
    env.restore(snap)
    return best


def rule_greedy_action(env, last_run=None):
    """規則どおりの走り（ルール報酬の1歩貪欲）の行動（2026-11-10・利用者の判断・設計メモ §10.94）。

    選び方は `check_reward_sanity_ymulti.rule_greedy` と同じ: 許されるノッチを1歩ずつ試し、ルール報酬が最も高いもの
    （同じ値なら今のノッチ `last_run`）。停車中は待機と発車で、同じ値なら待機（最低停車の前は発車できない）。
    試す歩は環境の報酬をルール報酬にして進める（報酬NN の推論を省く。環境の `_evaluate` のルール報酬の値は
    `rule_reward_ymulti.evaluate(last_raw_state)` と同じ）。保存した状態に戻すと報酬の設定も元に戻るので、
    呼び出し側が実際に進める歩は今までどおり報酬NN で採点される。
    """
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
    if env.is_dwelling:
        order = [B_, P_]
    else:
        trial = [C_, P_, B_]
        order = ([last_run] if last_run in trial else []) + [a for a in trial if a != last_run]
    best, bv = None, -1e9
    for a in order:
        if forb[a]:
            continue
        env.restore(snap)
        env.reward_mode = "rule"
        env.step(a)
        v = float(env.last_llm_reward)
        if v > bv + 1e-9:
            best, bv = a, v
    env.restore(snap)
    return best if best is not None else B_


def to_nstep_split(raw, n_dwell, n_run=1):
    """停車中に始まる遷移を n_dwell ステップ、走行中に始まる遷移を n_run ステップのリターンに畳む
    （考え方は apex_ymulti.to_nstep と同じ。走行中は 2026-11-10 から既定3）。

    要素は10要素 `(state, action, reward, next_state, done, next_forbidden3, gamma, 優先度補正,
    is_dwelling, next_is_dwelling)`。畳んだ窓が発車・到着をまたいだ場合は、最後の遷移の
    next_is_dwelling が残るので、目標値はその局面の網で評価される。
    """
    n_dwell = max(1, int(n_dwell))
    n_run = max(1, int(n_run))
    if n_dwell == 1 and n_run == 1:
        return list(raw)
    out, L = [], len(raw)
    for i, tr in enumerate(raw):
        n = n_dwell if tr[8] else n_run
        R, G, last = 0.0, 1.0, tr
        for k in range(n):
            j = i + k
            if j >= L:
                break
            R += G * raw[j][2]
            G *= raw[j][6]
            last = raw[j]
            if raw[j][4]:
                break
        out.append((tr[0], tr[1], R, last[3], last[4], last[5], G, tr[7], tr[8], last[9]))
    return out


def _gather(q, a):
    return np.take_along_axis(q, np.asarray(a, dtype=np.int64)[:, None], axis=1)[:, 0]


# =============================================================================
# Actor
# =============================================================================
@ray.remote
class ActorSplit:
    def __init__(self, pid, epsilon, gamma, time_step, reward_mode, seed,
                 dwell_nstep=DWELL_NSTEP, dwell_priority=DWELL_PRIORITY,
                 seg_start_prob=SEG_START_PROB, stop_mode="precise",
                 fail_absorb_s=CFG.FAIL_ABSORB_S, ontime_prob=CFG.ONTIME_DEPART_PROB, long_dwell_obs=False,
                 run_nstep=RUN_NSTEP, demo_prob=DEMO_PROB, demo_switch_max=DEMO_SWITCH_MAX):
        _hide_gpu()
        self.pid = pid
        self.epsilon = epsilon
        self.time_step = time_step
        self.__gamma = gamma
        self.dwell_nstep = int(dwell_nstep)
        # 【2026-11-10】走行中の n ステップ・規則どおりの走りに切り替える確率と歩
        self.run_nstep = int(run_nstep)
        self.demo_prob = float(demo_prob)
        self.demo_switch_max = max(0, int(demo_switch_max))
        self._demo, self._demo_switch = False, None
        self.dwell_priority = float(dwell_priority)
        self.seg_start_prob = float(seg_start_prob)
        self.rng = random.Random(seed)
        self.env = EnvironmentYMulti(time_step, reward_mode=reward_mode, stop_mode=stop_mode, long_dwell_obs=long_dwell_obs)
        ns = self.env.num_states          # 【2026-10-23】観測の次元は環境から（長い停車の観測なら63）
        # 【2026-10-23 v12】終わり方の扱い・白兎の定刻発車の経験
        self.fail_absorb_s = float(fail_absorb_s)
        self.fail_known = failure_value_known(self.env)
        self.ontime_prob = float(ontime_prob)
        self._ontime = False
        # 【2026-10-16】ざっくり停止では駅手前の優先度を上乗せしない（停止位置の精度は学習のあとに TASC で補正する。
        # 上乗せ〔駅で最大50.5倍〕のままだと、駅手前の遷移が1秒刻みになっても優先度の質量の大半を占める）
        self.station_ramp = (stop_mode == "precise")
        self.qrun = QNetworkN(ns, NUM_RUN_ACTIONS)
        self.qdwell = QNetworkN(ns, NUM_DWELL_ACTIONS)
        s0 = np.atleast_2d(self.env.reset())
        self.qrun(s0)
        self.qdwell(s0)
        spec = [tf.TensorSpec(shape=[None, ns], dtype=tf.float32)]
        self.pred_run = tf.function(lambda x: self.qrun(x, training=False), input_signature=spec)
        self.pred_dwell = tf.function(lambda x: self.qdwell(x, training=False), input_signature=spec)
        # 境目の保存（"arrive"＝中間駅に着いた瞬間 / "depart"＝駅を発車した瞬間）
        self.pool = {"arrive": deque(maxlen=POOL_SIZE), "depart": deque(maxlen=POOL_SIZE)}

    @property
    def gamma(self):
        return self.__gamma ** (self.env.time_step / self.time_step)

    def _start(self):
        kinds = [k for k, v in self.pool.items() if v]
        if kinds and self.rng.random() < self.seg_start_prob:
            kind = self.rng.choice(kinds)
            out = self.env.restore(self.rng.choice(self.pool[kind])), kind
        else:
            out = self.env.reset(**sample_scenario(self.rng)), "full"
        # 【2026-10-23】この確率で、白兎の停車をルール報酬の貪欲で決める（定刻に発車した区間1の経験を増やす）
        self._ontime = out[1] in ("full", "arrive") and self.rng.random() < self.ontime_prob
        # 【2026-11-10】この確率で、途中（0〜demo_switch_max 歩の一様乱数）から終点まで規則どおりの走りに切り替える
        self._demo = self.demo_prob > 0 and self.rng.random() < self.demo_prob
        self._demo_switch = self.rng.randint(0, self.demo_switch_max) if self._demo else None
        return out

    def _choose(self, state, dwelling, forbidden3):
        x = tf.convert_to_tensor(np.asarray(state, dtype=np.float32)[None, :])
        if dwelling:
            qs = self.pred_dwell(x).numpy()[0]
            mask = dwell_mask(forbidden3)
        else:
            qs = self.pred_run(x).numpy()[0]
            mask = np.asarray(forbidden3, dtype=bool)
        if self.rng.random() < self.epsilon:
            idx = self.rng.choice([i for i in range(len(qs)) if not mask[i]])
        else:
            m = qs.copy()
            m[mask] = -np.inf
            idx = int(np.argmax(m))
        return idx, (DWELL_ACTIONS[idx] if dwelling else idx)

    def rollout(self, weights):
        run_w, dwell_w = weights
        for v, w in zip(self.qrun.variables, run_w):
            v.assign(w)
        for v, w in zip(self.qdwell.variables, dwell_w):
            v.assign(w)

        state, start_kind = self._start()
        env = self.env
        raw, ep_reward, steps, done = [], 0.0, 0, False
        n_snap = 0
        last_run, demo_steps = None, 0
        while not done and steps < 12000:
            dwelling = env.is_dwelling
            demo_now = self._demo and steps >= self._demo_switch
            if demo_now:
                # 【2026-11-10】規則どおりの走り（ルール報酬の1歩貪欲。停車中も規則どおり）
                env_action = rule_greedy_action(env, last_run)
                idx = to_dwell_index(env_action) if dwelling else int(env_action)
                demo_steps += 1
            elif dwelling and self._ontime and env.dwell_station_index == 1:
                env_action = ontime_dwell_action(env)
                idx = to_dwell_index(env_action)
            else:
                idx, env_action = self._choose(state, dwelling, env.forbidden_action)
            if dwelling:
                corr = (self.dwell_priority if env.dwell_elapsed <= DWELL_DECISION_WINDOW
                        else DWELL_TAIL_PRIORITY)
            elif self.station_ramp:
                corr = (0.1 - (min(max(env.station_remaining_distance, 0.0), 0.1) + 0.001)) * 500 + 1
            else:
                corr = 0.5                       # 駅から100m以上離れたところと同じ値（上乗せなし）
            gamma = self.gamma
            next_state, reward, done = env.step(env_action)
            ep_reward += reward
            if env.executed_action is not None:     # 環境が行動を読み替えた場合に合わせる
                idx = to_dwell_index(env.executed_action) if dwelling else int(env.executed_action)
            if not dwelling:
                last_run = int(env.executed_action) if env.executed_action is not None else int(env_action)
            next_dwelling = env.is_dwelling
            if dwelling and not next_dwelling:
                corr = DWELL_DEPART_PRIORITY
            # 【2026-10-23 v12】運転見合わせは打ち切り（価値を引き継ぐ）・失敗は失敗の評価のまま留まったとみなした値を足す
            r_t, d_t = episode_end_target(env, reward, done, gamma, self.__gamma, self.fail_absorb_s, self.fail_known)
            raw.append((state, idx, r_t, next_state, d_t, env.forbidden_action,
                        gamma, corr, dwelling, next_dwelling))
            # 境目を保存する（エピソードはそのまま続ける）
            if not done:
                if not dwelling and next_dwelling:
                    self.pool["arrive"].append(env.snapshot()); n_snap += 1
                elif dwelling and not next_dwelling:
                    self.pool["depart"].append(env.snapshot()); n_snap += 1
            state = next_state
            steps += 1

        trans = to_nstep_split(raw, self.dwell_nstep, self.run_nstep)
        td = self._td_errors(trans)
        is_dw = np.array([t[8] for t in trans], dtype=bool)
        tr_run = [t for t, d in zip(trans, is_dw) if not d]
        tr_dw = [t for t, d in zip(trans, is_dw) if d]
        info = {"pid": self.pid, "steps": steps, "reward": ep_reward, "start": start_kind,
                "goal": env.goal_reached, "failed": env.failed, "reason": env.fail_reason,
                "snapshots": n_snap, "ontime": self._ontime, "suspended": bool(getattr(env, "suspended", False)),
                # 【2026-11-10】規則どおりの走りに切り替えたエピソード（学習の記録の到達率・平均報酬からは外す）
                "demo": bool(demo_steps > 0), "demo_steps": demo_steps}
        try:
            gc.collect()
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        return td[~is_dw], tr_run, td[is_dw], tr_dw, self.pid, info

    def _predict(self, fn, X):
        out = []
        for i in range(0, len(X), 512):
            out.append(fn(tf.convert_to_tensor(X[i:i + 512], dtype=tf.float32)).numpy())
        return np.concatenate(out, axis=0)

    def _td_errors(self, trans):
        S = np.vstack([t[0] for t in trans]).astype(np.float32)
        A = np.array([t[1] for t in trans])
        R = np.array([t[2] for t in trans], dtype=np.float32)
        NS = np.vstack([t[3] for t in trans]).astype(np.float32)
        D = np.array([t[4] for t in trans], dtype=np.float32)
        NF = np.vstack([t[5] for t in trans]).astype(bool)
        G = np.array([t[6] for t in trans], dtype=np.float32)
        DW = np.array([t[8] for t in trans], dtype=bool)
        NDW = np.array([t[9] for t in trans], dtype=bool)
        # 現在の Q（その遷移の局面の網で評価）
        q_run, q_dw = self._predict(self.pred_run, S), self._predict(self.pred_dwell, S)
        Q = np.where(DW, _gather(q_dw, np.where(DW, A, 0)), _gather(q_run, np.where(DW, 0, A)))
        # 次状態の価値（次の局面の網で評価）＝境目では網をまたいで引き継ぐ
        nq_run = self._predict(self.pred_run, NS) + NF * -1e12
        nq_dw = self._predict(self.pred_dwell, NS) + dwell_mask(NF) * -1e12
        V = np.where(NDW, nq_dw.max(axis=1), nq_run.max(axis=1))
        return R + G * (1.0 - D) * V - Q

    def get_memory(self):
        rss = (psutil.Process(os.getpid()).memory_info().rss / 1024 ** 3) if psutil else None
        return {"pid": self.pid, "memory_gb": rss, "pool": {k: len(v) for k, v in self.pool.items()}}


# =============================================================================
# Learner
# =============================================================================
@ray.remote(num_gpus=1)
class LearnerSplit:
    def __init__(self, time_step, double_dqn, long_dwell_obs=False, target_sync=1):
        devs = tf.config.list_physical_devices("GPU")
        if devs:
            try:
                tf.config.set_visible_devices(devs[0], "GPU")
            except RuntimeError:
                pass        # 同じプロセスで既に初期化済み（Rayを使わない試験のときだけ起きる）
        else:
            print("[Learner] GPUが見つかりません。CPUで実行します。")
        self.time_step = time_step
        self.double_dqn = double_dqn
        self.long_dwell_obs = bool(long_dwell_obs)
        ns = EnvironmentYMulti.NUM_STATES_LONG if self.long_dwell_obs else EnvironmentYMulti.NUM_STATES
        self.qrun, self.qrun_t = QNetworkN(ns, NUM_RUN_ACTIONS), QNetworkN(ns, NUM_RUN_ACTIONS)
        self.qdw, self.qdw_t = QNetworkN(ns, NUM_DWELL_ACTIONS), QNetworkN(ns, NUM_DWELL_ACTIONS)
        self.opt_run = tf.keras.optimizers.Adam(learning_rate=0.0001)
        self.opt_dw = tf.keras.optimizers.Adam(learning_rate=0.0001)
        # 【2026-10-29 利用者の判断】ターゲットネットは target_sync サイクル（1サイクル＝走行64・停車16回の更新）ごとに同期する。
        # 以前は毎サイクル同期で、Double DQN の目標の網が今の網とほぼ同じになり、過大評価を抑えきれなかった（10/28 の run は
        # 通常運転で Q が実際の割引収益より +10〜+15。設計メモ §10.64）。1 で今までどおり
        self.target_sync = max(1, int(target_sync))
        self.n_cycles = 0

    def define_network(self):
        env = EnvironmentYMulti(self.time_step, load_reward_predictor=False, reward_mode="rule",
                                long_dwell_obs=self.long_dwell_obs)
        s = np.atleast_2d(env.reset())
        for n in (self.qrun, self.qrun_t, self.qdw, self.qdw_t):
            n(s)
        self._sync()
        return self.qrun.get_weights(), self.qdw.get_weights()

    def _sync(self):
        self.qrun_t.set_weights(self.qrun.get_weights())
        self.qdw_t.set_weights(self.qdw.get_weights())

    def set_weights(self, weights):
        self.qrun.set_weights(weights[0])
        self.qdw.set_weights(weights[1])
        self._sync()
        return True

    def _next_value(self, NS, NDW, NF):
        """次状態の価値。次が停車なら停車用の網、走行なら走行用の網で評価する（Double DQN 対応）。"""
        m_run = tf.convert_to_tensor(NF.astype(np.float32) * -1e12)
        m_dw = tf.convert_to_tensor(dwell_mask(NF).astype(np.float32) * -1e12)
        qt_run = self.qrun_t(NS) + m_run
        qt_dw = self.qdw_t(NS) + m_dw
        if self.double_dqn:
            a_run = tf.argmax(self.qrun(NS) + m_run, axis=1)
            a_dw = tf.argmax(self.qdw(NS) + m_dw, axis=1)
        else:
            a_run = tf.argmax(qt_run, axis=1)
            a_dw = tf.argmax(qt_dw, axis=1)
        v_run = tf.reduce_sum(qt_run * tf.one_hot(a_run, NUM_RUN_ACTIONS), axis=1)
        v_dw = tf.reduce_sum(qt_dw * tf.one_hot(a_dw, NUM_DWELL_ACTIONS), axis=1)
        return tf.where(tf.convert_to_tensor(NDW), v_dw, v_run)

    def _update(self, net, opt, n_actions, minibatch):
        indices, weights, transitions = minibatch
        S, A, R, NS, D, NF, G, C, _DW, NDW = zip(*transitions)
        S = np.vstack(S).astype(np.float32)
        NS = np.vstack(NS).astype(np.float32)
        A = np.array(A)
        R = np.array(R, dtype=np.float32)
        D = np.array(D, dtype=np.float32)
        G = np.array(G, dtype=np.float32)
        NF = np.vstack(NF).astype(bool)
        NDW = np.array(NDW, dtype=bool)
        TQ = R + G * (1.0 - D) * self._next_value(NS, NDW, NF)
        w = tf.convert_to_tensor(np.asarray(weights, dtype=np.float32))
        with tf.GradientTape() as tape:
            Q = tf.reduce_sum(net(S) * tf.one_hot(A, n_actions), axis=1)
            td = TQ - Q
            loss = tf.reduce_mean(w * tf.square(td))
        grads = tape.gradient(loss, net.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 10.0)
        opt.apply_gradients(zip(grads, net.trainable_variables))
        return list(indices), td.numpy().tolist(), list(C)

    def update_network(self, run_minibatchs, dwell_minibatchs):
        out_run, out_dw = ([], [], []), ([], [], [])
        for mb in run_minibatchs:
            i, t, c = self._update(self.qrun, self.opt_run, NUM_RUN_ACTIONS, mb)
            out_run[0].extend(i); out_run[1].extend(t); out_run[2].extend(c)
        for mb in dwell_minibatchs:
            i, t, c = self._update(self.qdw, self.opt_dw, NUM_DWELL_ACTIONS, mb)
            out_dw[0].extend(i); out_dw[1].extend(t); out_dw[2].extend(c)
        self.n_cycles += 1
        if self.n_cycles % self.target_sync == 0:
            self._sync()
        try:
            gc.collect()
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        return (self.qrun.get_weights(), self.qdw.get_weights()), out_run, out_dw


# =============================================================================
# Tester
# =============================================================================
@ray.remote
class TesterSplit:
    def __init__(self, time_step, reward_mode, stop_mode="precise", long_dwell_obs=False):
        _hide_gpu()
        self.env = EnvironmentYMulti(time_step, reward_mode=reward_mode, stop_mode=stop_mode, long_dwell_obs=long_dwell_obs)
        self.qrun = QNetworkN(self.env.num_states, NUM_RUN_ACTIONS)
        self.qdw = QNetworkN(self.env.num_states, NUM_DWELL_ACTIONS)
        s = np.atleast_2d(self.env.reset())
        self.qrun(s)
        self.qdw(s)

    def test_play(self, weights, dir_name, file_name):
        self.qrun.set_weights(weights[0])
        self.qdw.set_weights(weights[1])
        self.qrun.save_weights(os.path.join(dir_name, file_name + ".weights.h5"))
        self.qdw.save_weights(os.path.join(dir_name, file_name + "_dwell.weights.h5"))

        def policy(state, env):
            f3 = env.forbidden_action
            x = np.atleast_2d(state)
            if env.is_dwelling:
                qs = np.array(self.qdw(x))[0]
                m = qs.copy()
                m[dwell_mask(f3)] = -np.inf
                idx = int(np.argmax(m))
                # CSV の Q列は [惰行, 力行, 制動]。停車中は惰行が無いので空欄、力行＝発車・制動＝待機
                return DWELL_ACTIONS[idx], ["", f"{qs[1]:.5f}", f"{qs[0]:.5f}"]
            qs = np.array(self.qrun(x))[0]
            m = qs.copy()
            m[np.asarray(f3, dtype=bool)] = -np.inf
            return int(np.argmax(m)), [f"{q:.5f}" for q in qs]
        return run_test_cases(self.env, policy, dir_name, file_name)


# =============================================================================
# main
# =============================================================================
def sample_batches(replay, n, size, beta):
    filled = replay.buffer_size if replay.is_full else replay.count
    if filled == 0:
        return []
    return [replay.sample_minibatch(size, beta) for _ in range(n)]


def main(num_actors=6, gamma=0.9975, time_step=1.0, reward_mode="auto", double_dqn=True,
         test_interval=100, dwell_nstep=DWELL_NSTEP, dwell_priority=DWELL_PRIORITY,
         seg_start_prob=SEG_START_PROB, dwell_batches=DWELL_BATCHES, dwell_batch_size=DWELL_BATCH_SIZE,
         stop_mode="precise", fail_absorb_s=CFG.FAIL_ABSORB_S, ontime_prob=CFG.ONTIME_DEPART_PROB,
         long_dwell_obs=True, target_sync=TARGET_SYNC,
         run_nstep=RUN_NSTEP, demo_prob=DEMO_PROB, demo_switch_max=DEMO_SWITCH_MAX):
    num_states = EnvironmentYMulti.NUM_STATES_LONG if long_dwell_obs else EnvironmentYMulti.NUM_STATES
    now = datetime.datetime.now()
    root = os.path.abspath(os.path.dirname(__file__))
    dir_name = os.path.join(root, CFG.DATA_DIR, now.strftime("%Y%m%d%H%M%S") + "_split")
    os.makedirs(dir_name, exist_ok=True)
    with open(os.path.join(dir_name, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"architecture": "split（走行用3行動 / 停車用2行動・境目で価値を引き継ぐ）",
                   "num_actors": num_actors, "gamma": gamma, "time_step": time_step,
                   "reward_mode": reward_mode, "double_dqn": double_dqn, "num_states": num_states,
                   "long_dwell_obs": bool(long_dwell_obs),
                   "stop_mode": stop_mode,
                   "station_priority": "駅手前100mで最大50.5倍" if stop_mode == "precise" else "上乗せなし（一律0.5）",
                   "stations": CFG.STATION_INDICES, "running_times": CFG.RUNNING_TIMES,
                   "dwell_min": CFG.DWELL_MIN, "dwell_max": CFG.DWELL_MAX,
                   "dwell_nstep": dwell_nstep, "dwell_priority": dwell_priority,
                   "dwell_tail_priority": DWELL_TAIL_PRIORITY,
                   "dwell_depart_priority": DWELL_DEPART_PRIORITY,
                   "dwell_decision_window": DWELL_DECISION_WINDOW,
                   "seg_start_prob": seg_start_prob, "pool_size": POOL_SIZE,
                   "run_batches": [RUN_BATCHES, RUN_BATCH_SIZE],
                   "dwell_batches": [dwell_batches, dwell_batch_size],
                   # 【2026-10-23 v12】終わり方の扱い・白兎の定刻発車の経験
                   "suspended": "打ち切り（目標値は次の状態の価値を引き継ぐ）",
                   "fail_absorb_s": fail_absorb_s, "ontime_depart_prob": ontime_prob,
                   # 【2026-10-29】ターゲットネットの同期の間隔（サイクル）・定時で前後に列車なしのシナリオの確率
                   "target_sync_cycles": target_sync, "normal_ontime_prob": CFG.NORMAL_ONTIME_PROB,
                   # 【2026-10-29】先行の突発的な遅延（駅で標準停車30秒に足す秒。学習は駅ごとに一様乱数・テストは0/15/30）と先行の団子の停車
                   "sudden_delay_train_s": list(CFG.F_SUDDEN_DELAY_TRAIN), "sudden_delay_test_s": list(CFG.F_SUDDEN_DELAY_TEST),
                   "slow_dwell_train_s": list(CFG.F_SLOW_DWELL_TRAIN),
                   # 【2026-11-10】走行中の n ステップ・規則どおりの走りの経験を混ぜる（設計メモ §10.94）
                   "run_nstep": run_nstep, "demo_prob": demo_prob, "demo_switch_max_steps": demo_switch_max,
                   "demo_policy": "途中から終点までルール報酬（rule_reward_ymulti）の1歩貪欲。停車中も規則どおり",
                   "test_cases": [t["desc"] for t in TEST_CASES]},
                  f, ensure_ascii=False, indent=2)
    print(f"[apex_ymulti_split] 出力先: {dir_name}")
    print(f"  Q網: 走行用 {NUM_RUN_ACTIONS}行動 / 停車用 {NUM_DWELL_ACTIONS}行動（境目で価値を引き継ぐ）"
          f" / 観測 {num_states} 次元{'（長い停車の観測つき）' if long_dwell_obs else ''} / Double DQN={double_dqn} / 報酬={reward_mode}")
    print(f"  停止: {'精密（駅手前で0.5秒・0.1秒に刻む・駅の−10m〜+5mで到着・駅手前の優先度を上乗せ）' if stop_mode == 'precise' else 'ざっくり（1.0秒のまま・駅の−30m〜+5mで到着・駅手前の優先度の上乗せなし。停止位置は学習のあとに TASC で補正）'}")
    print(f"  運転見合わせ: 打ち切り（価値を引き継ぐ）/ 失敗: 失敗の評価のまま {fail_absorb_s:.0f} 秒留まったとみなす"
          f" / 白兎を定刻に発車させる確率 {ontime_prob:.2f}")
    print(f"  途中開始の確率 {seg_start_prob:.2f}（白兎到着・駅発車の保存から再開）"
          f" / 1サイクルの更新: 走行 {RUN_BATCHES}×{RUN_BATCH_SIZE}・停車 {dwell_batches}×{dwell_batch_size}")
    print(f"  n ステップ: 走行 {run_nstep}・停車 {dwell_nstep} / 規則どおりの走りに切り替える確率 {demo_prob:.2f}"
          f"（切り替える歩は 0〜{demo_switch_max} の一様乱数。学習の記録は DQN だけで走ったエピソードで数える）")

    def make_actors(seed_base):
        eps = np.linspace(0.001, 0.4, num_actors, dtype=np.float32)
        return [ActorSplit.remote(pid=i, epsilon=float(eps[i]), gamma=gamma, time_step=time_step,
                                  reward_mode=reward_mode, seed=seed_base + i,
                                  dwell_nstep=dwell_nstep, dwell_priority=dwell_priority,
                                  seg_start_prob=seg_start_prob, stop_mode=stop_mode,
                                  fail_absorb_s=fail_absorb_s, ontime_prob=ontime_prob,
                                  long_dwell_obs=long_dwell_obs,
                                  run_nstep=run_nstep, demo_prob=demo_prob, demo_switch_max=demo_switch_max)
                for i in range(num_actors)]

    ray.init()
    beta = 0.4
    actors = make_actors(1000)
    rep_run = Replay(buffer_size=2 ** 19)
    rep_dw = Replay(buffer_size=2 ** 17)
    learner = LearnerSplit.remote(time_step=time_step, double_dqn=double_dqn, long_dwell_obs=long_dwell_obs,
                                  target_sync=target_sync)
    ref = learner.define_network.remote()
    current_weights = ray.put(ray.get(ref))
    free_ray_refs(ref)
    old_weight_refs = deque()
    tester = TesterSplit.remote(time_step, reward_mode, stop_mode, long_dwell_obs)
    ep_stats = deque(maxlen=200)

    def absorb(finished_ref):
        td_r, tr_r, td_d, tr_d, pid, info = ray.get(finished_ref)
        if len(tr_r):
            rep_run.add(td_r, tr_r)
        if len(tr_d):
            rep_dw.add(td_d, tr_d)
        ep_stats.append(info)
        free_ray_refs(finished_ref)
        return pid

    wip_actors = [a.rollout.remote(current_weights) for a in actors]
    for _ in range(30):     # 最初にリプレイを少し溜める（apex_ymulti と同じ）
        finished, wip_actors = ray.wait(wip_actors, num_returns=1)
        pid = absorb(finished[0])
        wip_actors.append(actors[pid].rollout.remote(current_weights))

    def new_learner_job():
        r_run = ray.put(sample_batches(rep_run, RUN_BATCHES, RUN_BATCH_SIZE, beta))
        r_dw = ray.put(sample_batches(rep_dw, dwell_batches, dwell_batch_size, beta))
        return learner.update_network.remote(r_run, r_dw), (r_run, r_dw)

    wip_learner, mb_ref = new_learner_job()
    wip_tester = tester.test_play.remote(current_weights, dir_name, "0")
    update_cycles = 1
    t = time.time()
    try:
        while True:
            while True:
                finished, wip_actors = ray.wait(wip_actors, num_returns=1, timeout=0)
                if not finished:
                    break
                pid = absorb(finished[0])
                wip_actors.append(actors[pid].rollout.remote(current_weights))

            done_l, _ = ray.wait([wip_learner], timeout=0)
            if not done_l:
                continue
            new_weights, (ir, tr_, cr), (idw, tdw, cdw) = ray.get(done_l[0])
            free_ray_refs(done_l[0], mb_ref)
            old_weight_refs.append(current_weights)
            current_weights = ray.put(new_weights)
            while len(old_weight_refs) > max(100, num_actors * 4):
                free_ray_refs(old_weight_refs.popleft())
            rep_run.update_priority(ir, tr_, cr)
            rep_dw.update_priority(idw, tdw, cdw)
            wip_learner, mb_ref = new_learner_job()
            beta = min(beta + 0.6 / 20000.0, 1.0)
            update_cycles += 1

            if ep_stats:
                # 【2026-11-10】到達率・平均報酬は DQN だけで走った通しのエピソードで数える（規則どおりの走りに切り替えたものは外す）
                full = [e for e in ep_stats if e["start"] == "full" and not e.get("demo")]
                kinds = Counter(e["start"] for e in ep_stats)
                n_demo = sum(1 for e in ep_stats if e.get("demo"))
                goal = np.mean([1.0 if e["goal"] else 0.0 for e in full]) if full else 0.0
                rew = np.mean([e["reward"] for e in full]) if full else 0.0
            else:
                kinds, goal, rew, n_demo = Counter(), 0.0, 0.0, 0
            n_run = rep_run.buffer_size if rep_run.is_full else rep_run.count
            n_dw = rep_dw.buffer_size if rep_dw.is_full else rep_dw.count
            print(f"learner {time.time()-t:.2f}s cycle={update_cycles} beta={beta:.5f} "
                  f"buffer 走行{n_run}/停車{n_dw} | 直近の開始点 通し{kinds['full']}・白兎着{kinds['arrive']}"
                  f"・発車{kinds['depart']}（うち規則どおりに切り替え{n_demo}） | 通しエピソード（DQN だけ）: 到達率{goal*100:.0f}% 平均報酬{rew:+.1f}")
            t = time.time()

            if update_cycles % test_interval == 0:
                gc.collect()
                score, fname, n_goal, tc0 = ray.get(wip_tester)
                free_ray_refs(wip_tester)
                print(f"[Tester] cycle={fname} 合計報酬={score:+.1f} "
                      f"到達 {n_goal}/{len(TEST_CASES)} ケース / 通常運転={tc0:+.1f}")
                with open(os.path.join(dir_name, "history.csv"), "a", newline="") as f:
                    csv.writer(f).writerow((fname, score, n_goal, tc0, goal, rew,
                                            kinds["full"], kinds["arrive"], kinds["depart"]))
                wip_tester = tester.test_play.remote(current_weights, dir_name, str(update_cycles))
                sys.stdout.flush()

            if update_cycles % 1000 == 0:      # メモリ肥大対策（apex_ymulti と同じ）
                print(f"=== [Memory Reset] cycle={update_cycles} ===")
                try:
                    for w in wip_actors:
                        ray.cancel(w)
                    ray.cancel(wip_tester)
                    ray.cancel(wip_learner)
                except Exception:
                    pass
                for a in actors:
                    ray.kill(a)
                ray.kill(learner)
                ray.kill(tester)
                free_ray_refs(mb_ref)
                gc.collect()
                actors = make_actors(1000 + update_cycles)
                learner = LearnerSplit.remote(time_step=time_step, double_dqn=double_dqn, long_dwell_obs=long_dwell_obs,
                                              target_sync=target_sync)
                tester = TesterSplit.remote(time_step, reward_mode, stop_mode, long_dwell_obs)
                ray.get(learner.define_network.remote())
                ray.get(learner.set_weights.remote(current_weights))
                wip_actors = [a.rollout.remote(current_weights) for a in actors]
                wip_tester = tester.test_play.remote(current_weights, dir_name, str(update_cycles))
                wip_learner, mb_ref = new_learner_job()
                print("=== 再生成完了 ===")
    except KeyboardInterrupt:
        print("\n中断しました。")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="複数駅間版 Apex DQN（走行用・停車用でQ網を分ける版）")
    ap.add_argument("--actors", type=int, default=6)
    ap.add_argument("--gamma", type=float, default=0.9975, help="1秒あたりの割引率")
    ap.add_argument("--time-step", type=float, default=1.0)
    ap.add_argument("--reward", choices=["auto", "nn", "rule"], default="auto")
    ap.add_argument("--no-double", action="store_true")
    ap.add_argument("--test-interval", type=int, default=100)
    ap.add_argument("--dwell-nstep", type=int, default=DWELL_NSTEP)
    ap.add_argument("--dwell-priority", type=float, default=DWELL_PRIORITY)
    ap.add_argument("--seg-start-prob", type=float, default=SEG_START_PROB,
                    help="保存した境目（白兎到着・駅発車）から再開する確率（0で常に羽前成田から）")
    ap.add_argument("--dwell-batches", type=int, default=DWELL_BATCHES)
    ap.add_argument("--dwell-batch-size", type=int, default=DWELL_BATCH_SIZE)
    ap.add_argument("--stop-mode", choices=list(CFG.STOP_MODES), default="precise",
                    help="precise＝今までどおり（駅手前で細かく刻み精密に止める）／rough＝ざっくり停止"
                         "（駅手前でも1.0秒・駅の−30m〜+5mで到着・駅手前の優先度の上乗せなし。停止位置は学習のあとに"
                         " apply_tasc_to_runcurve_ymulti.py で補正する）")
    ap.add_argument("--fail-absorb-s", type=float, default=CFG.FAIL_ABSORB_S,
                    help="失敗した状態に、失敗の評価のまま何秒留まったとみなすか（既定180。0で1歩分の評価だけ）")
    ap.add_argument("--obs", choices=["long", "59"], default="long",
                    help="観測。long＝長い停車の観測を末尾に4次元足した63次元（既定。2026-10-23）／59＝今までの59次元")
    ap.add_argument("--target-sync", type=int, default=TARGET_SYNC,
                    help="ターゲットネットを何サイクルごとに同期するか（既定10＝走行の更新640回。1で今までどおり毎サイクル）")
    ap.add_argument("--ontime-depart-prob", type=float, default=CFG.ONTIME_DEPART_PROB,
                    help="通しのエピソード（と白兎着からの再開）で、白兎の停車をルール報酬の貪欲（定刻に発車）で決める確率（既定0.3）")
    ap.add_argument("--run-nstep", type=int, default=RUN_NSTEP,
                    help="走行中の遷移を何歩先までの実際の報酬で学ぶか（既定3。1で 11/10 までと同じ）")
    ap.add_argument("--demo-prob", type=float, default=DEMO_PROB,
                    help="エピソードの途中から終点まで規則どおりの走り（ルール報酬の1歩貪欲）に切り替える確率（既定0.2。0で 11/10 までと同じ）")
    ap.add_argument("--demo-switch-max", type=int, default=DEMO_SWITCH_MAX,
                    help="規則どおりの走りに切り替える歩は 0〜この値の一様乱数（既定300。0なら最初から規則どおり）")
    a = ap.parse_args()
    main(num_actors=a.actors, gamma=a.gamma, time_step=a.time_step, reward_mode=a.reward,
         double_dqn=not a.no_double, test_interval=a.test_interval,
         dwell_nstep=a.dwell_nstep, dwell_priority=a.dwell_priority,
         seg_start_prob=a.seg_start_prob, dwell_batches=a.dwell_batches,
         dwell_batch_size=a.dwell_batch_size, stop_mode=a.stop_mode,
         fail_absorb_s=a.fail_absorb_s, ontime_prob=a.ontime_depart_prob, long_dwell_obs=(a.obs == "long"),
         target_sync=a.target_sync, run_nstep=a.run_nstep, demo_prob=a.demo_prob, demo_switch_max=a.demo_switch_max)
