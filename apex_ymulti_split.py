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

■ 制限速度に近づいた歩から規則どおりの走りに切り替える（2026-11-25・利用者の判断「提案を実装し、DQN を回して」・設計メモ §17.12）
  上の切り替えは走り出しから 0〜300 歩なので、5駅の区間2（蚕桑→鮎貝。羽前成田から 331〜1,132 歩目に入る）の下りには届かず、
  **DQN が自分で走って制限速度に近づいた・超えた状態から制動を続ける経験**がほとんど入らなかった（v27 の報酬NN は正しいのに、
  10,000 サイクル続けても超過が減らなかった。§17.11）。`--demo-limit-prob`（既定0＝今までどおり）の確率で、そのエピソードでは
  走行中に「制限速度を超えている」か「惰行しても速度が上がる下り勾配で、惰行のまま1秒進むと 制限速度 − `--demo-limit-margin`
  （既定1km/h）を超える」歩をきっかけに、0〜`--demo-limit-delay-max`（既定40）歩の一様乱数だけ DQN がそのまま走ってから、
  **次の駅に止まるまで**規則どおりの走り（上と同じルール報酬の1歩貪欲）に切り替える。止まったら DQN に戻り、また近づけば切り替える。
  経験に付く報酬は報酬NN の値のまま（規則は操作を選ぶだけ）。行動は制限しない（テストは今までどおり Q 値だけで走る）。
  切り替えの数は history_demo_limit.csv に書く。切り替えたエピソードも学習の記録（DQN だけで走ったエピソード）から外す。

■ 学習の条件と開始点（案A・D1・D2。2026-11-12・利用者の判断・設計メモ §10.103）
  案A  先行あり・指令ありのシナリオで、`--trains-ontime-prob`（既定0.5）の確率で自列車を定時にする（apex_ymulti.sample_scenario）。
       テスト42本のうち38本は定時で列車がいるのに、学習では「定時で先行あり」が2.4%・「定時で指令あり」が1.8%しかなかった。
  D1  **待つ理由が消える少し前の停車**から学習を始める。停車中、規則（ルール報酬）が待機から発車に変わる歩（＝待つ理由が消える歩）の
       1〜`--pre-event-max-s`（既定10）秒前の状態を保存する。変わる歩は「記録した待機の行のルール報酬が0.5を下回る最初の歩
       （その歩で発車したなら、発車の行が0.5以上）」で見る（規則の1歩貪欲が発車に変わる歩とテスト20本の26回の停車ですべて一致・
       1回0.003ms。1歩貪欲で試すと停車1歩ごとに7.5ms かかる）。保存した瞬間に先行が自列車の次駅を出ていなければ "pre_fwd"
       （指令の待ち・塞ぐ・先行が次駅にいるうちにダイヤの発車時刻が来る）、出ていれば "pre_plain"（ダイヤ・最低停車・後続）。
       この開始点から始めたエピソードの、その停車では保存しない（同じ停車から保存を繰り返さない）。
  D2  **長く待ったあとの発車**から学習を始める。`--long-hold-s`（既定120）秒以上止まってから発車した瞬間は "depart" ではなく
       "long_depart" に保存する（ほとんどが指令の待ち）。
  開始点の重み（`--seg-start-prob` の中の割合）: 白兎着 1・発車 1・D1 `--pre-start-weight`（既定1。pre_fwd・pre_plain に半分ずつ）・
  D2 `--long-depart-weight`（既定1）。保存の無い種類は除いて割り直す（学習の最初は今までどおり）。
  開始点の内訳と「定時で列車あり」の割合は history_start.csv に書く（history.csv の列は今までどおり）。
  `--trains-ontime-prob 0 --pre-start-weight 0 --long-depart-weight 0` で 11/12 までと同じ。

■ 途中から再開（2026-11-13・利用者の依頼）
  `--resume <run>` で、止まった学習の出力先に残っている最後の重み（`<サイクル>.weights.h5` と `_dwell.weights.h5` の組。読めない組は飛ばす）
  から、同じ出力先・同じ設定（run_config.json の値。コマンドの引数は使わない）で続ける。`--resume-cycle` でサイクルを指定できる。
  失われるもの: リプレイ（最初に `--resume-warmup`〔既定200〕エピソード集めてから学習を始める）・Adam の内部の値・ターゲットネット（読んだ重みで始める）・
  Actor の開始点の保存。サイクル番号・β（重要度の重み）は再開したサイクルから続く。run_config.json の "resumes" に再開の記録を足す。
  history.csv・history_start.csv は、もう書かれているサイクルの行を二重に書かない。

使い方:
    uv run python apex_ymulti_split.py --stop-mode rough       # 11/12 からの既定（案1＋案A・D1・D2）
    uv run python apex_ymulti_split.py --resume data_ymulti/<run>   # 止まった学習を、残っている最後の重みから続ける（2026-11-13）
    uv run python apex_ymulti_split.py --stop-mode rough --trains-ontime-prob 0 --pre-start-weight 0 --long-depart-weight 0   # 11/12 までと同じ
    uv run python apex_ymulti_split.py --stop-mode rough --demo-prob 0 --run-nstep 1 \
        --trains-ontime-prob 0 --pre-start-weight 0 --long-depart-weight 0                   # 11/10 までと同じ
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
import rule_reward_ymulti as RR
import required_speed_ymulti as rsm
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
# 【2026-11-27 利用者の判断（M2 の学び直しの試し①）】1000サイクルごとのメモリ対策で Learner も作り直すと、Learner の学習の回数（n_cycles）が0に戻り、
# 学習率の立ち上げ（apex_ma_ymulti の LR_WARMUP）が1000サイクルごとにやり直され、Adam の記憶（勾配の平均・大きさ）も消える。
# True なら Learner は作り直さず（Actor と Tester だけ作り直す）、学習の回数・学習率・Adam の記憶をそのまま続ける。False で今までどおり
KEEP_LEARNER = False
MAX_CYCLES = None           # 【2026-11-27】このサイクルのテストを書いたら止める（None で止めない＝今までどおり）
# 【2026-11-29 利用者「Aのままアドバンテージ学習を試してみてください」・設計図 §18.17】アドバンテージ学習
# （Bellemare ら 2016「Increasing the Action Gap: New Operators for Reinforcement Learning」）。学習の目標から
#   α × min( V(S) − Q(S,A), 上限 )      V(S)＝今の状態で選べる操作の Q の最大（ターゲットネット）
# を引き、劣る操作の Q だけを下げる。一番良い操作の目標は変わらない（補正0）ので、どの操作が一番良いかは報酬で決まったまま。
# 小さい差は 1/(1−α) 倍（α=0.9 で10倍）に広がり、大きい差は α×上限 だけ広がる（上限で大きい差の Q が下がりすぎないようにする。
# 補正は 0 以上 α(V−Q) 以下なので、論文の定理の条件〔最適な操作を変えず差を広げる〕を満たす）。
# 値は環境変数（Ray のワーカーにも引き継がれる）。YMULTI_ADV_ALPHA が 0（既定）なら今までどおり
ADV_ALPHA = float(os.environ.get("YMULTI_ADV_ALPHA", "0") or 0.0)
ADV_CLIP = float(os.environ.get("YMULTI_ADV_CLIP", "10") or 10.0)
# 【2026-11-29 利用者「①と③を実装して、DQNを回し」・設計図 §18.18】① 停車用の網だけ学習をゆっくりにする。
#   学習率を DWELL_LR_SCALE 倍にし（走行用はそのまま）、停車用のターゲットネットは target_sync サイクルごとに写す代わりに、
#   毎サイクル DWELL_TAU だけ今の網へ近づける（ポリャック平均。目標が少しずつ動く）。アドバンテージ学習でも差が大きいのに
#   差そのものが 200 サイクルで 2〜28 動いた停車用の網の揺れ（§18.17）をおさえるため。
#   値は環境変数（Ray のワーカーにも引き継がれる）。既定（1・0）なら今までどおり
DWELL_LR_SCALE = float(os.environ.get("YMULTI_DWELL_LR_SCALE", "1") or 1.0)
DWELL_TAU = float(os.environ.get("YMULTI_DWELL_TAU", "0") or 0.0)
# 【2026-12-03 利用者「①の案を実装してください」・設計図 §18.19 ⑧・§18.20】停車中の目標を発車の先まで延ばす。
#   今は停車中に始まる遷移の目標が「5秒分の報酬＋5秒後の停車用の網の価値」で、待機の値が停車用の網自身の値で支えられ、
#   高すぎても自分どうしでは辻褄が合って下がらない（境目のずれ。M5_32 の D は停車用 104.5 対 走行用 82.6）。
#   DWELL_TO_DEPART_MAX（歩＝停車中は1秒）を正にすると、停車中に始まる遷移は「実際に発車するまでの報酬＋発車のあと
#   （DWELL_NSTEP−1）歩の報酬」を足し、その先の走行用の網の価値につなぐ（発車の歩そのものの窓は今と同じ長さ）。
#   発車がこの歩数より先なら、この歩数だけ足して停車用の網の価値につなぐ（長い待ちだけ自分の値を使う）。
#   窓の2歩目以降に、DQN が探索で選んだ操作（ε の乱数で選び、一番良い操作と違ったもの）が出たら、その手前で止める
#   （その先は今の網の方策の走りではないため）。規則どおりの走り・定刻の発車への切り替え・マルチのルール貪欲の列車の操作は
#   探索に数えない（その走りの結果として足す）。値は環境変数（Ray のワーカーにも引き継がれる）。0（既定）なら今までどおり
DWELL_TO_DEPART_MAX = int(float(os.environ.get("YMULTI_DWELL_TO_DEPART", "0") or 0))
# 【2026-11-10 利用者の判断・設計メモ §10.93〜§10.94】規則どおりの走りの経験を混ぜる・走行中も n ステップ
RUN_NSTEP = 3               # 走行中の遷移の n ステップ（Ape-X の既定。以前は1）
DEMO_PROB = 0.2             # エピソードの途中から終点まで規則どおりの走りに切り替える確率（0 で今までどおり）
DEMO_SWITCH_MAX = 300       # 切り替える歩は 0〜この値の一様乱数（0 なら最初から規則どおり）
# 【2026-11-25 利用者の判断・設計メモ §17.12】制限速度に近づいた歩から、次の駅に止まるまで規則どおりの走りに切り替える
DEMO_LIMIT_PROB = 0.0       # エピソードごとに、この確率で有効にする（0 で今までどおり。5駅の入口 apex_ext5_ymulti は 0.5）
DEMO_LIMIT_MARGIN = 1.0     # きっかけ: 惰行のまま1秒進むと「制限速度 − この値[km/h]」を超える下り勾配、または制限速度を超えている
DEMO_LIMIT_DELAY_MAX = 40   # きっかけから切り替えるまで DQN がそのまま走る歩（0〜この値の一様乱数。超えたあとの状態も含めるため）
# 【2026-11-12 利用者の判断・設計メモ §10.103】学習の条件と開始点（案A・D1・D2）
TRAINS_ONTIME_PROB = 0.5    # 案A: 先行あり・指令ありのシナリオで自列車を定時にする確率（0 で 11/12 までと同じ）
PRE_EVENT_MAX_S = 10        # D1: 待つ理由が消える歩の 1〜この値 秒前の状態を保存する
PRE_START_WEIGHT = 1.0      # D1: 開始点の重み（pre_fwd・pre_plain に半分ずつ。白兎着・発車はそれぞれ1）
LONG_HOLD_S = 120.0         # D2: この秒数以上止まってから発車した瞬間を "long_depart" に保存する
LONG_DEPART_WEIGHT = 1.0    # D2: 開始点の重み
PRE_KINDS = ("pre_fwd", "pre_plain")
START_KINDS = ("arrive", "depart") + PRE_KINDS + ("long_depart",)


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
        # 【2026-11-26 利用者の依頼】制限速度超過の打ち切り（CFG.OVERSPEED_FAIL）は、LLM が評価したことの無い失敗なので値を決めておく
        if getattr(env, "fail_reason", "") == CFG.OVERSPEED_FAIL_REASON:
            v = CFG.OVERSPEED_FAIL_VALUE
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


def near_limit_trigger(env, margin=DEMO_LIMIT_MARGIN):
    """制限速度に近づいた歩か（2026-11-25・設計メモ §17.12。規則どおりの走りに切り替えるきっかけ）。

    走行中で、①今の速度が制限速度を超えている、または ②惰行しても速度が上がる下り勾配で、惰行のまま
    LIMIT_GUARD_LOOKAHEAD_S（1秒）進むと「制限速度 − margin」を超える。v27 の limit_guard_case（記録した行＝1歩あとの状態で判定）を
    今の状態で見て、margin だけ手前から当てたもの。前方の制限の制動パターンは見ない（山形の路線は全線70km/h で当たらない）。"""
    if env.is_dwelling:
        return False
    v, lim = float(env.speed), float(env.current_speed_limit)
    if lim <= 0.0:
        return False
    if v > lim:
        return True
    a = rsm.coast_accel(env.position, v)
    return a > 0.0 and v + a * CFG.LIMIT_GUARD_LOOKAHEAD_S > lim - float(margin)


def seg_start_weights(pre_weight=PRE_START_WEIGHT, long_weight=LONG_DEPART_WEIGHT):
    """学習の開始点の種類ごとの重み（2026-11-12 D1・D2）。白兎着・発車は1、D1 は pre_fwd・pre_plain に半分ずつ。"""
    w = {"arrive": 1.0, "depart": 1.0, "pre_fwd": 0.5 * float(pre_weight), "pre_plain": 0.5 * float(pre_weight),
         "long_depart": float(long_weight)}
    return {k: max(0.0, v) for k, v in w.items()}


class PreEventRecorder:
    """D1: 停車中に**待つ理由が消える歩**を見つけ、その 1〜max_s 秒前の状態を返す（2026-11-12・利用者の判断・設計メモ §10.103）。

    待つ理由が消える歩＝規則（ルール報酬）の1歩貪欲が待機から発車に変わる歩（発車が許される歩＝最低停車のあとだけ）。
      待機した歩 … 記録した待機の行のルール報酬が 0.5 を下回ったら（待機の行の値は 0.9／0.85／0.5 から 0.0〜0.35 に下がる。
                   1回0.003ms）、その歩の前の状態で1歩貪欲を確かめる（約8ms・停車1回にほぼ1回）。発車なら、その歩
      発車した歩 … 発車する前に1歩貪欲を確かめ（before_depart）、発車なら、その歩（待機なら早発で、待つ理由はまだ残っている）
    （テスト12本・3通りの停車の決め方で、待機の行の判定は1歩貪欲の切り替わりとすべて一致。発車の行の値で判定すると、
      羽前成田を早発したあとの白兎で 待機＞発車≧0.5 の歩を切り替わりと取り違えたので、発車した歩は1歩貪欲で確かめる）
    停車の1歩ごとに行動を決める前の状態を保存しておき（1回0.1ms）、見つけたら k（1〜max_s の一様乱数）秒前の状態を返す。
    種類は、その状態で先行が自列車の次駅をまだ出ていない（先行クリア残時間＞0）なら "pre_fwd"、出ていれば "pre_plain"。
    1回の停車で1つだけ（最初に見つけた歩）。待機の行の判定が1歩貪欲と食い違ったら、3回でその停車は探すのをやめる。
    """

    def __init__(self, rng, max_s=PRE_EVENT_MAX_S):
        self.rng = rng
        self.max_s = max(1, int(max_s))
        self.buf = deque(maxlen=self.max_s + 1)
        self.open = False
        self._p_allowed = False
        self._dep_ok = None
        self._miss = 0

    def begin(self, active):
        """新しい停車の始まり（active=False ならこの停車では探さない）。"""
        self.buf.clear()
        self.open = bool(active)
        self._p_allowed = False
        self._dep_ok = None
        self._miss = 0

    def before_step(self, env):
        """停車中の歩で、行動を決める前に呼ぶ。"""
        if not self.open:
            return
        raw = getattr(env, "last_raw_state", None) or {}
        try:
            fwd = float(raw.get("forward_clear_remaining_time", 0.0) or 0.0) > 0.0
        except (TypeError, ValueError):
            fwd = False
        self.buf.append((env.snapshot(), fwd))
        self._p_allowed = not env.forbidden_action[int(Actions.acceleration)]
        self._dep_ok = None

    def before_depart(self, env):
        """停車中に発車を選んだ歩で、env.step の前に呼ぶ（規則もこの歩で発車を選ぶか）。"""
        if self.open and self._p_allowed:
            self._dep_ok = (rule_greedy_action(env) == int(Actions.acceleration))

    def after_step(self, env, departed):
        """停車中の歩を進めたあとに呼ぶ。待つ理由が消える歩なら (種類, 保存した状態) を返す（無ければ None）。"""
        if not self.open or not self._p_allowed:
            return None
        if departed:
            if not self._dep_ok:
                return None
        else:
            if RR.evaluate(dict(env.last_raw_state)) >= 0.5:
                return None
            # この歩の前の状態（保存してある）で1歩貪欲を確かめる
            cur = env.snapshot()
            env.restore(self.buf[-1][0])
            ok = (rule_greedy_action(env) == int(Actions.acceleration))
            env.restore(cur)
            if not ok:
                self._miss += 1
                if self._miss >= 3:
                    self.open = False
                return None
        self.open = False
        k = min(self.rng.randint(1, self.max_s), len(self.buf) - 1)
        if k < 1:
            return None
        snap, fwd = self.buf[-1 - k]
        return ("pre_fwd" if fwd else "pre_plain"), snap


def to_nstep_split(raw, n_dwell, n_run=1, to_depart_max=None):
    """停車中に始まる遷移を n_dwell ステップ、走行中に始まる遷移を n_run ステップのリターンに畳む
    （考え方は apex_ymulti.to_nstep と同じ。走行中は 2026-11-10 から既定3）。

    要素は10要素 `(state, action, reward, next_state, done, next_forbidden3, gamma, 優先度補正,
    is_dwelling, next_is_dwelling)`。畳んだ窓が発車・到着をまたいだ場合は、最後の遷移の
    next_is_dwelling が残るので、目標値はその局面の網で評価される。
    【2026-11-29】11要素目（今の状態の禁止フラグ forbidden3・アドバンテージ学習の V(S) に使う）があれば、最初の遷移のものを残す。
    【2026-12-03 §18.20】12要素目（その歩の操作を DQN が探索で選んだか）は畳むときだけ使い、戻り値には残さない。
    to_depart_max（None ならモジュールの DWELL_TO_DEPART_MAX）が正なら、停車中に始まる遷移の窓を発車の先まで延ばす:
    発車の歩が to_depart_max 歩より前にあれば「発車の歩まで＋そのあと n_dwell−1 歩」、無ければ to_depart_max 歩
    （停車中で終わり、停車用の網の価値につなぐ）。窓の2歩目以降に探索で選んだ歩が出たら、その手前で止める。
    0 以下なら今までどおり（戻り値も今までと同じ）。
    """
    n_dwell = max(1, int(n_dwell))
    n_run = max(1, int(n_run))
    tdm = DWELL_TO_DEPART_MAX if to_depart_max is None else int(to_depart_max)
    if n_dwell == 1 and n_run == 1 and tdm <= 0:
        return [t[:11] for t in raw]
    out, L = [], len(raw)
    for i, tr in enumerate(raw):
        long = tdm > 0 and bool(tr[8])
        if long:
            n = tdm
            for j in range(i, min(L, i + tdm)):
                if raw[j][8] and not raw[j][9]:        # 発車の歩
                    n = (j - i) + n_dwell
                    break
                if raw[j][4]:                          # 発車の前にエピソードが終わる
                    break
        else:
            n = n_dwell if tr[8] else n_run
        R, G, last = 0.0, 1.0, tr
        for k in range(n):
            j = i + k
            if j >= L:
                break
            if long and k > 0 and len(raw[j]) > 11 and raw[j][11]:
                break                                  # 探索で選んだ操作の手前で止める（その状態の価値につなぐ）
            R += G * raw[j][2]
            G *= raw[j][6]
            last = raw[j]
            if raw[j][4]:
                break
        out.append((tr[0], tr[1], R, last[3], last[4], last[5], G, tr[7], tr[8], last[9])
                   + ((tr[10],) if len(tr) > 10 else ()))
    return out


def _gather(q, a):
    return np.take_along_axis(q, np.asarray(a, dtype=np.int64)[:, None], axis=1)[:, 0]


def adv_corr(qs, a, mask):
    """【2026-11-29】アドバンテージ学習の補正 α × min(V(S) − Q(S,A), 上限)（1つの網の出力 qs〔行＝遷移〕について）。
    V(S) は今の状態で選べる操作（mask が False）の Q の最大。取った操作も含める（補正はいつも0以上）。"""
    qs = np.asarray(qs, dtype=np.float32)
    qa = _gather(qs, a)
    v = np.where(np.asarray(mask, dtype=bool), -np.inf, qs).max(axis=1)
    v = np.maximum(v, qa)
    return (ADV_ALPHA * np.minimum(v - qa, ADV_CLIP)).astype(np.float32)


# =============================================================================
# Actor
# =============================================================================
@ray.remote
class ActorSplit:
    def __init__(self, pid, epsilon, gamma, time_step, reward_mode, seed,
                 dwell_nstep=DWELL_NSTEP, dwell_priority=DWELL_PRIORITY,
                 seg_start_prob=SEG_START_PROB, stop_mode="precise",
                 fail_absorb_s=CFG.FAIL_ABSORB_S, ontime_prob=CFG.ONTIME_DEPART_PROB, long_dwell_obs=False,
                 run_nstep=RUN_NSTEP, demo_prob=DEMO_PROB, demo_switch_max=DEMO_SWITCH_MAX,
                 trains_ontime_prob=TRAINS_ONTIME_PROB, pre_start_weight=PRE_START_WEIGHT,
                 pre_event_max_s=PRE_EVENT_MAX_S, long_depart_weight=LONG_DEPART_WEIGHT, long_hold_s=LONG_HOLD_S,
                 demo_limit_prob=DEMO_LIMIT_PROB, demo_limit_margin=DEMO_LIMIT_MARGIN,
                 demo_limit_delay_max=DEMO_LIMIT_DELAY_MAX):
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
        # 【2026-11-25 §17.12】制限速度に近づいた歩から、次の駅に止まるまで規則どおりの走りに切り替える
        self.demo_limit_prob = float(demo_limit_prob)
        self.demo_limit_margin = float(demo_limit_margin)
        self.demo_limit_delay_max = max(0, int(demo_limit_delay_max))
        self._limit_armed = False
        self.dwell_priority = float(dwell_priority)
        self.seg_start_prob = float(seg_start_prob)
        self.rng = random.Random(seed)
        self._last_explore = False      # 【2026-12-03 §18.20】直前の _choose が探索で一番良い操作と違う操作を選んだか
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
        # 【2026-11-12 D1・D2】"pre_fwd"・"pre_plain"＝待つ理由が消える 1〜pre_event_max_s 秒前の停車 / "long_depart"＝long_hold_s 秒以上止まってから発車した瞬間
        self.pool = {k: deque(maxlen=POOL_SIZE) for k in START_KINDS}
        self.seg_weights = seg_start_weights(pre_start_weight, long_depart_weight)
        self.trains_ontime_prob = float(trains_ontime_prob)
        self.long_hold_s = float(long_hold_s)
        self.pre_rec = PreEventRecorder(self.rng, pre_event_max_s)
        self.pre_on = self.seg_weights["pre_fwd"] + self.seg_weights["pre_plain"] > 0.0
        self.long_on = self.seg_weights["long_depart"] > 0.0
        self._ontime_trains = False

    @property
    def gamma(self):
        return self.__gamma ** (self.env.time_step / self.time_step)

    def _start(self):
        # 【2026-11-12】保存のある種類から、重み（白兎着・発車1・D1・D2）で選ぶ（保存の無い種類は除いて割り直す）
        kinds = [k for k, v in self.pool.items() if v and self.seg_weights.get(k, 0.0) > 0.0]
        self._ontime_trains = False
        if kinds and self.rng.random() < self.seg_start_prob:
            kind = self.rng.choices(kinds, weights=[self.seg_weights[k] for k in kinds])[0]
            out = self.env.restore(self.rng.choice(self.pool[kind])), kind
        else:
            # 【2026-11-12 案A】先行あり・指令ありのシナリオで、この確率で自列車を定時にする
            kw = sample_scenario(self.rng, self.trains_ontime_prob)
            out = self.env.reset(**kw), "full"
            # 記録用: 定時（遅れ9秒以下）で先行・指令がいるシナリオか（先行の団子を含む）
            self._ontime_trains = (("f_train_csv" in kw or "dispatch" in kw)
                                   and float(kw.get("delay", 0.0)) <= CFG.NORMAL_ONTIME_JITTER_S)
        # 【2026-10-23】この確率で、白兎の停車をルール報酬の貪欲で決める（定刻に発車した区間1の経験を増やす）
        self._ontime = out[1] in ("full", "arrive") and self.rng.random() < self.ontime_prob
        # 【2026-11-10】この確率で、途中（0〜demo_switch_max 歩の一様乱数）から終点まで規則どおりの走りに切り替える
        self._demo = self.demo_prob > 0 and self.rng.random() < self.demo_prob
        self._demo_switch = self.rng.randint(0, self.demo_switch_max) if self._demo else None
        # 【2026-11-25 §17.12】この確率で、制限速度に近づいたら次の駅に止まるまで規則どおりに切り替える（0 なら乱数を引かない＝今までどおり）
        self._limit_armed = self.demo_limit_prob > 0 and self.rng.random() < self.demo_limit_prob
        return out

    def _choose(self, state, dwelling, forbidden3):
        x = tf.convert_to_tensor(np.asarray(state, dtype=np.float32)[None, :])
        if dwelling:
            qs = self.pred_dwell(x).numpy()[0]
            mask = dwell_mask(forbidden3)
        else:
            qs = self.pred_run(x).numpy()[0]
            mask = np.asarray(forbidden3, dtype=bool)
        m = qs.copy()
        m[mask] = -np.inf
        greedy = int(np.argmax(m))
        if self.rng.random() < self.epsilon:
            idx = self.rng.choice([i for i in range(len(qs)) if not mask[i]])
        else:
            idx = greedy
        self._last_explore = bool(idx != greedy)     # 【2026-12-03 §18.20】停車中の窓を探索の手前で止めるため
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
        n_snap, n_pre, n_long = 0, 0, 0
        last_run, demo_steps = None, 0
        # 【2026-11-25 §17.12】制限速度に近づいた歩からの切り替え: 規則どおりに走っている最中か・切り替える歩・数
        lim_active, lim_at, lim_steps, lim_events = False, None, 0, []
        prev_dwelling, dwell_before = False, 0.0
        skip_first = start_kind in PRE_KINDS     # 【2026-11-12 D1】D1 の保存から始めたときは、その停車では保存しない
        while not done and steps < 12000:
            dwelling = env.is_dwelling
            if dwelling and not prev_dwelling:     # 新しい停車の始まり（停車から始まるエピソードの最初の歩も）
                self.pre_rec.begin(self.pre_on and not skip_first)
                skip_first = False
            if dwelling:
                self.pre_rec.before_step(env)      # 【2026-11-12 D1】行動を決める前の状態を覚えておく
                dwell_before = env.dwell_elapsed
            demo_now = self._demo and steps >= self._demo_switch
            lim_now = False
            if self._limit_armed and not demo_now:
                # 【2026-11-25 §17.12】次の駅に止まったら DQN に戻す。走行中に制限速度に近づいたら、0〜delay_max 歩あとに切り替える
                if lim_active and dwelling:
                    lim_active = False
                if not lim_active:
                    if lim_at is None and not dwelling and near_limit_trigger(env, self.demo_limit_margin):
                        k = self.rng.randint(0, self.demo_limit_delay_max)
                        lim_at = steps + k
                        lim_events.append({"section": int(env.section), "delay": k,
                                           "trigger_over_kmh": round(float(env.speed) - float(env.current_speed_limit), 2)})
                    if lim_at is not None:
                        if dwelling:
                            lim_at = None                  # 切り替える前に駅に止まった（切り替えない）
                            lim_events[-1]["switched"] = False
                        elif steps >= lim_at:
                            lim_active, lim_at = True, None
                            lim_events[-1]["switched"] = True
                            lim_events[-1]["switch_over_kmh"] = round(float(env.speed) - float(env.current_speed_limit), 2)
                lim_now = lim_active
            explore = False                  # 【2026-12-03 §18.20】DQN が探索で選んだ操作か（規則どおり・定刻の発車への切り替えは数えない）
            if demo_now or lim_now:
                # 【2026-11-10】規則どおりの走り（ルール報酬の1歩貪欲。停車中も規則どおり）。【2026-11-25】制限速度に近づいた歩からも
                env_action = rule_greedy_action(env, last_run)
                idx = to_dwell_index(env_action) if dwelling else int(env_action)
                if demo_now:
                    demo_steps += 1
                else:
                    lim_steps += 1
            # 【2026-11-20】中間駅すべて（今の2区間は白兎だけ。ext5 は白兎・蚕桑・鮎貝）で、定刻に発車した区間の経験を増やす
            elif dwelling and self._ontime and 1 <= (env.dwell_station_index or 0) < env.n_sections:
                env_action = ontime_dwell_action(env)
                idx = to_dwell_index(env_action)
            else:
                idx, env_action = self._choose(state, dwelling, env.forbidden_action)
                explore = bool(self._last_explore)
            if dwelling:
                corr = (self.dwell_priority if env.dwell_elapsed <= DWELL_DECISION_WINDOW
                        else DWELL_TAIL_PRIORITY)
            elif self.station_ramp:
                corr = (0.1 - (min(max(env.station_remaining_distance, 0.0), 0.1) + 0.001)) * 500 + 1
            else:
                corr = 0.5                       # 駅から100m以上離れたところと同じ値（上乗せなし）
            gamma = self.gamma
            if dwelling and int(env_action) == int(Actions.acceleration):
                self.pre_rec.before_depart(env)    # 【2026-11-12 D1】規則もこの歩で発車を選ぶか（早発なら保存しない）
            forb_now = np.array(env.forbidden_action, dtype=bool)     # 【2026-11-29】今の状態の禁止フラグ（アドバンテージ学習）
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
                        gamma, corr, dwelling, next_dwelling, forb_now, explore))
            # 境目を保存する（エピソードはそのまま続ける）
            if not done:
                if not dwelling and next_dwelling:
                    self.pool["arrive"].append(env.snapshot()); n_snap += 1
                elif dwelling and not next_dwelling:
                    # 【2026-11-12 D2】long_hold_s 秒以上止まってから発車した瞬間は "long_depart"（ほとんどが指令の待ち）
                    if self.long_on and dwell_before + CFG.DWELL_TIME_STEP >= self.long_hold_s - 1e-9:
                        self.pool["long_depart"].append(env.snapshot()); n_long += 1
                    else:
                        self.pool["depart"].append(env.snapshot())
                    n_snap += 1
                if dwelling:
                    # 【2026-11-12 D1】待つ理由が消える歩なら、その 1〜10秒前の停車の状態を保存する
                    ev = self.pre_rec.after_step(env, departed=not next_dwelling)
                    if ev is not None:
                        self.pool[ev[0]].append(ev[1]); n_pre += 1
            prev_dwelling = dwelling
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
                # 【2026-11-25 §17.12】制限速度に近づいた歩から切り替えたエピソードも外す（"demo"）。数は "lim_*"
                "demo": bool(demo_steps > 0 or lim_steps > 0), "demo_steps": demo_steps,
                "lim_armed": bool(self._limit_armed), "lim_steps": lim_steps, "lim_events": lim_events,
                # 【2026-11-12】案A（定時で列車ありのシナリオか）・D1・D2 の保存の数
                "ontime_trains": bool(self._ontime_trains), "pre_snaps": n_pre, "long_snaps": n_long}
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
        td = R + G * (1.0 - D) * V - Q
        if ADV_ALPHA > 0 and len(trans[0]) > 10:
            # 【2026-11-29】優先度もアドバンテージ学習の目標で（Learner と同じ形。Actor の網で V(S) を見積もる）
            F = np.vstack([t[10] for t in trans]).astype(bool)
            Ai = A.astype(np.int64)
            c_run = adv_corr(q_run, np.where(DW, 0, Ai), F)
            c_dw = adv_corr(q_dw, np.where(DW, Ai, 0), dwell_mask(F))
            td = td - np.where(DW, c_dw, c_run)
        return td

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
        ns = EnvironmentYMulti.obs_size(self.long_dwell_obs)      # 【2026-11-26】制限速度の余裕の観測なら65
        self.qrun, self.qrun_t = QNetworkN(ns, NUM_RUN_ACTIONS), QNetworkN(ns, NUM_RUN_ACTIONS)
        self.qdw, self.qdw_t = QNetworkN(ns, NUM_DWELL_ACTIONS), QNetworkN(ns, NUM_DWELL_ACTIONS)
        self.opt_run = tf.keras.optimizers.Adam(learning_rate=0.0001)
        self.opt_dw = tf.keras.optimizers.Adam(learning_rate=0.0001 * DWELL_LR_SCALE)    # 【2026-11-29 ①】既定は 1 倍
        # 【2026-10-29 利用者の判断】ターゲットネットは target_sync サイクル（1サイクル＝走行64・停車16回の更新）ごとに同期する。
        # 以前は毎サイクル同期で、Double DQN の目標の網が今の網とほぼ同じになり、過大評価を抑えきれなかった（10/28 の run は
        # 通常運転で Q が実際の割引収益より +10〜+15。設計メモ §10.64）。1 で今までどおり
        self.target_sync = max(1, int(target_sync))
        self.n_cycles = 0
        self.al_stats = []
        if ADV_ALPHA > 0:
            print(f"[Learner] アドバンテージ学習 α={ADV_ALPHA:g}・上限 {ADV_CLIP:g}（設計図 §18.17）", flush=True)
        if DWELL_LR_SCALE != 1.0 or DWELL_TAU > 0:
            print(f"[Learner] ① 停車用の網: 学習率 {DWELL_LR_SCALE:g} 倍・ターゲットネット "
                  + (f"毎サイクル {DWELL_TAU:g} ずつ近づける" if DWELL_TAU > 0 else f"{self.target_sync} サイクルごとに写す")
                  + "（設計図 §18.18）", flush=True)

    def define_network(self):
        env = EnvironmentYMulti(self.time_step, load_reward_predictor=False, reward_mode="rule",
                                long_dwell_obs=self.long_dwell_obs)
        s = np.atleast_2d(env.reset())
        for n in (self.qrun, self.qrun_t, self.qdw, self.qdw_t):
            n(s)
        self._sync()
        return self.qrun.get_weights(), self.qdw.get_weights()

    def _sync(self, dwell=True):
        self.qrun_t.set_weights(self.qrun.get_weights())
        if dwell:
            self.qdw_t.set_weights(self.qdw.get_weights())

    def _soft_update_dwell(self):
        """【2026-11-29 ①】停車用のターゲットネットを今の網へ DWELL_TAU だけ近づける（θ' ← (1−τ)θ' + τθ）。"""
        tau = float(DWELL_TAU)
        for vt, v in zip(self.qdw_t.variables, self.qdw.variables):
            vt.assign((1.0 - tau) * vt + tau * v)

    def set_weights(self, weights):
        self.qrun.set_weights(weights[0])
        self.qdw.set_weights(weights[1])
        self._sync()
        return True

    def load_weight_files(self, run_path, dwell_path):
        """【2026-11-13 途中から再開】Tester が保存した重みのファイルを読み、ターゲットネットもそろえて返す。"""
        self.qrun.load_weights(run_path)
        self.qdw.load_weights(dwell_path)
        self._sync()
        return self.qrun.get_weights(), self.qdw.get_weights()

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

    def _update(self, net, opt, n_actions, minibatch, tnet=None, dwell=False):
        indices, weights, transitions = minibatch
        cols = list(zip(*transitions))
        S, A, R, NS, D, NF, G, C, _DW, NDW = cols[:10]
        S = np.vstack(S).astype(np.float32)
        NS = np.vstack(NS).astype(np.float32)
        A = np.array(A)
        R = np.array(R, dtype=np.float32)
        D = np.array(D, dtype=np.float32)
        G = np.array(G, dtype=np.float32)
        NF = np.vstack(NF).astype(bool)
        NDW = np.array(NDW, dtype=bool)
        TQ = R + G * (1.0 - D) * self._next_value(NS, NDW, NF)
        if ADV_ALPHA > 0 and tnet is not None and len(cols) > 10:
            # 【2026-11-29】アドバンテージ学習: 目標から α×min(V(S)−Q(S,A), 上限) を引く（V・Q はターゲットネット）
            F = np.vstack(cols[10]).astype(bool)
            corr_al = adv_corr(tnet(S).numpy(), A.astype(np.int64), dwell_mask(F) if dwell else F)
            TQ = TQ - corr_al
            self.al_stats.append((float(np.mean(corr_al)), float(np.mean(corr_al > 0))))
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
            i, t, c = self._update(self.qrun, self.opt_run, NUM_RUN_ACTIONS, mb, self.qrun_t, False)
            out_run[0].extend(i); out_run[1].extend(t); out_run[2].extend(c)
        n_run_mb = len(self.al_stats)
        for mb in dwell_minibatchs:
            i, t, c = self._update(self.qdw, self.opt_dw, NUM_DWELL_ACTIONS, mb, self.qdw_t, True)
            out_dw[0].extend(i); out_dw[1].extend(t); out_dw[2].extend(c)
        if self.al_stats and self.n_cycles % 100 == 0:
            # 【2026-11-29】アドバンテージ学習の補正の大きさ（走行用・停車用の平均と、補正が正の遷移の割合）を100サイクルごとに出す
            ar, ad = self.al_stats[:n_run_mb], self.al_stats[n_run_mb:]
            f = lambda xs, k: float(np.mean([x[k] for x in xs])) if xs else float("nan")
            print(f"[Learner] アドバンテージ学習 学習の回数 {self.n_cycles}: 補正の平均 走行 {f(ar, 0):.3f}（正の割合 {f(ar, 1):.2f}）・"
                  f"停車 {f(ad, 0):.3f}（正の割合 {f(ad, 1):.2f}）", flush=True)
        self.al_stats = []
        if DWELL_TAU > 0:
            self._soft_update_dwell()          # 【2026-11-29 ①】停車用は毎サイクル少しずつ（下の同期では写さない）
        self.n_cycles += 1
        if self.n_cycles % self.target_sync == 0:
            self._sync(dwell=not DWELL_TAU > 0)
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
def find_resume_weights(run_dir, cycle=None):
    """【2026-11-13】再開に使う重み（<サイクル>.weights.h5 と <サイクル>_dwell.weights.h5 の組）を探す。
    cycle を渡さなければ、h5 として開ける組のうち最も新しいもの（停電などで書きかけになった組は飛ばす）。"""
    import re
    import h5py
    cyc = sorted({int(m.group(1)) for m in (re.match(r"^(\d+)\.weights\.h5$", f) for f in os.listdir(run_dir)) if m},
                 reverse=True)
    if cycle is not None:
        cyc = [int(cycle)] if int(cycle) in cyc else []
    for c in cyc:
        a = os.path.join(run_dir, f"{c}.weights.h5")
        b = os.path.join(run_dir, f"{c}_dwell.weights.h5")
        try:
            for p in (a, b):
                with h5py.File(p, "r") as h:
                    list(h.keys())
        except Exception as e:      # 書きかけ・無い
            print(f"[再開] サイクル {c} の重みは使えません（{type(e).__name__}）。前のサイクルを探します")
            continue
        return c, a, b
    raise SystemExit(f"[再開] {run_dir} に使える重み（<サイクル>.weights.h5 と _dwell.weights.h5 の組）がありません"
                     + (f"（サイクル {cycle}）" if cycle is not None else ""))


def written_cycles(run_dir):
    """history.csv・history_start.csv にもう書かれているサイクル（再開で二重に書かないため）。"""
    out = {}
    for name in ("history.csv", "history_start.csv", "history_demo_limit.csv", "history_origin.csv"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            with open(p, newline="") as f:
                out[name] = {row[0] for row in csv.reader(f) if row}
    return out


def config_from_run(run_dir):
    """【2026-11-13】止まった学習の run_config.json から main の引数を作る（同じ設定で続けるため）。"""
    with open(os.path.join(run_dir, "run_config.json"), encoding="utf-8") as f:
        rc = json.load(f)
    sw = rc.get("seg_start_weights") or {}
    db = rc.get("dwell_batches") or [DWELL_BATCHES, DWELL_BATCH_SIZE]
    return dict(
        num_actors=rc.get("num_actors", 6), gamma=rc.get("gamma", 0.9975), time_step=rc.get("time_step", 1.0),
        reward_mode=rc.get("reward_mode", "auto"), double_dqn=rc.get("double_dqn", True),
        test_interval=rc.get("test_interval", 100),
        dwell_nstep=rc.get("dwell_nstep", DWELL_NSTEP), dwell_priority=rc.get("dwell_priority", DWELL_PRIORITY),
        seg_start_prob=rc.get("seg_start_prob", SEG_START_PROB), dwell_batches=db[0], dwell_batch_size=db[1],
        stop_mode=rc.get("stop_mode", "precise"), fail_absorb_s=rc.get("fail_absorb_s", CFG.FAIL_ABSORB_S),
        ontime_prob=rc.get("ontime_depart_prob", CFG.ONTIME_DEPART_PROB), long_dwell_obs=rc.get("long_dwell_obs", True),
        target_sync=rc.get("target_sync_cycles", 1),
        run_nstep=rc.get("run_nstep", 1), demo_prob=rc.get("demo_prob", 0.0),
        demo_switch_max=rc.get("demo_switch_max_steps", DEMO_SWITCH_MAX),
        trains_ontime_prob=rc.get("trains_ontime_prob", 0.0),
        pre_start_weight=float(sw.get("pre_fwd", 0.0)) + float(sw.get("pre_plain", 0.0)),
        pre_event_max_s=rc.get("pre_event_max_s", PRE_EVENT_MAX_S),
        long_depart_weight=float(sw.get("long_depart", 0.0)), long_hold_s=rc.get("long_hold_s", LONG_HOLD_S),
        # 【2026-11-25 §17.12】制限速度に近づいた歩からの切り替え（無い run は今までどおり0）
        demo_limit_prob=rc.get("demo_limit_prob", 0.0), demo_limit_margin=rc.get("demo_limit_margin_kmh", DEMO_LIMIT_MARGIN),
        demo_limit_delay_max=rc.get("demo_limit_delay_max_steps", DEMO_LIMIT_DELAY_MAX))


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
         run_nstep=RUN_NSTEP, demo_prob=DEMO_PROB, demo_switch_max=DEMO_SWITCH_MAX,
         trains_ontime_prob=TRAINS_ONTIME_PROB, pre_start_weight=PRE_START_WEIGHT, pre_event_max_s=PRE_EVENT_MAX_S,
         long_depart_weight=LONG_DEPART_WEIGHT, long_hold_s=LONG_HOLD_S,
         demo_limit_prob=DEMO_LIMIT_PROB, demo_limit_margin=DEMO_LIMIT_MARGIN, demo_limit_delay_max=DEMO_LIMIT_DELAY_MAX,
         resume_dir=None, resume_cycle=None, resume_warmup=200):
    num_states = EnvironmentYMulti.obs_size(long_dwell_obs)        # 【2026-11-26】制限速度の余裕の観測（CFG.LIMIT_OBS）なら65
    seg_w = seg_start_weights(pre_start_weight, long_depart_weight)
    now = datetime.datetime.now()
    root = os.path.abspath(os.path.dirname(__file__))
    if resume_dir:
        # 【2026-11-13】止まった学習を同じ出力先で続ける（run_config.json は書き直さず、再開の記録だけ足す）
        dir_name = os.path.abspath(resume_dir)
        start_cycle, w_run, w_dw = find_resume_weights(dir_name, resume_cycle)
        cp = os.path.join(dir_name, "run_config.json")
        with open(cp, encoding="utf-8") as f:
            rc = json.load(f)
        rc.setdefault("resumes", []).append({"at": now.strftime("%Y-%m-%d %H:%M:%S"), "from_cycle": start_cycle,
                                            "weights": os.path.basename(w_run), "warmup_episodes": resume_warmup,
                                            "reward_nn_manifest_mtime": time.strftime(
                                                "%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(CFG.REWARD_MANIFEST_PATH)))
                                            if os.path.exists(CFG.REWARD_MANIFEST_PATH) else None})
        with open(cp, "w", encoding="utf-8") as f:
            json.dump(rc, f, ensure_ascii=False, indent=2)
    else:
        start_cycle, w_run, w_dw = None, None, None
        dir_name = os.path.join(root, CFG.DATA_DIR, now.strftime("%Y%m%d%H%M%S") + "_split")
    os.makedirs(dir_name, exist_ok=True)
    with (open(os.devnull, "w") if resume_dir else open(os.path.join(dir_name, "run_config.json"), "w", encoding="utf-8")) as f:
        json.dump({"architecture": "split（走行用3行動 / 停車用2行動・境目で価値を引き継ぐ）",
                   "num_actors": num_actors, "gamma": gamma, "time_step": time_step,
                   "reward_mode": reward_mode, "double_dqn": double_dqn, "num_states": num_states,
                   "long_dwell_obs": bool(long_dwell_obs),
                   # 【2026-11-26】制限速度の余裕の観測・制限速度超過の打ち切り（環境変数 YMULTI_LIMIT_OBS・YMULTI_OVERSPEED_FAIL）
                   "limit_obs": bool(CFG.LIMIT_OBS and long_dwell_obs), "overspeed_fail": bool(CFG.OVERSPEED_FAIL),
                   # 【2026-12-04】規則の状況の観測（環境変数 YMULTI_RULE_OBS。75次元）
                   "rule_obs": bool(CFG.RULE_OBS and CFG.LIMIT_OBS and long_dwell_obs),
                   # 【2026-12-10】時刻表の観測（環境変数 YMULTI_TT_OBS。85次元・東西線だけ。山形の run_config は今までどおりこの鍵を書かない）
                   **({"tt_obs": bool(CFG.TT_OBS and CFG.RULE_OBS and CFG.LIMIT_OBS and long_dwell_obs)} if CFG.LINE == "tozai" else {}),
                   "overspeed_fail_tol_kmh": CFG.OVERSPEED_FAIL_TOL_KMH, "overspeed_fail_value": CFG.OVERSPEED_FAIL_VALUE,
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
                   # 【2026-11-12】案A（先行あり・指令ありで自列車を定時にする確率）・D1・D2（学習の開始点）。設計メモ §10.103
                   "trains_ontime_prob": trains_ontime_prob,
                   "trains_ontime_delay": "遅れ0秒（%.0f%%）・残りは0〜%.0f秒の一様乱数" % (
                       100 * CFG.NORMAL_ONTIME_EXACT_PROB, CFG.NORMAL_ONTIME_JITTER_S),
                   "seg_start_weights": seg_w, "pre_event_max_s": pre_event_max_s, "long_hold_s": long_hold_s,
                   "pre_event": "停車中、記録した待機の行のルール報酬が0.5を下回る最初の歩（発車した歩なら発車の行が0.5以上）の"
                                "1〜pre_event_max_s 秒前。先行クリア残時間＞0 なら pre_fwd・そうでなければ pre_plain",
                   # 【2026-11-25 §17.12】制限速度に近づいた歩から、次の駅に止まるまで規則どおりの走りに切り替える
                   "demo_limit_prob": demo_limit_prob, "demo_limit_margin_kmh": demo_limit_margin,
                   "demo_limit_delay_max_steps": demo_limit_delay_max,
                   "demo_limit_policy": "エピソードごとに demo_limit_prob の確率で有効。走行中に制限速度を超えている、または惰行しても速度が上がる"
                                        "下り勾配で惰行のまま1秒進むと制限速度−margin を超える歩をきっかけに、0〜delay_max 歩あとから"
                                        "次の駅に止まるまでルール報酬の1歩貪欲（止まったら DQN に戻り、また近づけば切り替える）",
                   "test_interval": test_interval,
                   # 【2026-11-29】アドバンテージ学習（§18.17）・① 停車用の網の学習率の倍率とターゲットネットの近づけ方（§18.18）
                   "adv_alpha": ADV_ALPHA, "adv_clip": ADV_CLIP,
                   "dwell_lr_scale": DWELL_LR_SCALE, "dwell_tau": DWELL_TAU,
                   # 【2026-12-03 §18.20】停車中の目標を発車の先まで延ばす上限（歩。0＝今までどおり停車の n ステップ）
                   "dwell_to_depart_max": DWELL_TO_DEPART_MAX,
                   "test_cases": [t["desc"] for t in TEST_CASES]},
                  f, ensure_ascii=False, indent=2)
    print(f"[apex_ymulti_split] 出力先: {dir_name}")
    if resume_dir:
        print(f"  ★ 途中から再開: サイクル {start_cycle} の重み（{os.path.basename(w_run)}・{os.path.basename(w_dw)}）から。"
              f"設定は run_config.json の値。リプレイを {resume_warmup} エピソード集めてから学習を始める")
    print(f"  Q網: 走行用 {NUM_RUN_ACTIONS}行動 / 停車用 {NUM_DWELL_ACTIONS}行動（境目で価値を引き継ぐ）"
          f" / 観測 {num_states} 次元{'（長い停車の観測つき）' if long_dwell_obs else ''} / Double DQN={double_dqn} / 報酬={reward_mode}")
    print(f"  停止: {'精密（駅手前で0.5秒・0.1秒に刻む・駅の−10m〜+5mで到着・駅手前の優先度を上乗せ）' if stop_mode == 'precise' else 'ざっくり（1.0秒のまま・駅の−30m〜+5mで到着・駅手前の優先度の上乗せなし。停止位置は学習のあとに TASC で補正）'}")
    print(f"  運転見合わせ: 打ち切り（価値を引き継ぐ）/ 失敗: 失敗の評価のまま {fail_absorb_s:.0f} 秒留まったとみなす"
          f" / 白兎を定刻に発車させる確率 {ontime_prob:.2f}")
    if CFG.LIMIT_OBS or CFG.OVERSPEED_FAIL:
        print(f"  制限速度: 余裕の観測 {'あり（末尾2次元）' if CFG.LIMIT_OBS and long_dwell_obs else 'なし'} / "
              f"規則の状況の観測 {'あり（末尾10次元）' if CFG.RULE_OBS and CFG.LIMIT_OBS and long_dwell_obs else 'なし'} / "
              + (f"時刻表の観測 {'あり（末尾10次元）' if CFG.TT_OBS and CFG.RULE_OBS and CFG.LIMIT_OBS and long_dwell_obs else 'なし'} / "
                 if CFG.LINE == "tozai" else "") +
              f"超過の打ち切り {'あり（+' + format(CFG.OVERSPEED_FAIL_TOL_KMH, 'g') + 'km/h を超えたら失敗・値 ' + format(CFG.OVERSPEED_FAIL_VALUE, 'g') + '）' if CFG.OVERSPEED_FAIL else 'なし'}")
    print(f"  途中開始の確率 {seg_start_prob:.2f}（白兎到着・駅発車の保存から再開）"
          f" / 1サイクルの更新: 走行 {RUN_BATCHES}×{RUN_BATCH_SIZE}・停車 {dwell_batches}×{dwell_batch_size}")
    print(f"  n ステップ: 走行 {run_nstep}・停車 {dwell_nstep} / 規則どおりの走りに切り替える確率 {demo_prob:.2f}"
          f"（切り替える歩は 0〜{demo_switch_max} の一様乱数。学習の記録は DQN だけで走ったエピソードで数える）")
    if DWELL_LR_SCALE != 1.0 or DWELL_TAU > 0:
        print(f"  ★ ① 停車用の網だけ学習をゆっくりに（11/29 §18.18）: 学習率 {DWELL_LR_SCALE:g} 倍・ターゲットネットは"
              + (f"毎サイクル {DWELL_TAU:g} ずつ近づける" if DWELL_TAU > 0 else f" {target_sync} サイクルごとに写す（今までどおり）"))
    print(f"  案A: 先行あり・指令ありで自列車を定時にする確率 {trains_ontime_prob:.2f}"
          f" / 開始点の重み 白兎着{seg_w['arrive']:g}・発車{seg_w['depart']:g}"
          f"・待つ理由が消える前（D1・1〜{pre_event_max_s}秒前）{seg_w['pre_fwd'] + seg_w['pre_plain']:g}"
          f"・{long_hold_s:.0f}秒以上待ったあとの発車（D2）{seg_w['long_depart']:g}")
    if demo_limit_prob > 0:
        print(f"  ★ 制限速度に近づいた歩から規則どおりに切り替える（11/25 §17.12）: 確率 {demo_limit_prob:.2f}・"
              f"きっかけ 惰行1秒で制限速度−{demo_limit_margin:g}km/h を超える下り／超えている・"
              f"切り替えるまで 0〜{demo_limit_delay_max} 歩・次の駅に止まるまで（数は history_demo_limit.csv）")

    def make_actors(seed_base):
        eps = np.linspace(0.001, 0.4, num_actors, dtype=np.float32)
        return [ActorSplit.remote(pid=i, epsilon=float(eps[i]), gamma=gamma, time_step=time_step,
                                  reward_mode=reward_mode, seed=seed_base + i,
                                  dwell_nstep=dwell_nstep, dwell_priority=dwell_priority,
                                  seg_start_prob=seg_start_prob, stop_mode=stop_mode,
                                  fail_absorb_s=fail_absorb_s, ontime_prob=ontime_prob,
                                  long_dwell_obs=long_dwell_obs,
                                  run_nstep=run_nstep, demo_prob=demo_prob, demo_switch_max=demo_switch_max,
                                  trains_ontime_prob=trains_ontime_prob, pre_start_weight=pre_start_weight,
                                  pre_event_max_s=pre_event_max_s, long_depart_weight=long_depart_weight,
                                  long_hold_s=long_hold_s, demo_limit_prob=demo_limit_prob,
                                  demo_limit_margin=demo_limit_margin, demo_limit_delay_max=demo_limit_delay_max)
                for i in range(num_actors)]

    ray.init()
    beta = 0.4 if start_cycle is None else min(0.4 + 0.6 * start_cycle / 20000.0, 1.0)
    actors = make_actors(1000 + (start_cycle or 0))     # 再開のときは前と違う乱数の種で
    rep_run = Replay(buffer_size=2 ** 19)
    rep_dw = Replay(buffer_size=2 ** 17)
    learner = LearnerSplit.remote(time_step=time_step, double_dqn=double_dqn, long_dwell_obs=long_dwell_obs,
                                  target_sync=target_sync)
    ref = learner.define_network.remote()
    current_weights = ray.put(ray.get(ref))
    free_ray_refs(ref)
    if resume_dir:
        # 【2026-11-13】保存した重みを学習器に読み込む（ターゲットネットも同じ重みにそろう）
        current_weights = ray.put(ray.get(learner.load_weight_files.remote(w_run, w_dw)))
    old_weight_refs = deque()
    tester = TesterSplit.remote(time_step, reward_mode, stop_mode, long_dwell_obs)
    ep_stats = deque(maxlen=200)
    # 【2026-11-29 ③】羽前成田の発車直後から始める短いエピソード（apex_ma_ymulti の --origin-prob。info の start が "origin"）は
    # 別に数える（ep_stats に混ぜると、直近200本の通し・開始点の内訳が今までの学習と比べられなくなる）
    origin_stats = deque(maxlen=200)

    def absorb(finished_ref):
        td_r, tr_r, td_d, tr_d, pid, info = ray.get(finished_ref)
        if len(tr_r):
            rep_run.add(td_r, tr_r)
        if len(tr_d):
            rep_dw.add(td_d, tr_d)
        (origin_stats if info.get("start") == "origin" else ep_stats).append(info)
        free_ray_refs(finished_ref)
        return pid

    wip_actors = [a.rollout.remote(current_weights) for a in actors]
    for _ in range(30 if not resume_dir else max(30, int(resume_warmup))):     # 最初にリプレイを少し溜める（再開のときは多めに）
        finished, wip_actors = ray.wait(wip_actors, num_returns=1)
        pid = absorb(finished[0])
        wip_actors.append(actors[pid].rollout.remote(current_weights))

    def new_learner_job():
        r_run = ray.put(sample_batches(rep_run, RUN_BATCHES, RUN_BATCH_SIZE, beta))
        r_dw = ray.put(sample_batches(rep_dw, dwell_batches, dwell_batch_size, beta))
        return learner.update_network.remote(r_run, r_dw), (r_run, r_dw)

    wip_learner, mb_ref = new_learner_job()
    update_cycles = 1 if start_cycle is None else int(start_cycle)
    wip_tester = tester.test_play.remote(current_weights, dir_name, str(0 if start_cycle is None else start_cycle))
    done_rows = written_cycles(dir_name)      # 再開のとき、もう書かれているサイクルの行は二重に書かない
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
                # 【2026-11-12 案A】通しのエピソードのうち、定時（遅れ9秒以下）で先行・指令がいるシナリオの割合
                full_all = [e for e in ep_stats if e["start"] == "full"]
                ot = np.mean([1.0 if e.get("ontime_trains") else 0.0 for e in full_all]) if full_all else 0.0
            else:
                kinds, goal, rew, n_demo, ot = Counter(), 0.0, 0.0, 0, 0.0
            # 【2026-11-25 §17.12】制限速度に近づいた歩からの切り替え（直近200本）: 有効にした本数・切り替えた本数・規則どおりの歩
            lim_ev = [ev for e in ep_stats for ev in e.get("lim_events", [])]
            lim_sw = [ev for ev in lim_ev if ev.get("switched")]
            n_lim_ep = sum(1 for e in ep_stats if e.get("lim_steps", 0) > 0)
            lim_txt = (f"・制限速度で切り替え{n_lim_ep}本{len(lim_sw)}回" if demo_limit_prob > 0 else "")
            n_run = rep_run.buffer_size if rep_run.is_full else rep_run.count
            n_dw = rep_dw.buffer_size if rep_dw.is_full else rep_dw.count
            # 【2026-11-29 ③】羽前成田の発車直後から始める短いエピソード（直近200本）: 停滞した本数・最初の歩で力行しなかった本数
            org_txt = ""
            if origin_stats:
                n_org_fail = sum(1 for e in origin_stats if e.get("failed"))
                n_org_hes = sum(1 for e in origin_stats if e.get("origin_first") not in (None, int(Actions.acceleration)))
                org_txt = f" | 羽前成田の発車直後から{len(origin_stats)}本（停滞{n_org_fail}・最初の歩で力行しない{n_org_hes}）"
            print(f"learner {time.time()-t:.2f}s cycle={update_cycles} beta={beta:.5f} "
                  f"buffer 走行{n_run}/停車{n_dw} | 直近の開始点 通し{kinds['full']}（定時で列車あり{ot*100:.0f}%）・白兎着{kinds['arrive']}"
                  f"・発車{kinds['depart']}・待つ理由が消える前{kinds['pre_fwd']}+{kinds['pre_plain']}・長い待ちのあと{kinds['long_depart']}"
                  f"（うち規則どおりに切り替え{n_demo}{lim_txt}） | 通しエピソード（DQN だけ）: 到達率{goal*100:.0f}% 平均報酬{rew:+.1f}"
                  + org_txt)
            t = time.time()

            if update_cycles % test_interval == 0:
                gc.collect()
                score, fname, n_goal, tc0 = ray.get(wip_tester)
                free_ray_refs(wip_tester)
                print(f"[Tester] cycle={fname} 合計報酬={score:+.1f} "
                      f"到達 {n_goal}/{len(TEST_CASES)} ケース / 通常運転={tc0:+.1f}")
                if str(fname) not in done_rows.get("history.csv", set()):
                    with open(os.path.join(dir_name, "history.csv"), "a", newline="") as f:
                        csv.writer(f).writerow((fname, score, n_goal, tc0, goal, rew,
                                                kinds["full"], kinds["arrive"], kinds["depart"]))
                # 【2026-11-12】開始点の内訳（直近200本）と案A の割合は別のファイルに（history.csv の列は今までどおり）
                hs = os.path.join(dir_name, "history_start.csv")
                new_file = not os.path.exists(hs)
                if str(fname) not in done_rows.get("history_start.csv", set()):
                    with open(hs, "a", newline="") as f:
                        w = csv.writer(f)
                        if new_file:
                            w.writerow(("cycle",) + ("full",) + START_KINDS + ("demo", "full_ontime_trains_frac"))
                        w.writerow((fname, kinds["full"]) + tuple(kinds[k] for k in START_KINDS) + (n_demo, round(float(ot), 4)))
                # 【2026-11-25 §17.12】制限速度に近づいた歩からの切り替えの数（直近200本）。区間ごとの切り替え・切り替えた歩で超えていた割合
                if demo_limit_prob > 0 and str(fname) not in done_rows.get("history_demo_limit.csv", set()):
                    hl = os.path.join(dir_name, "history_demo_limit.csv")
                    new_file = not os.path.exists(hl)
                    secs = Counter(ev["section"] for ev in lim_sw)
                    with open(hl, "a", newline="") as f:
                        w = csv.writer(f)
                        if new_file:
                            w.writerow(("cycle", "episodes", "armed", "switched_episodes", "triggers", "switches",
                                        "rule_steps", "rule_steps_demo_start", "switch_over_frac", "switch_over_mean_kmh",
                                        "switches_by_section"))
                        w.writerow((fname, len(ep_stats), sum(1 for e in ep_stats if e.get("lim_armed")), n_lim_ep,
                                    len(lim_ev), len(lim_sw), sum(e.get("lim_steps", 0) for e in ep_stats),
                                    sum(e.get("demo_steps", 0) for e in ep_stats),
                                    round(float(np.mean([ev["switch_over_kmh"] > 0 for ev in lim_sw])), 3) if lim_sw else "",
                                    round(float(np.mean([ev["switch_over_kmh"] for ev in lim_sw])), 2) if lim_sw else "",
                                    " ".join(f"{k}:{v}" for k, v in sorted(secs.items()))))
                # 【2026-11-29 ③】羽前成田の発車直後から始める短いエピソードの数（直近200本）。最初の歩の操作・停滞・最初の力行までの歩
                if origin_stats and str(fname) not in done_rows.get("history_origin.csv", set()):
                    ho = os.path.join(dir_name, "history_origin.csv")
                    new_file = not os.path.exists(ho)
                    firsts = Counter(e.get("origin_first") for e in origin_stats)
                    with open(ho, "a", newline="") as f:
                        w = csv.writer(f)
                        if new_file:
                            w.writerow(("cycle", "episodes", "failed", "first_coast", "first_power", "first_brake",
                                        "steps_to_power_mean", "steps_mean"))
                        w.writerow((fname, len(origin_stats), sum(1 for e in origin_stats if e.get("failed")),
                                    firsts.get(int(Actions.coasting), 0), firsts.get(int(Actions.acceleration), 0),
                                    firsts.get(int(Actions.deceleration), 0),
                                    round(float(np.mean([e.get("origin_hes", 0) for e in origin_stats])), 3),
                                    round(float(np.mean([e.get("steps", 0) for e in origin_stats])), 2)))
                wip_tester = tester.test_play.remote(current_weights, dir_name, str(update_cycles))
                sys.stdout.flush()
                if MAX_CYCLES and update_cycles >= int(MAX_CYCLES):
                    # 【2026-11-29】最後の重みの保存とテストが終わるのを待ってから止める（待たずに止めると、11/29 の学習では
                    # 5000_dwell.weights.h5 が書きかけのまま壊れた）。Actor・Learner はこの間も動くが、結果は集めない
                    print(f"=== 最大サイクル {MAX_CYCLES} に達したので、サイクル {update_cycles} の重みの保存とテストを待って止めます ===",
                          flush=True)
                    try:
                        score2, fname2, n_goal2, tc02 = ray.get(wip_tester)
                        print(f"[Tester] cycle={fname2} 合計報酬={score2:+.1f} 到達 {n_goal2}/{len(TEST_CASES)} ケース / "
                              f"通常運転={tc02:+.1f}", flush=True)
                        if str(fname2) not in done_rows.get("history.csv", set()):
                            with open(os.path.join(dir_name, "history.csv"), "a", newline="") as f:
                                csv.writer(f).writerow((fname2, score2, n_goal2, tc02, goal, rew,
                                                        kinds["full"], kinds["arrive"], kinds["depart"]))
                    except Exception as e:
                        print(f"最後のテストを待てませんでした（重みが壊れていないか確かめる）: {e!r}", flush=True)
                    print(f"=== 最大サイクル {MAX_CYCLES} に達したので止めます（テストの結果は {MAX_CYCLES} まで） ===", flush=True)
                    break

            if update_cycles % 1000 == 0:      # メモリ肥大対策（apex_ymulti と同じ）
                print(f"=== [Memory Reset] cycle={update_cycles}{'（Learner は続ける）' if KEEP_LEARNER else ''} ===")
                try:
                    for w in wip_actors:
                        ray.cancel(w)
                    ray.cancel(wip_tester)
                    if not KEEP_LEARNER:
                        ray.cancel(wip_learner)
                except Exception:
                    pass
                for a in actors:
                    ray.kill(a)
                if not KEEP_LEARNER:
                    ray.kill(learner)
                ray.kill(tester)
                if not KEEP_LEARNER:
                    free_ray_refs(mb_ref)
                gc.collect()
                actors = make_actors(1000 + update_cycles)
                if not KEEP_LEARNER:
                    learner = LearnerSplit.remote(time_step=time_step, double_dqn=double_dqn, long_dwell_obs=long_dwell_obs,
                                                  target_sync=target_sync)
                tester = TesterSplit.remote(time_step, reward_mode, stop_mode, long_dwell_obs)
                if not KEEP_LEARNER:
                    ray.get(learner.define_network.remote())
                    ray.get(learner.set_weights.remote(current_weights))
                wip_actors = [a.rollout.remote(current_weights) for a in actors]
                wip_tester = tester.test_play.remote(current_weights, dir_name, str(update_cycles))
                if not KEEP_LEARNER:
                    wip_learner, mb_ref = new_learner_job()      # 続けるときは、走っている Learner の仕事（wip_learner）をそのまま待つ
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
    ap.add_argument("--trains-ontime-prob", type=float, default=TRAINS_ONTIME_PROB,
                    help="案A: 先行あり・指令ありのシナリオで自列車を定時にする確率（既定0.5。0で 11/12 までと同じ）")
    ap.add_argument("--pre-start-weight", type=float, default=PRE_START_WEIGHT,
                    help="D1: 待つ理由が消える少し前の停車から始める開始点の重み（既定1。白兎着・発車はそれぞれ1。0で使わない）")
    ap.add_argument("--pre-event-max-s", type=int, default=PRE_EVENT_MAX_S,
                    help="D1: 待つ理由が消える歩の 1〜この値 秒前の状態を保存する（既定10）")
    ap.add_argument("--long-depart-weight", type=float, default=LONG_DEPART_WEIGHT,
                    help="D2: 長く待ったあとの発車から始める開始点の重み（既定1。0で使わない＝発車の保存は今までどおり depart）")
    ap.add_argument("--long-hold-s", type=float, default=LONG_HOLD_S,
                    help="D2: この秒数以上止まってから発車した瞬間を長く待ったあとの発車として保存する（既定120）")
    ap.add_argument("--demo-limit-prob", type=float, default=DEMO_LIMIT_PROB,
                    help="【11/25 §17.12】エピソードごとにこの確率で、制限速度に近づいた歩から次の駅に止まるまで規則どおりの走りに切り替える"
                         "（既定0＝今までどおり。5駅の入口 apex_ext5_ymulti は 0.5）")
    ap.add_argument("--demo-limit-margin", type=float, default=DEMO_LIMIT_MARGIN,
                    help="きっかけ: 惰行のまま1秒進むと「制限速度 − この値[km/h]」を超える下り勾配、または制限速度を超えている（既定1）")
    ap.add_argument("--demo-limit-delay-max", type=int, default=DEMO_LIMIT_DELAY_MAX,
                    help="きっかけから切り替えるまで DQN がそのまま走る歩（0〜この値の一様乱数。既定40）")
    ap.add_argument("--resume", default=None, metavar="RUN",
                    help="止まった学習の出力先（data_ymulti/<日時>_split）。残っている最後の重みから、その run の設定で続ける（ほかの引数は使わない）")
    ap.add_argument("--resume-cycle", type=int, default=None, help="再開に使う重みのサイクル（既定は読める最も新しいもの）")
    ap.add_argument("--resume-warmup", type=int, default=200, help="再開のとき、学習を始める前にリプレイへ集めるエピソードの数（既定200）")
    a = ap.parse_args()
    if a.resume:
        kw = config_from_run(a.resume)
        print("[再開] run_config.json の設定で続けます: " + ", ".join(f"{k}={v}" for k, v in kw.items()))
        main(**kw, resume_dir=a.resume, resume_cycle=a.resume_cycle, resume_warmup=a.resume_warmup)
        sys.exit(0)
    main(num_actors=a.actors, gamma=a.gamma, time_step=a.time_step, reward_mode=a.reward,
         double_dqn=not a.no_double, test_interval=a.test_interval,
         dwell_nstep=a.dwell_nstep, dwell_priority=a.dwell_priority,
         seg_start_prob=a.seg_start_prob, dwell_batches=a.dwell_batches,
         dwell_batch_size=a.dwell_batch_size, stop_mode=a.stop_mode,
         fail_absorb_s=a.fail_absorb_s, ontime_prob=a.ontime_depart_prob, long_dwell_obs=(a.obs == "long"),
         target_sync=a.target_sync, run_nstep=a.run_nstep, demo_prob=a.demo_prob, demo_switch_max=a.demo_switch_max,
         trains_ontime_prob=a.trains_ontime_prob, pre_start_weight=a.pre_start_weight, pre_event_max_s=a.pre_event_max_s,
         long_depart_weight=a.long_depart_weight, long_hold_s=a.long_hold_s,
         demo_limit_prob=a.demo_limit_prob, demo_limit_margin=a.demo_limit_margin,
         demo_limit_delay_max=a.demo_limit_delay_max)
