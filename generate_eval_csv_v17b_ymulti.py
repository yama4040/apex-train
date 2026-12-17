# -*- coding: utf-8 -*-
"""
報酬NN の穴を埋める評価用CSV（2026-11-03・利用者の依頼・設計メモ §10.77）。**プロンプト・規則は v17 のまま**。

11/03 の検証（設計メモ §10.76）で、学習中の DQN（20261103004057_split）が通る状態のうち、報酬NN（11/03 00:29・v17 のラベル込み）が
v17 の規則と食い違い、しかも LLM のラベルは規則どおり（学習データで |LLM − 規則| が小さい）なのに学習の行が少ない局面が見つかった。
そこを LLM に評価させて報酬NN を学び直すためのデータ。**DQN の学習を続けたまま作れるよう、山形のモジュールは読むだけ**（GPU も使わない）。

出力: 評価用csv_Yamagata_v17b/（評価ランナーはファイル名の順に処理する。重要な順）
  01_遅延回復の局面.csv            遅延回復モードの「今惰行しても定刻に着ける（加速は不要）」「天井ぎりぎりまで出ている」「維持帯で惰行・加速している途中」
                                   「急な上り」「必要な速度に届いていない」などの状態（3ノッチの組）。報酬NN は惰行している途中・加速が不要なときの力行を
                                   高く付けすぎていた（天井ぎりぎり: 報酬NN 0.88・LLM 0.30）。DQN は v_std を約9km/h 上回ってから通常運転に戻って制動していた
  02_帯の中の脚.csv                v17 の帯（見込み・続ける）で惰行している途中・加速している途中・上端以上、突発的な遅延を観測したあと、v11 の這う局面。
                                   報酬NN はどちらの脚にいるかを見分けず、惰行している途中の力行を高く・惰行を低く付けていた（帯〔見込み〕: 力行 0.81／LLM 0.36・
                                   惰行 0.47／LLM 0.94）。脚の途中で切り替えやすくなり、5秒未満の往復（ノコギリ運転の上限の罠）に入る入口になる
  03_速すぎと減速しすぎほか.csv    通常運転で v_std を2km/h 以上上回ったとき（報酬NN は v_std+2〜5km/h の力行に 0.44／LLM 0.12）・v_std の −2〜+2km/h・
                                   次駅への減速フェーズの減速しすぎ・停車延長後の再加速・低速からの再加速・v_std より5km/h 以上遅いとき
  参考/                            状態の一覧（区分・報酬NN と v17 のルール報酬の値）・区分の表・シナリオの一覧
  どれも、学習データの LLM ラベルが規則どおり（|LLM − 規則| が小さい）の局面だけ。LLM が規則から外れる局面（前詰まりの目安の範囲・
  間隔調整で後ろが詰まっているとき・通常運転の v_std −5〜−2km/h の惰行・駅出発直後・制動開始点の付近）は、データを足しても直らないので入れない

候補の走らせ方
  DQN の再生    20261103004057_split のテスト（--dqn-cycles。既定は下の DQN_CYCLES）の全ケース。記録した操作を同じ環境（ざっくり停止・63次元）で再生する
  決まった方策   自列車が遅れている（10〜90秒・羽前成田発と白兎発・先行や後続がいる組も）シナリオで、遅延回復の理想（check_reward_sanity の
                recover_near_limit）・加速は不要になっても天井まで加速し続ける（DQN の外れ方）・それに加えて通常運転に戻ったら v_std まで制動・標準運転
選び方  ノコギリ運転の上限が当たる状態は入れない（上限の扱い〔11/01 の案2〕を変えるとラベルが変わるため）。報酬NN と規則の差（ノッチの中の最大）が
        GAP_MIN 以上か、最も高いノッチが違う状態を候補にし、区分（局面 × 区間〔01 は DQN か決まった方策かも〕）ごとに √件数で配り、
        区分の中は食い違いが最も大きい点から始めて、特徴量で互いに離れた順に選ぶ（02・03 は DQN の再生だけ）

    cd /home/haru1/apex-train
    uv run python generate_eval_csv_v17b_ymulti.py --plan              # 候補の数と配り方だけ（候補は coverage_ymulti/candidates_v17b.pkl に控える）
    uv run python generate_eval_csv_v17b_ymulti.py --reuse-candidates  # 書き出す（--states01〜03 状態の数・--workers 並列数）
    uv run python evaluate_csv_with_llm_ymulti.py --in-dir 評価用csv_Yamagata_v17b --out-dir 評価済ログ_Yamagata_v17b --dry-run
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""              # GPU は使わない（学習中の DQN の学習器と取り合わない。10/29）
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import io
import re
import json
import glob
import time
import argparse
import contextlib
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import standard_policy_ymulti as SP
import check_reward_sanity_ymulti as CK
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_v8_ymulti as V8
import generate_eval_csv_v17_ymulti as G17
from generate_eval_csv_visited_ymulti import farthest_points

OUT_DIR = "評価用csv_Yamagata_v17b"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261103004057_split")
# 12,000〜最新を約400サイクルおき（14,500〜17,000 は Q が跳ね上がって往復が多かった時期。17,200 からは Q が実際の収益に戻った）
DQN_CYCLES = [12000, 12400, 12800, 13200, 13600, 14000, 14400, 14800, 15200, 15600, 16000, 16400, 16800, 17200, 17600, 18000, 18200]
C_, P_, B_ = COV.C_, COV.P_, COV.B_
NM = {C_: "惰行", P_: "力行", B_: "制動"}
FILES = {"01": "01_遅延回復の局面.csv", "02": "02_帯の中の脚.csv", "03": "03_速すぎと減速しすぎほか.csv"}
GAP_MIN = {"01": 0.15, "02": 0.2, "03": 0.25}   # 報酬NN と規則の差（ノッチの中の最大）がこれ以上か、最も高いノッチが違えば候補
TIE_RULE = 0.1           # 規則の値の1番目と2番目の差がこれ未満なら、報酬NN の最も高いノッチが違っても食い違いに数えない
# 局面（case_of の名前）。11/03 の集計で、LLM のラベルが規則どおりなのに、DQN が通った状態で報酬NN が規則と食い違う局面
TARGETS = {
    "01": ("遅延回復・加速は不要", "遅延回復・ぎりぎりまで出ている", "遅延回復・上端で惰行に移った直後", "遅延回復・維持帯・惰行の途中",
           "遅延回復・維持帯・加速の途中", "遅延回復・維持帯・急な上り", "遅延回復・維持帯・下り勾配", "遅延回復・必要な速度に届いていない",
           "遅延回復・下端で再力行した直後"),
    "02": ("見込み・帯（続ける）・惰行の途中", "見込み・帯（続ける）・加速の途中", "見込み・帯（続ける）・上端以上",
           "見込み・帯（見込み）・惰行の途中", "見込み・帯（見込み）・加速の途中", "見込み・帯（見込み）・上端以上",
           "見込み・観測・力行の途中", "見込み・観測・惰行", "這う（v11）"),
    "03": ("通常・速すぎ（v_std+2以上）", "通常・v_std付近（−5〜+2）", "減速・減速しすぎ", "停車延長後の再加速（v13）",
           "低速・再加速（ちんたら）", "通常・v_std−5より遅い"),
}
DQN_ONLY = ("02", "03")


def _f(r, k, default=0.0):
    return rf._f(r, k, default)


def _slim(raw):
    return {k: raw.get(k) for k in rf.RAW_COLS}


# =============================================================================
# 局面の名前（rule_reward_ymulti._evaluate_running_base の順に合わせた分類。11/03 の集計と同じ）
# =============================================================================
_DR = (("加速は不要", "加速は不要"), ("まだ届いていない", "必要な速度に届いていない"), ("維持帯より遅い", "維持帯より遅い"),
       ("下り勾配", "維持帯・下り勾配"), ("急な上り勾配", "維持帯・急な上り"), ("再力行した直後", "下端で再力行した直後"),
       ("惰行に移った直後", "上端で惰行に移った直後"), ("加速している途中", "維持帯・加速の途中"),
       ("惰行している途中", "維持帯・惰行の途中"), ("ぎりぎりまで出ている", "ぎりぎりまで出ている"))
_SF = (("遅い", "目安より遅い"), ("加速している途中", "範囲で加速の途中"), ("惰行している途中", "範囲で惰行の途中"),
       ("上限以上", "上限以上"), ("所定の停車時間を過ぎ", "先行が所定を過ぎて停車"))


def case_of(raw):
    """(局面の名前, ノコギリ運転の上限が当たるか)。走行中だけ（停車中は '停車中'）。"""
    _s = RR._s
    if _f(raw, "is_dwelling") >= 0.5:
        return "停車中", False
    mode = raw.get("mode") or rf.decide_mode(raw)
    cap = RR.sawtooth_cap(raw) < 1.0
    speed, signal, limit = _f(raw, "current_speed"), _f(raw, "signal_speed"), _f(raw, "speed_limit")
    dist = _f(raw, "dist_to_next_station")
    phase = _s(raw, "phase")
    brake = _s(raw, "current_notch").startswith("ブレ")
    delta_eff = _f(raw, "delta_stop_eff", dist - _f(raw, "req_stop_dist"))
    if mode == "delay_recovery" and RR.recovery_unneeded_for_backward(raw):
        mode = "normal"
    if signal > 0.0 and speed > signal + 2.0:
        return "即0.0・信号超過", cap
    if speed > 0.5 and ((not brake and delta_eff <= 0.0) or (brake and delta_eff < -5.0)):
        return "即0.0・止まれない", cap
    if (limit > 0.0 and speed > limit + 0.5) or (signal > 0.0 and speed > signal + 0.5):
        return "制限・現示をわずかに超過", cap
    if phase.startswith("駅停車完了"):
        return "停車完了", False
    if RR.waiting_at_limit(raw):
        return "先行待ち", cap
    k = G17.rule_kind(raw)
    if k is not None:
        return "見込み・" + k, cap
    if RR.approach_case(raw) is not None:
        return "駅接近の目安（v16）", cap
    if RR.overstay_crawl_case(raw) is not None:
        return "這う（v11）", cap
    if RR.after_overstay_reaccel_case(raw) is not None:
        return "停車延長後の再加速（v13）", cap
    if speed < 5.0 and dist > 30.0 and signal > 5.0:
        if RR.restart_after_clear(raw) or not phase.startswith("次駅への減速"):
            return "低速・再加速（ちんたら）", cap
    if phase.startswith("次駅への減速"):
        if RR.overslow_core(raw, mode):
            return "減速・減速しすぎ", cap
        b = "余裕0以下" if delta_eff <= 0 else ("余裕15m以下" if delta_eff <= 15 else ("余裕60m以下" if delta_eff <= 60 else "余裕60m超"))
        return "減速・" + b, cap
    dtype = _s(raw, "dispatch_type") or "none"
    if dtype != "none" and _f(raw, "dispatch_station_ahead", -1.0) >= 2.0 and mode == "anti_mid_stop":
        mode = "normal"
    if mode == "anti_mid_stop":
        sfs = _f(raw, "signal_free_speed", None)
        if sfs is None:
            return "駅間停車防止・回避速度なし", cap
        m = speed - sfs
        return "駅間停車防止・" + ("上限+5超" if m > 5 else ("上限超" if m > 0 else ("上限−10以内" if m > -10 else "下げすぎ"))), cap
    if mode == "spacing":
        dev = _f(raw, "headway_deviation")
        if dev < 0.0:
            sf = RR.spacing_front_case(raw, mode)
            if sf is not None:
                return "間隔調整・前詰まりの目安・" + next((lab for key, lab in _SF if key in sf[0]), "そのほか"), cap
        if _f(raw, "coast_reachable") < 0.5 and dist > 400.0:
            return "間隔調整・惰行で届かない", cap
        return "間隔調整・" + ("前詰まり" if dev < 0 else "後ろ詰まり"), cap
    if phase.startswith("駅出発直後"):
        return f"出発直後・{mode}", cap
    over = speed - _f(raw, "v_std")
    if mode == "delay_recovery":
        if over >= CFG.V_STD_OVER_TOL and not phase.startswith("巡航"):
            return "遅延回復・巡航以外で速すぎ", cap
        name = RR.delay_recovery_case(raw)[0]
        return "遅延回復・" + next((lab for key, lab in _DR if key in name), "維持帯・そのほか"), cap
    if mode == "normal" and phase.startswith("巡航"):
        if RR.std_accel_case(raw, mode) is not None:
            return "通常・標準曲線の加速区間", cap
        if over >= CFG.V_STD_OVER_GRADE_START:
            return "通常・速すぎ（v_std+2以上）", cap
        if over < -5.0:
            return "通常・v_std−5より遅い", cap
        return "通常・v_std付近（−5〜+2）", cap
    return f"そのほか・{mode}・{phase[:6]}", cap


def which_file(cat, raw, src):
    """この状態を入れるファイル（"01"〜"03"。入れなければ None）。"""
    for fileno, cats in TARGETS.items():
        if cat in cats:
            if fileno in DQN_ONLY and src != "DQN":
                return None
            # 通常運転の v_std 付近は +0〜2km/h だけ（報酬NN が惰行を低く見ている。LLM 0.94・報酬NN 0.73）。−5〜−2km/h の惰行は規則の下書き（0.9）と
            # プロンプト・LLM（0.4）が食い違い（10/30）、−2〜0km/h は規則の値が力行・惰行とも0.9前後で入れ替わりに意味が無い
            if cat.startswith("通常・v_std付近") and _f(raw, "current_speed") - _f(raw, "v_std") <= 0.0:
                return None
            return fileno
    return None


# =============================================================================
# シナリオと走らせ方
# =============================================================================
def scenarios():
    """遅延回復の局面を通る決まった方策のシナリオ。(名前, reset の引数)"""
    fwd = {"f_train_csv": CFG.f_train_csv(65, CFG.STD_DWELL, CFG.STD_DWELL), "headway": 120.0}
    out = []
    for sec in (0, 1):
        for d in (10, 15, 20, 30, 45, 60, 90):
            out.append((f"区間{sec}_遅れ{d}s", {"delay": float(d), "start_section": sec}))
        for d in (20, 45):
            out.append((f"区間{sec}_遅れ{d}s_先行65", {"delay": float(d), "start_section": sec, **fwd}))
    for d in (20, 45):
        for bw in (0.0, 120.0):
            out.append((f"区間0_遅れ{d}s_後続{bw:.0f}s", {"delay": float(d), "backward_delay": bw}))
    return out


def _ceil_band(env, st):
    """遅延回復の天井まで加速する（「加速は不要」を見ない）。帯の中は今の脚を続ける。返り値: ノッチ（遅延回復でなければ None）"""
    raw = env.last_raw_state or {}
    late = float(raw.get("total_delay") or 0) >= 10.0 and not str(raw.get("phase", "")).startswith("次駅への減速")
    if not late:
        return None
    speed, ceil = env.speed, RR.recovery_ceiling(raw)
    if speed < ceil - RR.RECOVERY_BAND_LOW:
        a = P_
    elif speed >= ceil - RR.RECOVERY_BAND_HIGH:
        a = C_
    else:
        a = st.get("last") if st.get("last") in (P_, C_) else P_
    st["last"] = a
    return a


def overpower(env, st):
    """加速は不要（今惰行しても定刻に着ける）になっても天井まで加速し続ける（11/03 の DQN の外れ方）。遅れが10秒未満に戻ったら v_std に沿う。"""
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B_
    a = _ceil_band(env, st)
    return a if a is not None else SP.follow_action(env, st)


def overpower_brake(env, st):
    """overpower に加えて、通常運転に戻ったとき v_std を3km/h 以上上回っていたら v_std まで制動する（11/03 の DQN）。"""
    if st.get("braking") or SP.brake_needed(env):
        st["braking"] = True
        return B_
    a = _ceil_band(env, st)
    if a is not None:
        return a
    raw = env.last_raw_state or {}
    if env.speed > float(raw.get("v_std") or 0.0) + 3.0 or (st.get("slow") and env.speed > float(raw.get("v_std") or 0.0)):
        st["slow"] = True
        return B_
    st["slow"] = False
    return SP.follow_action(env, st)


POLICIES = {"理想": CK.recover_near_limit, "天井まで加速": overpower, "天井まで加速して制動": overpower_brake,
            "標準運転": lambda env, st: SP.follow_action(env, st)}


def build_jobs(dqn_run, cycles):
    jobs = [("pol", name, post) for name, _kw in scenarios() for post in POLICIES]
    if dqn_run:
        run = os.path.basename(os.path.normpath(dqn_run))
        for cyc in cycles:
            for p in sorted(glob.glob(os.path.join(dqn_run, f"{cyc}_*_meta.json")),
                            key=lambda q: int(re.search(r"_(\d+)_meta", q).group(1))):
                meta = json.load(open(p, encoding="utf-8"))
                jobs.append(("dqn", run, int(cyc), int(meta["case"])))
    return jobs


def job_tag(job):
    return f"{job[1]}__c{job[2]}__ci{job[3]}" if job[0] == "dqn" else f"{job[1]}__{job[2]}"


def job_mode(job):
    if job[0] == "dqn":
        cfg = os.path.join("data_ymulti", job[1], "run_config.json")
        return json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    return "rough"


def _make_env(mode):
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=mode, long_dwell_obs=True)


_NNP = None


def nn_predictor():
    global _NNP
    if _NNP is None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from direct_reward_predictor_ymulti import DirectRewardPredictorYMulti
            _NNP = DirectRewardPredictorYMulti(quiet=True)
    return _NNP


def nn_batch(raws):
    """報酬NN（今の本番のモデル）をまとめて推論する（predict_reward と同じ合成・読み出し）。返り値: (値, 特徴量の行列)"""
    p = nn_predictor()
    Xs = np.vstack([rf.state_vector(r, p.state_cols) for r in raws])
    Mo = np.vstack([rf.mode_vector(r, getattr(p, "mode_encoding", "onehot")) for r in raws])
    X = np.hstack([p.scaler.transform(Xs), Mo]).astype(np.float32)
    out = p.model(X, training=False).numpy()
    zp = p.gate_model(X, training=False).numpy()[:, 0] if p.gate_model is not None else np.zeros(len(raws))
    vals = [float(min(max(p._compose(p._readout(o) if p.head == "hl_gauss" else float(o[0]), float(z)), 0.0), 1.0))
            for o, z in zip(out, zp)]
    return vals, Xs


def walk(env, job, scen, on_state, max_steps=6000):
    """job を走らせ、走行中の各歩の手前で on_state(k) を呼ぶ（on_state は状態を変えない）。"""
    if job[0] == "dqn":
        _, run, cyc, ci = job
        meta = json.load(open(os.path.join("data_ymulti", run, f"{cyc}_{ci}_meta.json"), encoding="utf-8"))
        log = pd.read_csv(os.path.join("data_ymulti", run, f"{cyc}_{ci}.csv"), low_memory=False, usecols=["current_notch"])
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset(**meta["kw"])
        for k, nt in enumerate(log["current_notch"]):
            if not env.is_dwelling:
                on_state(k)
            _o, _r, done = env.step(COV.NOTCH[nt])
            if done:
                break
        return
    _, name, post = job
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(**scen[name])
    st, pol = {"braking": False}, POLICIES[post]
    for k in range(max_steps):
        if env.is_dwelling:
            a = CK.rule_greedy(env, {"braking": False})       # 停車はルール貪欲（定刻に発車・塞がれていれば待つ）
            st = {"braking": False}
        else:
            on_state(k)
            a = pol(env, st)
        a = V8.safe(env, a)
        _o, _r, done = env.step(a)
        if done:
            break


def probe(env):
    """許される各ノッチを1歩試す。返り値 [(ノッチ, 1歩後の生の状態, ルール報酬, 局面, 上限)]（状態は元に戻す）。"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    out = []
    for b in (C_, P_, B_):
        if forb[b]:
            continue
        env.restore(snap)
        env.step(b)
        raw = _slim(dict(env.last_raw_state))
        cs, cap = case_of(raw)
        out.append((b, raw, float(RR.evaluate(dict(raw))), cs, cap))
    env.restore(snap)
    return out


def _collect_chunk(items):
    """候補の状態を集める（並列）。状態ごとに3ノッチを試し、報酬NN はその走行の最後にまとめて推論する。"""
    scen = dict(scenarios())
    envs, cands = {}, []
    for ji, job in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]
        src = "DQN" if job[0] == "dqn" else "決まった方策"
        states = []

        def on_state(k, env=env, states=states):
            states.append((k, float(env.position), probe(env)))
        try:
            walk(env, job, scen, on_state)
        except Exception as e:              # 1本の走行の失敗で全体を止めない
            print(f"  走行の失敗 {job_tag(job)}: {e}", flush=True)
            continue
        raws = [t[1] for _k, _p, tr in states for t in tr]
        if not raws:
            continue
        nn, Xs = nn_batch(raws)
        i = 0
        for k, pos, tr in states:
            n = len(tr)
            v_nn, v_ru = np.array(nn[i:i + n]), np.array([t[2] for t in tr])
            xs = Xs[i:i + n]
            i += n
            if n < 2 or any(t[4] for t in tr):
                continue                     # 1ノッチしか許されない状態・ノコギリ運転の上限が当たる状態は入れない
            j0 = next((j for j, t in enumerate(tr) if t[0] == C_), 0)
            cat = tr[j0][3]
            fileno = which_file(cat, tr[j0][1], src)
            if fileno is None:
                continue
            gap = float(np.max(np.abs(v_nn - v_ru)))
            srt = np.sort(v_ru)
            tie = (srt[-1] - srt[-2]) < TIE_RULE
            flip = (not tie) and int(np.argmax(v_nn)) != int(np.argmax(v_ru))
            if not (flip or gap >= GAP_MIN[fileno]):
                continue
            cands.append(dict(ji=ji, k=k, pos=pos, src=src, cat=cat, sec=int(_f(tr[j0][1], "section")), gap=gap, flip=bool(flip),
                              file=fileno, x=xs[j0].astype(np.float32),
                              vals={NM[t[0]]: (round(float(a), 3), round(float(b), 3)) for t, a, b in zip(tr, v_nn, v_ru)}))
    return cands


def flip_of(vals):
    """{ノッチ: (報酬NN, 規則)} → 報酬NN と規則で最も高いノッチが違うか（規則の1番目と2番目の差が TIE_RULE 未満なら数えない）。"""
    ks = list(vals)
    nn = np.array([vals[k][0] for k in ks], dtype=float)
    ru = np.array([vals[k][1] for k in ks], dtype=float)
    srt = np.sort(ru)
    if len(ru) < 2 or srt[-1] - srt[-2] < TIE_RULE:
        return False
    return int(np.argmax(nn)) != int(np.argmax(ru))


def _variants_chunk(items):
    scen = dict(scenarios())
    envs, out = {}, []
    for ji, job, ks in items:
        mode = job_mode(job)
        if mode not in envs:
            envs[mode] = _make_env(mode)
        env = envs[mode]

        def on_state(k, ks=ks, env=env, ji=ji):
            if k in ks:
                out.append((ji, k, probe(env), float(env.position)))
        walk(env, job, scen, on_state)
    return out


def _pool_map(fn, items, workers, parts):
    from concurrent.futures import ProcessPoolExecutor
    chunks = [c for c in (items[i::parts] for i in range(parts)) if c]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, chunks)


# =============================================================================
def select(cd, Xs, d_train, fileno, strat_of, n_states):
    """区分ごとに √件数で配り、区分の中は食い違いの大きい点（と学習データからの遠さ）から始めて互いに離れた順に選ぶ。"""
    sub_all = np.where(cd["file"].values == fileno)[0]
    if len(sub_all) == 0:
        return [], pd.DataFrame()
    strata = np.array([strat_of(cd.iloc[i]) for i in sub_all])
    counts = pd.Series(strata).value_counts()
    q = V8.alloc_sqrt(counts, n_states, floor=1)
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = sub_all[strata == s]
        seed = cd["gap"].values[sub] + 0.3 * cd["flip"].values[sub] + 0.05 * d_train[sub]
        sel = farthest_points(Xs[sub], int(qq), seed)
        picks += [(int(sub[j]), s) for j in sel]
    tab = pd.DataFrame({"候補": counts, "選ぶ": q}).fillna(0).astype(int).sort_values("選ぶ", ascending=False)
    return picks, tab


def rows_from(fileno, job, k, trial, stratum, vals):
    rows = []
    for b, raw, ru, _cs, _cap in trial:
        r = dict(raw)
        r["run_id"] = f"v17b_{fileno}__{job_tag(job)}__k{k}__{COV.TAG[b]}"
        r["cov_stratum"] = stratum
        r["_rule"] = ru
        r["_nn"] = vals.get(NM[b], (np.nan, np.nan))[0]
        rows.append(r)
    return rows


def reference_table(rows):
    out = []
    for r in rows:
        q = dict(r)
        cs, _cap = case_of(q)
        out.append({"run_id": r.get("run_id"), "区分": r.get("cov_stratum", ""), "ノッチ": q.get("current_notch"),
                    "モード": rf.decide_mode(dict(q)), "局面（この行）": cs, "報酬NN（11/03）": r.get("_nn"),
                    "v17のルール報酬": round(RR.evaluate(dict(q)), 3), "速度": round(_f(q, "current_speed"), 2),
                    "v_std": round(_f(q, "v_std"), 2), "通算の遅れ[s]": round(_f(q, "total_delay"), 1),
                    "今惰行したときの遅れ[s]": (round(RR.projected_coast_delay(q), 1) if q.get("mode") == "delay_recovery" else ""),
                    "天井[km/h]": round(RR.recovery_ceiling(q), 1), "required_speed": round(_f(q, "required_speed"), 1),
                    "駅まで[m]": round(_f(q, "dist_to_next_station"), 1), "区間": int(_f(q, "section"))})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="報酬NN の穴（遅延回復の局面・帯の中の脚・速すぎほか）を埋める評価用CSVを作る（プロンプトは v17 のまま）")
    ap.add_argument("--states01", type=int, default=105, help="01 遅延回復の局面の状態の数（1状態あたり3行まで）")
    ap.add_argument("--states02", type=int, default=95, help="02 帯の中の脚の状態の数")
    ap.add_argument("--states03", type=int, default=75, help="03 速すぎと減速しすぎほかの状態の数")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=DQN_CYCLES)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--reuse-candidates", action="store_true")
    a = ap.parse_args()
    want_n = {"01": a.states01, "02": a.states02, "03": a.states03}
    cand_path = os.path.join("coverage_ymulti", "candidates_v17b.pkl")
    saved = joblib.load(cand_path) if a.reuse_candidates and os.path.exists(cand_path) else None
    if isinstance(saved, dict) and "jobs" in saved:
        jobs, cands = saved["jobs"], saved["cands"]
        print(f"前回集めた候補を使います: {len(cands):,} 状態（{saved.get('made', '')} に集めたもの）")
    else:
        jobs, cands = build_jobs(a.dqn_run, a.dqn_cycles), None
    dq = sorted({j[2] for j in jobs if j[0] == "dqn"})
    print(f"シナリオ {len(scenarios())} 本 × 走らせ方 {len(POLICIES)}・DQN の再生 {sum(j[0] == 'dqn' for j in jobs)} 本"
          f"（{os.path.basename(os.path.normpath(a.dqn_run))} の {dq}） / 並列 {a.workers}（GPU は使わない）", flush=True)
    t0 = time.time()
    if cands is None:
        cands, n, parts = [], 0, a.workers * 4
        for part in _pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 8 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態  {time.time() - t0:.0f} 秒", flush=True)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        joblib.dump({"jobs": jobs, "cands": cands, "made": time.strftime("%Y-%m-%d %H:%M")}, cand_path)
    if not cands:
        print("候補がありませんでした")
        return
    cd = pd.DataFrame(cands)
    # 候補を集めたあとで条件を締めた分（控えの候補にも当てる）: 規則の値が近いノッチどうしの入れ替わりは食い違いに数えない・
    # 通常運転の v_std 付近は +0〜2km/h だけ（x は報酬NN の特徴量の並び。v_std_deviation＝速度 − v_std）
    idx_dev = list(nn_predictor().state_cols).index("v_std_deviation")
    cd["flip"] = [flip_of(v) for v in cd["vals"]]
    dev = np.vstack(cd["x"].values)[:, idx_dev]
    ok = cd["flip"] | (cd["gap"] >= cd["file"].map(GAP_MIN))
    ok &= ~(cd["cat"].str.startswith("通常・v_std付近") & (dev <= 0.0))
    n0 = len(cd)
    cd = cd[ok].reset_index(drop=True)
    print(f"条件を締めて外した候補 {n0 - len(cd):,} 状態（残り {len(cd):,}）")
    X0 = np.vstack(cd["x"].values)
    _u, first = np.unique(np.round(X0, 5), axis=0, return_index=True)       # 特徴量が同じ状態は1つにまとめる
    keep = np.sort(first)
    cd, X0 = cd.iloc[keep].reset_index(drop=True), X0[keep]
    train = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
                       for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))], ignore_index=True)
    Xt = rf.build_state_matrix(train, nn_predictor().state_cols)[0]
    sc = StandardScaler().fit(np.vstack([Xt, X0]))
    Xs = sc.transform(X0)
    d_train = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xt)).kneighbors(Xs)[0][:, 0]
    cd["d_train"] = d_train
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 300)
    strat = {"01": lambda r: f"{r['cat']}|区間{r['sec']}|{r['src']}", "02": lambda r: f"{r['cat']}|区間{r['sec']}",
             "03": lambda r: f"{r['cat']}|区間{r['sec']}"}
    picks, tabs = {}, {}
    for fileno, fname in FILES.items():
        picks[fileno], tabs[fileno] = select(cd, Xs, d_train, fileno, strat[fileno], want_n[fileno])
        sub = cd[cd["file"] == fileno]
        print(f"\n[{fname}] 候補 {len(sub):,} 状態（DQN {int((sub.src == 'DQN').sum()):,}・決まった方策 {int((sub.src != 'DQN').sum()):,}）"
              f"・最も高いノッチが違う {sub.flip.mean() * 100 if len(sub) else 0:.0f}%・差の最大の平均 {sub.gap.mean() if len(sub) else 0:.2f}")
        if len(tabs[fileno]):
            print(tabs[fileno].to_string())
        print(f"  区分 {len(tabs[fileno])} 個・選ぶ状態 {int(tabs[fileno]['選ぶ'].sum()) if len(tabs[fileno]) else 0}")
    if a.plan:
        return

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    want = defaultdict(dict)
    for fileno in FILES:
        for i, s in picks[fileno]:
            want[int(cd.at[i, "ji"])][int(cd.at[i, "k"])] = (i, f"{fileno}|{s}", fileno)
    items = [(ji, jobs[ji], set(ks)) for ji, ks in sorted(want.items())]
    got = {}
    for part in _pool_map(_variants_chunk, items, a.workers, max(1, min(a.workers * 2, len(items)))):
        for ji, k, trial, pos in part:
            got[(ji, k)] = (trial, pos)
    states = {f: [] for f in FILES}
    miss = moved = 0
    for ji, ks in want.items():
        for k, (i, s, fileno) in ks.items():
            trial, pos = got.get((ji, k), (None, None))
            if not trial:
                miss += 1
                continue
            if abs(pos - float(cd.at[i, "pos"])) > 1e-6:
                moved += 1
                continue
            rs = rows_from(fileno, jobs[ji], k, trial, s, cd.at[i, "vals"])
            rep = next((r for r in rs if r["run_id"].endswith("__C")), rs[0])      # 並べ替えに使う代表（惰行の行）
            states[fileno].append((rep, rs))
    if miss or moved:
        print(f"作り直せなかった状態 {miss}・選んだ状態と位置が食い違った状態 {moved}（どちらも書かない）")
    total = 0
    for fileno, fname in FILES.items():
        st = G17.order_states(states[fileno]) if len(states[fileno]) > 2 else states[fileno]
        rows = [r for _s0, rs in st for r in rs]
        total += len(rows)
        print(f"[{fname}] {len(st)} 状態・{len(rows):,} 行", flush=True)
        if not rows:
            continue
        V8.write_rows(a.out_dir, fname, rows)
        reference_table(rows).to_csv(os.path.join(a.out_dir, "参考", f"状態の一覧_{fname}"), index=False, encoding="utf-8-sig")
        tabs[fileno].to_csv(os.path.join(a.out_dir, "参考", f"区分の表_{fname}"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: v for k, v in kw.items()}} for n, kw in scenarios()]).to_csv(
        os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"合計 {total:,} 行 → {a.out_dir}/")


if __name__ == "__main__":
    main()
