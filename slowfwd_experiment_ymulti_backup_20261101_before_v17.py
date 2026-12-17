# -*- coding: utf-8 -*-
"""
【試作・2026-10-30・利用者の依頼】先行の団子（先行が遅れて近くを遅く走る）で、どの走り方・どの情報を LLM に渡すとよいかを比べる実験。
設計メモ §10.68・§10.69。既存のモジュールは読むだけで、変えない（学習中の DQN のワーカーが読み直すため）。

  1) policies   走り方の比較（LLM を使わない）。先行の団子・先行ありのテスト・学習で出る団子・後続が遅れる間隔調整のシナリオを、
                標準運転／今の規則（ルール貪欲）／見込み（最大60秒・追加20秒）で速度を抑える／利用者の場合分け（B1〜B6）で走らせ、
                駅間停車・遅れ・力行エネルギー・ノッチの切り替え・5秒未満の相・乖離を比べる → slowfwd_experiment_ymulti/走り方の比較.csv
  2) make-rows  プロンプトの変種を比べる評価用の行（数十行）を作る → 評価用csv_Yamagata_slowfwd_試験/
  3) run        変種で評価する（evaluate_csv_with_llm_ymulti を変種のプロンプトで動かす。出力は 評価済ログ_Yamagata_slowfwd_試験_<変種>/。
                **学習データには入れない**）
  4) compare    変種ごとに、目標の走り方の操作と LLM が最も高く付けた操作の一致などを比べる

使い方:
    uv run python slowfwd_experiment_ymulti.py policies
    uv run python slowfwd_experiment_ymulti.py make-rows
    uv run python slowfwd_experiment_ymulti.py run --variant K0 --workers 1
    uv run python slowfwd_experiment_ymulti.py compare
"""
import os
import sys
import io
import json
import argparse
import contextlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # 学習中の DQN と GPU を取り合わない
import numpy as np
import pandas as pd

import config_ymulti as CFG
import required_speed_ymulti as rsm
import reward_features_ymulti as RF
import rule_reward_ymulti as RR
import standard_policy_ymulti as SP
import generate_standard_curve as GSC
import stop_forecast_ymulti as SF
from actions import Actions

C, P, B = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
NOTCH_JA = {P: "力行", C: "惰行", B: "制動"}
OUT_DIR = "slowfwd_experiment_ymulti"
STOP_MIN_S = 3.0              # 駅間停車として数える最短の秒（区間の発車直後の1歩は数えない）
MIN_HOLD_S = 5.0              # ノコギリ運転にしないための最短の相[s]

# 利用者の場合分け（2026-10-30）の値
U_TOP, U_LOW = 50.0, 30.0             # B1: 50km/h 程度まで加速し、30km/h 程度に落ちたら加速
U_CRAWL_TOP, U_CRAWL_LOW = 30.0, 20.0  # B4: 20〜30km/h でちんたら運転
U_RESCUE = 20.0                       # B6: 途中で止まりそうなら 20km/h 程度まで加速
U_BRAKE_LEAD_S = 5.0                  # B2: 制動曲線に当たる5秒前には惰行
U_DANGO_FWD_DELAY_S = 15.0            # 団子とみなす: 先行が自分のダイヤより これ以上遅れている（または標準運転だと先行に抑えられる見込み）


def make_env(stop_mode="rough", nn=False):
    from environment_ymulti import EnvironmentYMulti
    with contextlib.redirect_stdout(io.StringIO()):
        return EnvironmentYMulti(load_reward_predictor=nn, reward_mode="auto" if nn else "rule", stop_mode=stop_mode)


# =============================================================================
# シナリオ
# =============================================================================
def scenarios():
    """(名前, 種類, reset の引数)。"""
    out = []
    for d in (30, 45, 60):
        out.append((f"団子テスト_d{d}", "団子（テスト）",
                    {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": 90.0, "backward_delay": 0.0,
                     "forward_dwell": {1: float(d), 2: float(d)}}))
    for coast in CFG.F_COAST_SPEEDS_TEST:
        for hw in (120.0, 90.0, 60.0):
            if coast == 50 and hw == 90.0:
                continue
            for dl in CFG.F_SUDDEN_DELAY_TEST:
                out.append((f"先行{coast}_hw{int(hw)}_c{30 + int(dl)}", f"先行{coast}（テスト）",
                            {"f_train_csv": CFG.f_train_csv(coast, 30, 30 + int(dl)), "headway": hw}))
    for v1, v2 in CFG.F_SLOW_PATTERNS_TRAIN:
        for hw in (75.0, 100.0, 125.0):
            for d in (30, 45, 60):
                out.append((f"団子{v1}to{v2}_hw{int(hw)}_d{d}", "団子（学習）",
                            {"f_train_csv": CFG.f_train_slow_csv(v1, v2), "headway": hw, "backward_delay": 0.0,
                             "forward_dwell": {1: float(d), 2: float(d)}}))
    # 後続が遅れて間が空いている（前詰まり）: 利用者の B3 と v15 の前詰まりの目安が効く
    for d in (30, 60):
        for bd in (120.0, 240.0):
            out.append((f"団子テスト_d{d}_後続{int(bd)}", "団子＋後続遅れ",
                        {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": 90.0, "backward_delay": bd,
                         "forward_dwell": {1: float(d), 2: float(d)}}))
    for c in (30, 60):
        for bd in (120.0, 360.0):
            out.append((f"先行65_hw120_c{c}_後続{int(bd)}", "先行65＋後続遅れ",
                        {"f_train_csv": CFG.f_train_csv(65, 30, c), "headway": 120.0, "backward_delay": bd}))
    return out


# =============================================================================
# 走り方
# =============================================================================
def _std_dwell(env, st):
    """停車は標準（30秒で発車）。走り方の違いだけを比べるため、どの走り方も同じにする（ルール貪欲は別に「規則の停車」も試す）。"""
    st["braking"] = False
    st.pop("cap", None)
    st.pop("leg", None)
    return P if env.dwell_elapsed + CFG.DWELL_TIME_STEP >= CFG.STD_DWELL else B


def safe_action(env, st, a):
    """禁止された行動を置き換える。力行が禁止されたら惰行（それも禁止なら制動）。駅の停止窓で惰行まで禁止されたら止まるまで制動。"""
    f = env.forbidden_action
    if not f[a]:
        return a
    if a == P and not env.is_dwelling and not f[C]:
        return C
    a2 = B if not f[B] else [i for i in range(3) if not f[i]][0]
    if a2 == B and not env.is_dwelling and env._station_forbid()[1]:
        st["braking"] = True
    return a2


def standard(env, st):
    if env.is_dwelling:
        return _std_dwell(env, st)
    return SP.follow_action(env, st)


def rule_greedy_running(env, st):
    """走行中だけルール貪欲（今の規則 v15）。停車は標準。"""
    import check_reward_sanity_ymulti as S
    if env.is_dwelling:
        return _std_dwell(env, st)
    return S.rule_greedy(env, st)


def rule_greedy_full(env, st):
    """停車も含めてルール貪欲（今の規則 v15 の停車の判断も使う）。"""
    import check_reward_sanity_ymulti as S
    if env.is_dwelling:
        st["braking"] = False
    return S.rule_greedy(env, st)


def _blocking(env):
    """先行が自列車の次駅をまだ発車していないか。"""
    return env.fowerd_train is not None and env.forward_clear_remaining_time > 0.0


CAP_RELAX_KMH = 3.0       # 上限の履歴: 見込みが「止められない」に変わっても、先行が発車するまでは見直しごと（3秒）にこの速さでしか緩めない


def _sticky_cap(st, cap, blocking):
    """上限に履歴を持たせる（見込みの境目で上限が出たり消えたりして、力行と制動を行き来しないように）。"""
    if not blocking:
        st.pop("last_cap", None)
        return None
    last = st.get("last_cap")
    if cap is None and last is not None:
        cap = last + CAP_RELAX_KMH                     # 止められない見込みに変わった: 少しずつ緩める
        if cap >= 70.0:
            st.pop("last_cap", None)
            return None
    elif cap is not None and last is not None and cap > last + CAP_RELAX_KMH:
        cap = last + CAP_RELAX_KMH                     # 上限が上がるときも少しずつ
    if cap is not None:
        st["last_cap"] = cap
    return cap


def cap_policy(how, width=5.0):
    """見込み（how）で標準運転だと駅間で止められるなら、止まらない最大の速度（cap）を上端にした幅 width の帯で走り
    （上端まで力行・下端まで惰行。各ノッチ5秒以上）、そうでなければ v_std に沿う。cap は3秒ごとに見直す。"""
    def pol(env, st):
        if env.is_dwelling:
            return _std_dwell(env, st)
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B
        k = st.get("k", 0)
        st["k"] = k + 1
        if k % 3 == 0:
            st["cap"] = _sticky_cap(st, SF.stop_free_cap(env, how) if _blocking(env) else None, _blocking(env))
        cap = st.get("cap")
        if cap is None:
            st["case"] = "v_std"
            return _follow_std(env, st)
        if cap <= UNAVOIDABLE_CAP:
            st["case"] = "避けられない"
            return _approach(env, st)
        st["case"] = "上限"
        top = max(cap, 10.0)
        if env.speed > top and k % 3 == 1:
            st["coast_ok"] = SF.coast_enough(env, how, cap)
        if env.speed > top + 1.0 and not st.get("coast_ok", True):
            st["leg"], st["leg_s"] = B, 1.0
            return B                                   # 惰行だけでは上限まで落とせず止められるときだけ制動で落とす
        return _band(env, st, max(top - width, 5.0), top)
    return pol


def _power_ok(env):
    """力行して5秒以内に駅の制動曲線に当たらないか（B2: 制動曲線に当たる5秒前には惰行）。"""
    arr = env.arrival_station["position"]
    bc = rsm.get_brake_curve(arr)
    x, v = env.position, env.speed
    if v < U_RESCUE and not _coast_reaches_limit(env):
        return True                                  # 低速で惰行では届かない（止まってしまう）なら力行してよい
    for _ in range(int(U_BRAKE_LEAD_S)):
        v2 = v + rsm.power_accel(x, v) * 1.0
        x += (v + v2) / 2.0 / 3600.0
        v = v2
        if v >= bc.speed_at(x):
            return False
    return True


def _band(env, st, low, top):
    """low まで落ちたら top まで力行・top に達したら惰行（各相は5秒以上。力行は制動曲線の5秒前まで）。"""
    leg = st.get("leg")
    held = st.get("leg_s", 0.0)
    v = env.speed
    want = leg
    if leg is None or leg == B:
        want = P if v < low else C
    elif leg == P and v >= top:
        want = C
    elif leg == C and v < low:
        want = P
    if want == P and not _power_ok(env):
        want = C
    if want != leg and leg in (P, C) and held < MIN_HOLD_S and not (leg == P and (v >= top + 3.0 or not _power_ok(env))):
        want = leg                                   # 5秒未満の相にしない（加速しすぎ・制動曲線のときだけ切り替える）
    if want != leg:
        st["leg"], st["leg_s"] = want, 0.0
    st["leg_s"] = st.get("leg_s", 0.0) + 1.0
    return want


def _follow_std(env, st):
    """B2: 標準運転曲線に沿う（制動曲線の5秒前には惰行）。"""
    tgt = max(env.v_std_table.v_std(env.section, env.position), SP.V_MIN_KMH)
    a = P if env.speed < tgt - SP.BAND_KMH else C
    if a == P and not _power_ok(env):
        a = C
    st["leg"], st["leg_s"] = a, (st.get("leg_s", 0.0) + 1.0 if st.get("leg") == a else 1.0)
    return a


def _front_congested(env):
    raw = env.last_raw_state or {}
    return ("後続列車なし" not in str(raw.get("backward_info", "後続列車なし"))
            and float(raw.get("headway_deviation") or 0.0) <= -CFG.SPACING_DEVIATION_S)


def _coast_reaches_limit(env):
    """惰行のまま停止限界（先行が止まっていればその70m手前・いなければ駅）まで届くか。"""
    arr = env.arrival_station["position"]
    tgt = arr
    fp = env.fowerd_train.position if env.fowerd_train is not None else None
    if fp is not None and fp < arr + 0.002:
        tgt = min(arr, fp - CFG.CBTC_HEAD_MARGIN_KM)
    x, v = env.position, env.speed
    for _ in range(900):
        if x >= tgt - 0.005:
            return True
        v2 = v + rsm.coast_accel(x, v) * 1.0
        if v2 <= 0.5:
            return False
        x += (v + v2) / 2.0 / 3600.0
        v = v2
    return True


def _approach(env, st):
    """B6: 惰行で停止限界へ近づく。惰行では届かず遅くなったら 20km/h 程度まで力行（各ノッチ5秒以上）。"""
    if st.get("leg") == P and env.speed < U_RESCUE:
        return _band(env, st, U_RESCUE - 1.0, U_RESCUE)
    if not _coast_reaches_limit(env) and env.speed < U_RESCUE - 2.0:
        return _band(env, st, U_RESCUE - 1.0, U_RESCUE)
    st["leg"], st["leg_s"] = C, (st.get("leg_s", 0.0) + 1.0 if st.get("leg") == C else 1.0)
    return C


UNAVOIDABLE_CAP = 5.5     # stop_free_cap がこれ以下＝どの速度でも止められる（避けられない）


def user_policy(trigger="遅れか見込み"):
    """利用者の場合分け（2026-10-30）。団子とみなす条件 trigger: "遅れか見込み"（先行が15秒以上遅れているか、所定の見込みで標準運転が先行に抑えられる）。"""
    def pol(env, st):
        if env.is_dwelling:
            return _std_dwell(env, st)
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B
        blocking = _blocking(env)
        if not blocking:
            st["case"] = "B3" if _front_congested(env) and st.get("dango") else "B2"
            if st["case"] == "B3":
                return _band(env, st, U_LOW, U_TOP)
            st["dango"] = False
            return _follow_std(env, st)
        k = st.get("k", 0)
        st["k"] = k + 1
        if not st.get("dango") and k % 3 == 0:
            late = getattr(env, "forward_train_delay", 0.0) >= U_DANGO_FWD_DELAY_S
            held = SF.forecast(env, "所定")["抑え秒"] > 0.0
            st["dango"] = held or (late and trigger == "遅れか見込み")
        if not st.get("dango"):
            st["case"] = "B2"
            return _follow_std(env, st)
        el = env.forward_dwell_elapsed
        over = el - CFG.STD_DWELL
        if el <= 0.0 or over <= 0.0:
            st["case"] = "B1"                      # 先行は次駅へ走っている／標準の停車の内: 50km/h 程度を保つ
            return _band(env, st, U_LOW, U_TOP)
        if over <= SF.USER_OVER_TRIGGER_S + SF.USER_EXTRA_S:
            # B4・B5: 追加20秒の見込みで、今の速度で止められるなら 20〜30km/h で這う。止められないなら 50km/h 程度を保つ（見込みの上限まで）
            if k % 3 == 0 or "ucap" not in st:
                st["ucap"] = SF.stop_free_cap(env, "追加20秒")
            cap = st.get("ucap")
            if cap is not None and env.speed > cap:
                st["case"] = "B4"
                return _band(env, st, U_CRAWL_LOW, U_CRAWL_TOP)
            st["case"] = "B5"
            return _band(env, st, min(U_LOW, (cap or U_TOP) - 5.0), min(U_TOP, cap or U_TOP))
        # B6: 追加20秒を超えて止まっている → 惰行で停止限界へ近づく。途中で止まりそうなら 20km/h 程度まで力行
        st["case"] = "B6"
        return _approach(env, st)
    return pol


def hybrid_policy(how="最大"):
    """組み合わせ案: 利用者の帯（50km/h 程度まで加速・30km/h 程度で再力行・各ノッチ5秒以上・制動曲線の5秒前に惰行）を、
    見込み（how。既定は先行の停車が60秒まで延びる）で標準運転だと駅間で止められるときだけ使い、帯の上端を止まらない速度の上限で抑える。
    止められない見込みなら v_std に沿う（先行が発車したあと前詰まりなら帯で惰行を続ける＝B3）。"""
    def pol(env, st):
        if env.is_dwelling:
            return _std_dwell(env, st)
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B
        if not _blocking(env):
            if st.get("dango") and _front_congested(env):
                st["case"] = "B3"
                return _band(env, st, U_LOW, U_TOP)
            st["dango"] = False
            st["case"] = "B2"
            return _follow_std(env, st)
        k = st.get("k", 0)
        st["k"] = k + 1
        if k % 3 == 0:
            st["cap"] = _sticky_cap(st, SF.stop_free_cap(env, how), True)
        cap = st.get("cap")
        if cap is None:
            st["case"] = "B2"
            return _follow_std(env, st)
        st["dango"] = True
        if cap <= UNAVOIDABLE_CAP:
            st["case"] = "避けられない"
            return _approach(env, st)
        top = min(U_TOP, max(cap, 10.0))
        low = max(min(U_LOW, top - 5.0), 5.0)
        if env.speed > cap and k % 3 == 1:
            st["coast_ok"] = SF.coast_enough(env, how, cap)
        if env.speed > cap + 1.0 and not st.get("coast_ok", True):
            st["leg"], st["leg_s"] = B, 1.0
            return B                                   # 惰行だけでは上限まで落とせず止められるときだけ制動で落とす
        st["case"] = "帯（上限" + ("50" if top >= U_TOP else "見込み") + "）"
        return _band(env, st, low, top)
    return pol


POLICIES = {
    "標準運転": standard,
    "今の規則（走行のみ）": rule_greedy_running,
    "今の規則（停車も）": rule_greedy_full,
    "見込み・最大60秒で抑える": cap_policy("最大"),
    "見込み・追加20秒で抑える": cap_policy("追加20秒"),
    "利用者の場合分け": user_policy("遅れか見込み"),
    "利用者の場合分け（見込みで判定）": user_policy("見込み"),
    "組み合わせ（利用者の帯＋最大60秒の上限）": hybrid_policy("最大"),
}


# =============================================================================
# 1) 走り方の比較
# =============================================================================
def run_episode(env, kw, policy, record=False):
    env.reset(**kw)
    st = {"braking": False}
    rows = []
    steps = 0
    prev_v = 0.0
    while True:
        a = safe_action(env, st, policy(env, st))
        dt = CFG.DWELL_TIME_STEP if env.is_dwelling else env.time_step
        sec = env.section
        dwelling_before = env.is_dwelling
        _, _, done = env.step(a)
        raw = env.last_raw_state
        rows.append({"t": env.t, "区間": sec, "停車中": int(dwelling_before), "ノッチ": a, "速度": env.speed, "前の速度": prev_v,
                     "駅まで": raw.get("dist_to_next_station"), "乖離": raw.get("headway_deviation"),
                     "後続あり": "後続列車なし" not in str(raw.get("backward_info", "")), "dt": dt,
                     "場合": st.get("case", "")})
        prev_v = env.speed
        steps += 1
        if done or steps > 20000:
            break
    d = pd.DataFrame(rows)
    return d, bool(env.failed), getattr(env, "fail_reason", "")


def metrics(d, failed):
    mv = d[d["停車中"] == 0].copy()
    out = {"失敗": failed}
    stop_total, stop_sections = 0.0, 0
    for k, g in mv.groupby("区間"):
        t0 = g["t"].iloc[0]
        s = g[(g["速度"] <= 0.5) & (g["駅まで"] > 20.0) & (g["t"] > t0 + 3)]["dt"].sum()
        if s >= STOP_MIN_S:
            stop_total += s
            stop_sections += 1
    out["駅間停車秒"] = stop_total
    out["止まった区間"] = stop_sections
    out["蚕桑着の遅れ"] = d["t"].iloc[-1] - (CFG.RUNNING_TIMES[0] + CFG.STD_DWELL + CFG.RUNNING_TIMES[1]) if not failed else np.nan
    e = 0.0
    for _, r in mv[mv["ノッチ"] == P].iterrows():
        e += 0.5 * (GSC_power(r["前の速度"]) + GSC_power(r["速度"])) * r["dt"] / 3.6e6
    out["力行kWh"] = e
    # ノッチの相（走行中）。団子の扱い（v_std に沿う B2 以外）の部分の相も別に数える
    notches, cases = mv["ノッチ"].tolist(), mv["場合"].tolist()
    phases, cur, n, c0 = [], None, 0, ""
    for a, c in zip(notches, cases):
        if a == cur:
            n += 1
        else:
            if cur is not None:
                phases.append((cur, n, c0))
            cur, n, c0 = a, 1, c
    phases.append((cur, n, c0))
    out["切り替え"] = max(len(phases) - 1, 0)
    out["5秒未満の相"] = sum(1 for a, n, c in phases[1:-1] if n < MIN_HOLD_S and a != B)
    out["5秒未満の相（団子の扱い）"] = sum(1 for a, n, c in phases[1:-1]
                                    if n < MIN_HOLD_S and a != B and c not in ("", "B2", "v_std"))
    bk = mv[mv["後続あり"]]
    out["乖離の平均絶対"] = float(bk["乖離"].abs().mean()) if len(bk) else np.nan
    return out


def GSC_power(v_kmh):
    return GSC.tractive_force(v_kmh) * GSC.TRAIN_WEIGHT * GSC.GRAVITY * (v_kmh / 3.6)


_WENV = None


def _winit(stop_mode):
    global _WENV
    _WENV = make_env(stop_mode)


def _one_scenario(args):
    """1シナリオをすべての走り方で走らせる（並列のワーカーで呼ぶ）。"""
    sname, grp, kw, names = args
    rows, line = [], []
    for pname in names:
        d, failed, why = run_episode(_WENV, kw, POLICIES[pname])
        m = metrics(d, failed)
        cases = d["場合"].value_counts().to_dict() if pname.startswith(("利用者", "組み合わせ", "見込み")) else {}
        rows.append({"シナリオ": sname, "種類": grp, "走り方": pname, **m, "失敗の理由": why,
                     "場合の歩": json.dumps(cases, ensure_ascii=False)})
        line.append(f"{pname} 停{m['駅間停車秒']:.0f}・遅{m['蚕桑着の遅れ']:.0f}")
    return rows, sname + " " + " | ".join(line)


def cmd_policies(a):
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(OUT_DIR, exist_ok=True)
    names = a.only or list(POLICIES)
    tasks = [(sn, g, kw, names) for sn, g, kw in scenarios()]
    order = {t[0]: i for i, t in enumerate(tasks)}
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_winit, initargs=(a.stop_mode,)) as ex:
        for rs, line in ex.map(_one_scenario, tasks):
            rows += rs
            print(line, flush=True)
    r = pd.DataFrame(rows)
    r["_o"] = r["シナリオ"].map(order)
    r = r.sort_values(["_o"], kind="stable").drop(columns="_o")
    path = os.path.join(OUT_DIR, "走り方の比較.csv")
    r.to_csv(path, index=False, encoding="utf-8-sig")
    show_policy_summary(r)
    print(f"\n→ {path}")


def show_policy_summary(r):
    pd.set_option("display.width", 250)
    g = r.groupby(["種類", "走り方"], sort=False).agg(
        シナリオ=("シナリオ", "size"), 駅間停車_合計秒=("駅間停車秒", "sum"),
        止まったシナリオ=("駅間停車秒", lambda s: int((s > 0).sum())), 遅れ_平均=("蚕桑着の遅れ", "mean"),
        力行kWh_平均=("力行kWh", "mean"), 切り替え_平均=("切り替え", "mean"), 短い相_平均=("5秒未満の相", "mean"),
        短い相_団子=("5秒未満の相（団子の扱い）", "mean"), 乖離_平均絶対=("乖離の平均絶対", "mean"), 失敗=("失敗", "sum"))
    print(g.round(2).to_string())
    t = r.groupby("走り方", sort=False).agg(
        駅間停車_合計秒=("駅間停車秒", "sum"), 止まったシナリオ=("駅間停車秒", lambda s: int((s > 0).sum())),
        遅れ_平均=("蚕桑着の遅れ", "mean"), 力行kWh_平均=("力行kWh", "mean"), 切り替え_平均=("切り替え", "mean"),
        短い相_平均=("5秒未満の相", "mean"), 短い相_団子=("5秒未満の相（団子の扱い）", "mean"), 失敗=("失敗", "sum"))
    print("\n【全シナリオ】"); print(t.round(2).to_string())


# =============================================================================
# 2) 評価用の行（プロンプトの変種を比べる。数十行）
# =============================================================================
ROW_DIR = "評価用csv_Yamagata_slowfwd_試験"
ROW_FILE = "01_団子の試験.csv"
ROW_SCENARIOS = ["団子テスト_d30", "団子テスト_d45", "団子テスト_d60", "団子45to35_hw75_d60", "団子50to40_hw100_d60",
                 "団子55to40_hw75_d45", "団子50to35_hw100_d45", "先行50_hw60_c60", "団子テスト_d60_後続240", "先行65_hw120_c60_後続360"]
ROW_POLICIES = ["標準運転", "組み合わせ（利用者の帯＋最大60秒の上限）", "利用者の場合分け（見込みで判定）", "今の規則（走行のみ）"]
# 局面ごとに選ぶ状態の数（合計16状態・約45行）
# 停止限界に近づく局面（先行が標準停車を超えて止まっている・避けられない）は駅の手前400m 以内（減速フェーズ）で起き、今のプロンプトの
# 先行の停車延長の規則（v11 の這う規則）が受け持つので、この比較には入れない（利用者の B4〜B6 の効き目は走り方の比較で見る）
ROW_QUOTA = {"止められる・上限超過": 4, "止められる・上限の帯": 4, "止められる・上限より遅い": 3,
             "止められない・v_stdより遅い": 3, "止められない・v_std付近": 1, "先行発車・前詰まり": 2}
X_COLS = ["x_notch_start_speed", "x_notch_start_ago", "x_fc_dep_nom", "x_fc_dep_max", "x_fc_dep_user",
          "x_fc_stop_nom", "x_fc_stop_max", "x_fc_stop_user", "x_fc_held_nom", "x_fc_cap_max", "x_fc_cap_user",
          "x_fc_arr_std", "x_fc_arr_cap_max", "x_fc_coast_ok_max", "x_coast_reach_limit", "x_dango", "x_dango_user"]
TAGS = {C: "C", P: "P", B: "B"}


def _fc_cols(env):
    """今の状態の見込み（x_ の列）。"""
    sm = SF.summary(env)
    nom, mx, us = sm["所定"], sm["最大"], sm["追加20秒"]
    out = {"x_fc_dep_nom": nom["発車まで"], "x_fc_dep_max": mx["発車まで"], "x_fc_dep_user": us["発車まで"],
           "x_fc_stop_nom": nom["停車秒"], "x_fc_stop_max": mx["停車秒"], "x_fc_stop_user": us["停車秒"],
           "x_fc_held_nom": nom["抑え秒"], "x_fc_cap_max": mx["上限"], "x_fc_cap_user": us["上限"],
           "x_fc_arr_std": nom["着"], "x_fc_arr_cap_max": mx.get("上限で着"),
           "x_fc_coast_ok_max": 1.0 if SF.coast_enough(env, "最大", mx["上限"]) else 0.0,
           "x_coast_reach_limit": 1.0 if _coast_reaches_limit(env) else 0.0}
    return out


def _category(env, raw, fc):
    if env.is_dwelling or env.speed <= 3.0:
        return None
    ph = str(raw.get("phase", ""))
    if not (ph.startswith("巡航") or ph.startswith("駅出発直後")):
        return None
    v, vs = env.speed, float(raw.get("v_std") or 0.0)
    if _blocking(env):
        el = env.forward_dwell_elapsed
        st_m, cap = fc["x_fc_stop_max"], fc["x_fc_cap_max"]
        if st_m <= 0.0:
            if v < vs - 3.0:
                return "止められない・v_stdより遅い"
            if abs(v - vs) <= 3.0:
                return "止められない・v_std付近"
            return None
        if cap is None or cap <= UNAVOIDABLE_CAP:
            return "避けられない"
        if el > CFG.STD_DWELL:
            return "先行が標準停車超過"
        if v > cap + 1.0:
            return "止められる・上限超過"
        if v >= cap - 5.0:
            return "止められる・上限の帯"
        return "止められる・上限より遅い"
    if _front_congested(env):
        return "先行発車・前詰まり"
    return None


def _walk(env, kw, policy, on_state, max_steps=20000):
    """policy で走らせ、走行中の各歩の判断の前に on_state(k, env, st, info) を呼ぶ。info はノッチの相・団子の旗。"""
    env.reset(**kw)
    st = {"braking": False}
    info = {"leg": None, "leg_start_v": 0.0, "leg_s": 0.0, "sec": env.section, "dango": False, "dango_user": False}
    k = 0
    while k < max_steps:
        if env.section != info["sec"]:
            info.update(sec=env.section, dango=False, dango_user=False)
        if not env.is_dwelling:
            on_state(k, env, st, info)
        a = safe_action(env, st, policy(env, st))
        v_before = env.speed
        _, _, done = env.step(a)
        if env.is_dwelling:
            info.update(leg=None, leg_s=0.0)
        elif a == info["leg"]:
            info["leg_s"] += env.time_step
        else:
            info.update(leg=a, leg_start_v=v_before, leg_s=env.time_step)
        k += 1
        if done:
            break


def _policy_actions(env, info):
    """この状態で各走り方が選ぶ操作（各走り方の内部の状態は、今の相と団子の旗から作り直す）。"""
    out = {}
    snap = env.snapshot()
    for pname in ("標準運転", "見込み・最大60秒で抑える", "組み合わせ（利用者の帯＋最大60秒の上限）", "利用者の場合分け（見込みで判定）",
                  "今の規則（走行のみ）"):
        env.restore(snap)
        st = {"braking": False, "leg": info["leg"], "leg_s": info["leg_s"], "k": 0, "dango": info["dango"],
              "last_g": info["leg"]}
        try:
            a = safe_action(env, st, POLICIES[pname](env, st))
        except Exception as e:                      # 走り方の作りの都合で求められないときは空欄
            a = None
        out[pname] = NOTCH_JA.get(a, "") if a is not None else ""
    env.restore(snap)
    return out


def _rollout_outcome(env, b, hold_s=5.0):
    """この状態から操作 b を hold_s 秒（禁止されたら置き換え）続け、そのあと組み合わせの走り方で次の駅まで走ったときの結果（実際の先行の動きで）。"""
    snap = env.snapshot()
    sec0 = env.section
    st = {"braking": False}
    stop = e = 0.0
    t0 = env.t
    pol = POLICIES["組み合わせ（利用者の帯＋最大60秒の上限）"]
    steps = 0
    while steps < 3000:
        if env.is_dwelling or env.section != sec0:
            break
        a = b if env.t - t0 < hold_s else pol(env, st)
        a = safe_action(env, st, a)
        v0 = env.speed
        dt = env.time_step
        _, _, done = env.step(a)
        if a == P:
            e += 0.5 * (GSC_power(v0) + GSC_power(env.speed)) * dt / 3.6e6
        if not env.is_dwelling and env.speed <= 0.5 and float((env.last_raw_state or {}).get("dist_to_next_station") or 0.0) > 20.0:
            stop += dt
        steps += 1
        if done:
            break
    out = {"停車": stop, "着": env.t - t0, "力行kWh": e, "失敗": bool(env.failed)}
    env.restore(snap)
    return out


def _probe_rows(env, info, tagbase, cat, fc_before):
    """この状態で許される各ノッチを1歩進めた行と、結果で見た良し悪し。"""
    snap = env.snapshot()
    forb = list(env.forbidden_action)
    rows, outcomes = [], {}
    for b in (C, P, B):
        if forb[b]:
            continue
        env.restore(snap)
        v_before = env.speed
        start_v = info["leg_start_v"] if (info["leg"] == b) else v_before
        env.step(b)
        raw = dict(env.last_raw_state)
        r = {k: raw.get(k) for k in RF.RAW_COLS}
        r["run_id"] = f"{tagbase}__{TAGS[b]}"
        r["cov_stratum"] = cat
        r["x_notch_start_speed"] = start_v
        r["x_notch_start_ago"] = float(raw.get("holding_time") or 0.0)
        r.update(_fc_cols(env))
        r["x_dango"] = 1.0 if (info["dango"] or (r["x_fc_cap_max"] is not None)) else 0.0
        r["x_dango_user"] = 1.0 if (info["dango_user"] or r["x_fc_held_nom"] > 0.0) else 0.0
        rows.append(r)
        env.restore(snap)
        outcomes[NOTCH_JA[b]] = _rollout_outcome(env, b)
    env.restore(snap)
    return rows, outcomes


def _write_rows(path, rows):
    import csv
    cols = list(RF.RAW_COLS) + ["cov_stratum"] + X_COLS
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            o = {c: ("" if r.get(c) is None else r.get(c, "")) for c in cols}
            for c in RF.LLM_OUTPUT_COLS:
                o[c] = ""
            for c, v in o.items():
                if isinstance(v, float):
                    o[c] = f"{v:.4f}"
            wr.writerow(o)


def cmd_make_rows(a):
    rng = np.random.default_rng(a.seed)
    env = make_env(a.stop_mode)
    scen = {n: kw for n, g, kw in scenarios()}
    cands = []                                   # (局面, シナリオ, 走り方, k, 速度, v_std, 上限)
    cache = os.path.join(a.out_dir, "参考", "候補.pkl")
    if a.reuse_candidates and os.path.exists(cache):
        cands = pd.read_pickle(cache).values.tolist()
    for sn in ([] if cands else ROW_SCENARIOS):
        for pname in ROW_POLICIES:
            def on_state(k, env, st, info, sn=sn, pname=pname):
                if k % 2:
                    return
                raw = env.last_raw_state or {}
                fc = _fc_cols(env)
                if fc["x_fc_cap_max"] is not None:
                    info["dango"] = True
                if fc["x_fc_held_nom"] > 0.0:
                    info["dango_user"] = True
                cat = _category(env, raw, fc)
                if cat and (cat != "先行発車・前詰まり" or info["dango"]):
                    cands.append((cat, sn, pname, k, env.speed, float(raw.get("v_std") or 0.0), fc["x_fc_cap_max"]))
            _walk(env, scen[sn], POLICIES[pname], on_state)
        print(f"  {sn}: 候補 {len(cands)}", flush=True)
    cd = pd.DataFrame(cands, columns=["局面", "シナリオ", "走り方", "k", "速度", "v_std", "上限"])
    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    cd.to_pickle(cache)
    print(cd.groupby("局面").size().to_string())
    # 局面ごとに、シナリオと走り方が散らばるように選ぶ（同じ走行から2つ選ばない・速度が離れたものを優先）
    picks = []
    for cat, q in ROW_QUOTA.items():
        sub = cd[cd["局面"] == cat].sample(frac=1.0, random_state=int(rng.integers(1e9)))
        chosen = []
        for _, r in sub.iterrows():
            # 同じ走行からは、時刻が20秒以上・速度が5km/h 以上離れているときだけ選ぶ。同じシナリオで速度が3km/h 以内のものは選ばない
            if any(r["シナリオ"] == c["シナリオ"] and (abs(r["速度"] - c["速度"]) < 3.0
                   or (r["走り方"] == c["走り方"] and (abs(r["k"] - c["k"]) < 20 or abs(r["速度"] - c["速度"]) < 5.0)))
                   for c in chosen):
                continue
            chosen.append(r)
            if len(chosen) >= q:
                break
        picks += chosen
        print(f"  {cat}: 候補 {len(sub)} → {len(chosen)} 状態")
    # 選んだ状態を作り直して、各ノッチを1歩進めた行と結果を作る
    rows, ref = [], []
    for i, r in enumerate(picks):
        target_k = int(r["k"])
        holder = {}

        def on_state(k, env, st, info, target_k=target_k):
            if k == target_k:
                holder["snap"] = env.snapshot()
                holder["info"] = dict(info)
                raise StopIteration
        try:
            _walk(env, scen[r["シナリオ"]], POLICIES[r["走り方"]], on_state)
        except StopIteration:
            pass
        if "snap" not in holder:
            print(f"  [作り直せない] {r['シナリオ']} {r['走り方']} k={target_k}")
            continue
        env.restore(holder["snap"])
        info = holder["info"]
        raw0 = dict(env.last_raw_state or {})
        fc0 = _fc_cols(env)
        acts = _policy_actions(env, info)
        env.restore(holder["snap"])
        tag = f"sf{i:02d}__{r['シナリオ']}__{['std', 'hyb', 'user', 'rule'][ROW_POLICIES.index(r['走り方'])]}__k{target_k}"
        rs, outc = _probe_rows(env, info, tag, r["局面"], fc0)
        rows += rs
        best = min(outc.items(), key=lambda kv: (kv[1]["失敗"], kv[1]["停車"] >= STOP_MIN_S, round(kv[1]["停車"]), kv[1]["着"], kv[1]["力行kWh"]))[0]
        ref.append({"状態": tag, "局面": r["局面"], "シナリオ": r["シナリオ"], "走らせ方": r["走り方"], "区間": int(raw0.get("section", 0)),
                    "駅まで[m]": round(float(raw0.get("dist_to_next_station") or 0), 0), "速度": round(env.speed, 1),
                    "v_std": round(float(raw0.get("v_std") or 0), 1), "モード": raw0.get("mode"),
                    "今の相": NOTCH_JA.get(info["leg"], ""), "相の秒": info["leg_s"], "相を始めた速度": round(info["leg_start_v"], 1),
                    "先行": raw0.get("forward_info"), "先行の停車経過": round(env.forward_dwell_elapsed, 0),
                    "所定の見込み 停車": fc0["x_fc_stop_nom"], "最大の見込み 停車": fc0["x_fc_stop_max"], "最大の上限": fc0["x_fc_cap_max"],
                    "追加20秒の見込み 停車": fc0["x_fc_stop_user"], "追加20秒の上限": fc0["x_fc_cap_user"],
                    "現示回避速度": raw0.get("signal_free_speed"),
                    **{f"操作:{k}": v for k, v in acts.items()},
                    **{f"結果:{n}": f"停{o['停車']:.0f}・着{o['着']:.0f}・{o['力行kWh']:.3f}kWh" + ("・失敗" if o["失敗"] else "") for n, o in outc.items()},
                    "結果で最良": best})
        print(f"  {tag}: {len(rs)} 行・結果で最良 {best}・組み合わせ {acts.get('組み合わせ（利用者の帯＋最大60秒の上限）')}", flush=True)
    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    _write_rows(os.path.join(a.out_dir, ROW_FILE), rows)
    pd.DataFrame(ref).to_csv(os.path.join(a.out_dir, "参考", "状態の一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"→ {os.path.join(a.out_dir, ROW_FILE)}  {len(picks)} 状態・{len(rows)} 行")


ROW_DIR2 = "評価用csv_Yamagata_slowfwd_試験2"
ROW_FILE2 = "01_先行発車後の駅接近.csv"
# 局面（乖離の帯 × 駅までの距離）ごとに選ぶ状態の数
ROW_QUOTA2 = {("−45秒以下", "600m以内"): 2, ("−45〜−20秒", "600m以内"): 3, ("−20〜0秒", "600m以内"): 3,
              ("0〜45秒", "600m以内"): 2, ("45秒以上", "600m以内"): 1,
              ("−45〜−20秒", "600〜900m"): 1, ("−20〜0秒", "600〜900m"): 1}
ROW2_SLOWER_KMH = 3.0      # v_std よりこれだけ遅い状態だけ（加速するか惰行するかを本当に迷う局面）


def _dev_bin(dev):
    return ("−45秒以下" if dev <= -45 else "−45〜−20秒" if dev < -20 else "−20〜0秒" if dev < 0 else "0〜45秒" if dev < 45 else "45秒以上")


def cmd_make_rows_approach(a):
    """先行が次駅を発車したあと、後続がいて駅に近づく状態（30〜40km/h 前後）の評価用の行（D3a と D4 を比べる）。"""
    rng = np.random.default_rng(a.seed)
    env = make_env(a.stop_mode)
    scen = {n: kw for n, g, kw in spacing_scenarios()}
    import check_reward_sanity_ymulti as S

    def slow8(env, st):
        if env.is_dwelling:
            return rule_dwell(env, st)
        return SP.follow_action(env, st, -8.0)
    pols = {"採用案": adopted_with_front_band(CFG.SPACING_FRONT_TOP_KMH), "組み合わせ": hybrid_policy("最大"),
            "見込み60": cap_policy("最大"), "今の規則": rule_greedy_full, "v_std−8": slow8}
    cands = []
    for sn in scen:
        for pname, pol in pols.items():
            def on_state(k, env, st, info, sn=sn, pname=pname):
                raw = env.last_raw_state or {}
                if env.is_dwelling or not str(raw.get("phase", "")).startswith("巡航"):
                    return
                if str(raw.get("forward_departed_next") or "") != "発車済み" or "後続列車なし" in str(raw.get("backward_info", "後続列車なし")):
                    return
                dist, v = float(raw.get("dist_to_next_station") or 0.0), env.speed
                if not (380.0 <= dist <= 900.0 and 28.0 <= v <= 42.0 and v <= float(raw.get("v_std") or 0.0) - ROW2_SLOWER_KMH):
                    return
                dev = float(raw.get("headway_deviation") or 0.0)
                cands.append((_dev_bin(dev), "600m以内" if dist <= 600.0 else "600〜900m", sn, pname, k, v, dist, dev))
            _walk(env, scen[sn], pol, on_state)
    cd = pd.DataFrame(cands, columns=["乖離", "距離", "シナリオ", "走り方", "k", "速度", "駅まで", "乖離の値"])
    print(cd.groupby(["乖離", "距離"]).size().to_string())
    picks = []
    for key, q in ROW_QUOTA2.items():
        sub = cd[(cd["乖離"] == key[0]) & (cd["距離"] == key[1])].sample(frac=1.0, random_state=int(rng.integers(1e9)))
        chosen = []
        for _, r in sub.iterrows():
            if any(r["シナリオ"] == c["シナリオ"] for c in chosen) or any(abs(r["速度"] - c["速度"]) < 1.5 and abs(r["乖離の値"] - c["乖離の値"]) < 5 for c in chosen):
                continue
            chosen.append(r)
            if len(chosen) >= q:
                break
        picks += chosen
        print(f"  {key}: 候補 {len(sub)} → {len(chosen)} 状態")
    rows, ref = [], []
    for i, r in enumerate(picks):
        holder = {}

        def on_state(k, env, st, info, target_k=int(r["k"])):
            if k == target_k:
                holder["snap"] = env.snapshot()
                holder["info"] = dict(info)
                raise StopIteration
        try:
            _walk(env, scen[r["シナリオ"]], pols[r["走り方"]], on_state)
        except StopIteration:
            pass
        if "snap" not in holder:
            continue
        env.restore(holder["snap"])
        raw0 = dict(env.last_raw_state or {})
        fc0 = _fc_cols(env)
        tag = f"ap{i:02d}__{r['シナリオ']}__{ {'採用案': 'adp', '組み合わせ': 'hyb', '見込み60': 'cap', '今の規則': 'rule', 'v_std−8': 'slow'}[r['走り方']] }__k{int(r['k'])}"
        rs, outc = _probe_rows(env, holder["info"], tag, f"{r['乖離']}|{r['距離']}", fc0)
        rows += rs
        ref.append({"状態": tag, "乖離の帯": r["乖離"], "距離": r["距離"], "シナリオ": r["シナリオ"], "走らせ方": r["走り方"],
                    "駅まで[m]": round(float(raw0.get("dist_to_next_station") or 0), 0), "速度": round(env.speed, 1),
                    "v_std": round(float(raw0.get("v_std") or 0), 1), "乖離": round(float(raw0.get("headway_deviation") or 0), 1),
                    "モード": raw0.get("mode"), "遅れ": round(float(raw0.get("total_delay") or 0), 1), "後続": raw0.get("backward_info"),
                    "惰行で届く": raw0.get("coast_reachable"),
                    **{f"結果:{n}": f"停{o['停車']:.0f}・着{o['着']:.0f}・{o['力行kWh']:.3f}kWh" for n, o in outc.items()}})
        print(f"  {tag}: {len(rs)} 行", flush=True)
    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    _write_rows(os.path.join(a.out_dir, ROW_FILE2), rows)
    pd.DataFrame(ref).to_csv(os.path.join(a.out_dir, "参考", "状態の一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"→ {os.path.join(a.out_dir, ROW_FILE2)}  {len(picks)} 状態・{len(rows)} 行")


# =============================================================================
# 3) 変種で評価する
# =============================================================================
def cmd_run(a):
    import evaluate_csv_with_llm_ymulti as ER
    import prompt_slowfwd_variants_ymulti as PSV
    import refresh_train_data_ymulti as RT
    out = a.out_dir or f"評価済ログ_Yamagata_slowfwd_試験_{a.variant}" + (f"_{a.tag}" if a.tag else "")
    sources = ({os.path.normpath(d) for d, _ in RT.SOURCES}
               | {os.path.normpath(os.path.join(RT.ARCHIVE_DIR, d)) for d, _ in RT.SOURCES})
    if os.path.normpath(out) in sources or os.path.normpath(out) == os.path.normpath(CFG.EVALUATED_DIR):
        print(f"[中止] 実験のラベルは学習データに混ぜないため、取り込み元（refresh_train_data_ymulti.SOURCES）には書けません: {out}")
        return
    ER.PY = PSV.get(a.variant)
    argv = ["evaluate_csv_with_llm_ymulti.py", "--in-dir", a.in_dir, "--out-dir", out, "--workers", str(a.workers), "--resume",
            "--progress-every", "5"]
    if a.verbose:
        argv.append("--verbose")
    if a.dry_run:
        argv.append("--dry-run")
    sys.argv = argv
    ER.main()


# =============================================================================
# 4) 比べる
# =============================================================================
TARGETS = ["結果で最良", "操作:組み合わせ（利用者の帯＋最大60秒の上限）", "操作:見込み・最大60秒で抑える",
           "操作:利用者の場合分け（見込みで判定）", "操作:標準運転", "操作:今の規則（走行のみ）"]


def _load_eval(variant, tag=""):
    d = f"評価済ログ_Yamagata_slowfwd_試験_{variant}" + (f"_{tag}" if tag else "")
    path = os.path.join(d, "llm_evaluated_dataset_ymulti.csv")
    if not os.path.exists(path):
        return None
    e = pd.read_csv(path, encoding="utf-8-sig")
    e = e[e["reward"].notna()].copy()
    e["状態"] = e["run_id"].astype(str).str.rsplit("__", n=1).str[0]
    e["ノッチ"] = e["run_id"].astype(str).str.rsplit("__", n=1).str[1].map({"C": "惰行", "P": "力行", "B": "制動"})
    return e


def cmd_compare(a):
    import prompt_slowfwd_variants_ymulti as PSV
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 200)
    ref = pd.read_csv(os.path.join(a.in_dir, "参考", "状態の一覧.csv"), encoding="utf-8-sig")
    rows_in = pd.read_csv(os.path.join(a.in_dir, ROW_FILE), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    rows_in["状態"] = rows_in["run_id"].astype(str).str.rsplit("__", n=1).str[0]
    rows_in["ノッチ"] = rows_in["run_id"].astype(str).str.rsplit("__", n=1).str[1].map({"C": "惰行", "P": "力行", "B": "制動"})
    n_rows = rows_in.groupby("状態").size()
    # 行は評価ランナーと同じ変換（row_to_features）を通してから規則に渡す（文字列のままだと is_dwelling="0.0000" が真になる）
    import evaluate_csv_with_llm_ymulti as ER
    feats = {rr["run_id"]: ER.row_to_features(rr.to_dict()) for _, rr in rows_in.iterrows()}
    # 目標の評価: 組み合わせ案の規則（変種 D の確定値）が当たる行はその値、当たらない行は今のルール報酬（v15 の下書き）
    # 変種の確定値にも、プロンプトどおりノコギリ運転の上限（Step9）を当てる（今のルール報酬 RR.evaluate は当て済み）
    def _rv(f, v):
        x = PSV.rule_value(f, v)
        return None if x is None else min(x, float(RR.sawtooth_cap(dict(f))))
    tv = []
    for _, rr in rows_in.iterrows():
        f = feats[rr["run_id"]]
        v = _rv(f, "D")
        tv.append(v if v is not None else float(RR.evaluate(dict(f))))
    rows_in["目標"] = tv
    tgt_piv = rows_in.pivot_table(index="状態", columns="ノッチ", values="目標", aggfunc="first")
    target_set = {s0: {n for n in r_.index if pd.notna(r_[n]) and r_[n] >= r_.max() - 0.05} for s0, r_ in tgt_piv.iterrows()}
    variants = a.variants or ["K0", "A", "B", "C", "D", "D2", "D3"]
    summ, per_cat, detail = [], [], []
    for v in variants:
        for tag in ([""] + (a.tags or [])):
            e = _load_eval(v, tag)
            if e is None or e.empty:
                continue
            name = v + (f"（{tag}）" if tag else "")
            piv = e.pivot_table(index="状態", columns="ノッチ", values="reward", aggfunc="first")
            done = [s0 for s0 in piv.index if piv.loc[s0].notna().sum() == n_rows.get(s0, 0)]
            piv = piv.loc[done]
            res = {"変種": name, "状態": len(piv), "行": int(e.shape[0])}
            def _top(lab):
                lab = lab.dropna()
                return {n for n in lab.index if lab[n] >= lab.max() - 1e-9}
            # LLM が最も高く付けたノッチ（同点なら全部）が、すべて目標の正解に入っているか（正解と不正解を同点にしたら外れ）
            hit_t = [float(_top(lab) <= target_set.get(s0, set())) for s0, lab in piv.iterrows()]
            res["目標と一致"] = round(np.mean(hit_t), 2) if hit_t else np.nan
            ee = e.merge(rows_in[["run_id", "目標"]], on="run_id", how="left")
            res["目標との差の平均"] = round(float((ee["reward"] - ee["目標"]).abs().mean()), 3)
            res["目標から0.25超"] = int(((ee["reward"] - ee["目標"]).abs() > 0.25).sum())
            for t in TARGETS:
                hit, margin = [], []
                for s0, lab in piv.iterrows():
                    r = ref[ref["状態"] == s0]
                    if r.empty or not isinstance(r.iloc[0][t], str) or not r.iloc[0][t]:
                        continue
                    tgt = r.iloc[0][t]
                    if tgt not in lab.index or pd.isna(lab[tgt]):
                        continue
                    top = lab.max()
                    hit.append(float(lab[tgt] >= top - 1e-9))
                    others = lab.drop(tgt).dropna()
                    if len(others):
                        margin.append(lab[tgt] - others.max())
                res[f"一致:{t.replace('操作:', '')}"] = round(np.mean(hit), 2) if hit else np.nan
                if t in ("結果で最良", "操作:組み合わせ（利用者の帯＋最大60秒の上限）"):
                    res[f"差:{t.replace('操作:', '')}"] = round(np.mean(margin), 3) if margin else np.nan
            # 変種の規則（確定値）に従ったか
            if v in ("B", "C", "D", "D2", "D3"):
                diffs = []
                for _, rr in e.iterrows():
                    if rr["run_id"] not in feats:
                        continue
                    rv = _rv(feats[rr["run_id"]], v)
                    if rv is not None:
                        diffs.append(abs(float(rr["reward"]) - rv))
                res["確定値に当たる行"] = len(diffs)
                res["確定値との差の平均"] = round(np.mean(diffs), 3) if diffs else np.nan
                res["確定値から0.25超"] = int(np.sum(np.array(diffs) > 0.25)) if diffs else 0
            summ.append(res)
            # 局面ごと（結果で最良・組み合わせとの一致）
            for s0, lab in piv.iterrows():
                r = ref[ref["状態"] == s0]
                if r.empty:
                    continue
                r = r.iloc[0]
                top_n = lab.idxmax()
                tops = {n for n in lab.dropna().index if lab[n] >= lab.max() - 1e-9}
                per_cat.append({"変種": name, "局面": r["局面"], "状態": s0,
                                "LLMの最良": "・".join(sorted(tops)), "目標": "・".join(sorted(target_set.get(s0, set()))),
                                "目標と一致": int(tops <= target_set.get(s0, set())),
                                "結果で最良": r["結果で最良"], "組み合わせ": r["操作:組み合わせ（利用者の帯＋最大60秒の上限）"],
                                "ラベル": " ".join(f"{n}{lab[n]:.2f}" for n in ("力行", "惰行", "制動") if n in lab.index and pd.notna(lab[n]))})
            for _, rr in e.iterrows():
                detail.append({"変種": name, "run_id": rr["run_id"], "局面": rr.get("cov_stratum"), "ノッチ": rr["ノッチ"],
                               "mode": rr.get("mode"), "reward": rr["reward"], "理由": str(rr.get("reason", ""))[:300]})
    if not summ:
        print("評価済みの出力がまだありません")
        return
    S_ = pd.DataFrame(summ)
    print("【変種ごとの一致（LLM が最も高く付けたノッチが目標と同じ割合）と、目標のノッチ − ほかの最大】")
    print(S_.to_string(index=False))
    P_ = pd.DataFrame(per_cat)
    P_["結果と一致"] = (P_["LLMの最良"] == P_["結果で最良"]).astype(int)
    P_["組み合わせと一致"] = (P_["LLMの最良"] == P_["組み合わせ"]).astype(int)       # 同点なら外れ
    print("\n【局面ごとの一致（目標の評価で最も高いノッチ）】")
    print(P_.pivot_table(index="局面", columns="変種", values="目標と一致", aggfunc="mean").round(2).to_string())
    print("\n【局面ごとの一致（結果で最良／組み合わせの操作）】")
    print(P_.pivot_table(index="局面", columns="変種", values="結果と一致", aggfunc="mean").round(2).to_string())
    print(P_.pivot_table(index="局面", columns="変種", values="組み合わせと一致", aggfunc="mean").round(2).to_string())
    os.makedirs(OUT_DIR, exist_ok=True)
    S_.to_csv(os.path.join(OUT_DIR, "変種の比較_まとめ.csv"), index=False, encoding="utf-8-sig")
    P_.to_csv(os.path.join(OUT_DIR, "変種の比較_状態ごと.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(detail).to_csv(os.path.join(OUT_DIR, "変種の比較_行ごと.csv"), index=False, encoding="utf-8-sig")
    print(f"\n→ {OUT_DIR}/変種の比較_*.csv")


# =============================================================================
# 5) 先行が発車したあとの加速と後続列車（2026-10-30・利用者の問い）
# =============================================================================
# 先行が次駅を発車したあと、加速して駅で待つ（間隔を均すため）か、加速せず惰行で駅に入るか。駅での停車は今の規則
# （rule_reward_ymulti.evaluate_hold_at_station の状況①: 乖離が −SPACING_HOLD_DEVIATION_S〔60秒〕を超えるまで待つ）でそろえる。
SP_HOLD = CFG.SPACING_HOLD_DEVIATION_S
SP_COAST_RESCUE = U_RESCUE               # 惰行で駅に入るとき、届かずに遅くなったら 20km/h 程度まで力行


def spacing_scenarios():
    out = []
    for bd in (0.0, 60.0, 120.0, 180.0, 240.0, 360.0):
        out.append((f"先行65_hw120_c30_後続{int(bd)}", "先行65・定時", {"f_train_csv": CFG.f_train_csv(65, 30, 30), "headway": 120.0, "backward_delay": bd}))
    for bd in (0.0, 60.0, 120.0, 240.0):
        out.append((f"先行65_hw90_c45_後続{int(bd)}", "先行65・30秒遅れ", {"f_train_csv": CFG.f_train_csv(65, 30, 45), "headway": 90.0, "backward_delay": bd}))
    for d in (30, 45, 60):
        for bd in (0.0, 60.0, 120.0, 240.0):
            out.append((f"団子_d{d}_後続{int(bd)}", "団子",
                        {"f_train_csv": CFG.f_train_slow_csv(50, 40), "headway": 90.0, "backward_delay": bd,
                         "forward_dwell": {1: float(d), 2: float(d)}}))
    for bd in (0.0, 120.0, 240.0):
        out.append((f"先行50_hw120_c45_後続{int(bd)}", "先行50", {"f_train_csv": CFG.f_train_csv(50, 30, 45), "headway": 120.0, "backward_delay": bd}))
    return out


def rule_dwell(env, st):
    """駅停車の判断（今の規則の状況①まで）: 最低停車・指令の待ち・状況③・早着・前詰まり（乖離 −60秒以下）なら待つ。"""
    st["braking"] = False
    st.pop("cap", None)
    st.pop("leg", None)
    st.pop("plan", None)
    raw = env.last_raw_state or {}
    if env.dwell_elapsed + CFG.DWELL_TIME_STEP < CFG.DWELL_MIN:
        return B
    if RR.dispatch_hold_waiting(raw):
        return B
    if float(raw.get("forward_clear_remaining_time") or 0.0) > float(raw.get("time_to_stop_limit") or 0.0):
        return B
    if RF.before_sched_dep(raw):
        return B
    has_b = "後続列車なし" not in str(raw.get("backward_info", "後続列車なし"))
    if has_b and float(raw.get("headway_deviation") or 0.0) <= -SP_HOLD:
        return B
    return P


def _coast_in(env, st):
    """加速せず惰行で駅に入る（惰行では届かず 20km/h 未満なら 20km/h 程度まで力行。各ノッチ5秒以上）。"""
    if st.get("leg") == P and env.speed < SP_COAST_RESCUE:
        return _band(env, st, SP_COAST_RESCUE - 1.0, SP_COAST_RESCUE)
    if not _coast_reaches_limit(env) and env.speed < SP_COAST_RESCUE - 2.0:
        return _band(env, st, SP_COAST_RESCUE - 1.0, SP_COAST_RESCUE)
    st["leg"], st["leg_s"] = C, (st.get("leg_s", 0.0) + 1.0 if st.get("leg") == C else 1.0)
    return C


def _depart_time_after(env, run_plan, max_steps=900):
    """今の状態から run_plan で次駅まで走り、駅では rule_dwell で待ったときに次駅を発車する時刻（読み終えたら元に戻す）。"""
    snap = env.snapshot()
    st = {"braking": False}
    sec0 = env.section
    t_dep = None
    for _ in range(max_steps):
        if env.is_dwelling:
            a = rule_dwell(env, st)
        else:
            if env.section != sec0:
                break
            a = B if (st.get("braking") or SP.brake_needed(env)) else run_plan(env, st)
            if a == B:
                st["braking"] = True
        a = safe_action(env, st, a)
        was_dw = env.is_dwelling
        _, _, done = env.step(a)
        if was_dw and not env.is_dwelling:
            t_dep = env.t
            break
        if done:
            break
    env.restore(snap)
    return t_dep


def after_departure_policy(mode):
    """先行が次駅を発車するまでは採用案（組み合わせ）。発車したあとの走り方:
      "加速"     標準運転曲線に沿う（採用案の B2）
      "前詰まりなら惰行" 後続がいて乖離が −45秒以下（間隔調整モード）なら加速せず惰行で駅に入る（利用者の案）
      "見込み"   加速して着いても惰行で入っても、次駅を発車できる時刻（今の停車の規則で待つ）が変わらないなら惰行（5秒ごとに見直す）"""
    base = hybrid_policy("最大")

    def pol(env, st):
        if env.is_dwelling:
            return rule_dwell(env, st)
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B
        if _blocking(env) or mode == "加速":
            return base(env, st)
        raw = env.last_raw_state or {}
        has_b = "後続列車なし" not in str(raw.get("backward_info", "後続列車なし"))
        if not has_b:
            return base(env, st)
        if mode == "前詰まりなら惰行":
            if float(raw.get("headway_deviation") or 0.0) <= -CFG.SPACING_DEVIATION_S:
                st["case"] = "惰行で駅へ"
                return _coast_in(env, st)
            return base(env, st)
        # 見込み
        k = st.get("sk", 0)
        st["sk"] = k + 1
        if k % 5 == 0:
            tA = _depart_time_after(env, lambda e, s: _follow_std(e, s))
            tC = _depart_time_after(env, _coast_in)
            st["plan"] = "惰行" if (tA is not None and tC is not None and tC <= tA + 1.0) else "加速"
            st["plan_gap"] = None if (tA is None or tC is None) else tC - tA
        if st.get("plan") == "惰行":
            st["case"] = "惰行で駅へ（見込み）"
            return _coast_in(env, st)
        return base(env, st)
    return pol


def adopted_with_front_band(top_kmh=CFG.SPACING_FRONT_TOP_KMH, no_accel_after_departure=False):
    """採用案（駅間停車の見込みの上限で抑える）に、今の v15 の前詰まりの目安（間隔調整モード＝乖離 −45秒以下なら top_kmh まで加速して惰行・
    30km/h で再力行）を足したもの。プロンプトでは v15 の規則が残るので、採用案の報酬で最も得な走り方はこれに近い。
    no_accel_after_departure: 先行が次駅を発車したあと前詰まりなら、そのとき出ていた速度より上げない（利用者の案。下端は 30km/h）。"""
    base = hybrid_policy("最大")

    def pol(env, st):
        if env.is_dwelling:
            st.pop("cap_dep", None)
            return rule_dwell(env, st)
        if st.get("braking") or SP.brake_needed(env):
            st["braking"] = True
            return B
        blocking = _blocking(env)
        if blocking:
            k = st.get("hk", 0)
            st["hk"] = k + 1
            if k % 3 == 0:
                st["has_cap"] = SF.stop_free_cap(env, "最大") is not None
            if st.get("has_cap"):
                return base(env, st)                       # 駅間停車の見込みの帯が先
        raw = env.last_raw_state or {}
        has_b = "後続列車なし" not in str(raw.get("backward_info", "後続列車なし"))
        front = has_b and float(raw.get("headway_deviation") or 0.0) <= -CFG.SPACING_DEVIATION_S
        if not front:
            st.pop("cap_dep", None)
            st["case"] = "B2"
            return _follow_std(env, st)
        top = top_kmh
        if no_accel_after_departure and not blocking:
            if "cap_dep" not in st:
                st["cap_dep"] = max(env.speed, CFG.SPACING_FRONT_LOW_KMH)
            top = min(top, st["cap_dep"])
        low = min(CFG.SPACING_FRONT_LOW_KMH, top - 5.0)
        st["case"] = "前詰まりの帯"
        return _band(env, st, low, top)
    return pol


def adopted_with_approach_coast(dev_th=0.0, approach_m=800.0, use_reach=False, low=30.0, top=35.0):
    """採用案（駅間停車の見込みの上限＋v15 の前詰まりの目安 30〜40km/h）に、利用者の目安（10/30）を足したもの:
    先行が次駅を発車済みで、後続がいて乖離が dev_th より負（加速すると後続との間隔が開く）なら、駅接近時（駅まで approach_m 以内。
    use_reach なら「惰行で駅に届く」とき）は low（30km/h）以上なら加速せず惰行・low を切ったら top まで力行。"""
    base = adopted_with_front_band(CFG.SPACING_FRONT_TOP_KMH)

    def pol(env, st):
        if env.is_dwelling:
            return base(env, st)
        if st.get("braking") or SP.brake_needed(env) or _blocking(env):
            return base(env, st)
        raw = env.last_raw_state or {}
        has_b = "後続列車なし" not in str(raw.get("backward_info", "後続列車なし"))
        dev = float(raw.get("headway_deviation") or 0.0)
        dist = float(raw.get("dist_to_next_station") or 1e9)
        near = (float(raw.get("coast_reachable") or 0.0) >= 0.5) if use_reach else (dist <= approach_m)
        if has_b and dev < dev_th and near and env.fowerd_train is not None:
            st["case"] = "接近時は加速しない"
            if st.get("leg") == P and env.speed < top:
                return _band(env, st, low, top)
            if env.speed < low:
                return _band(env, st, low, top)
            st["leg"], st["leg_s"] = C, (st.get("leg_s", 0.0) + 1.0 if st.get("leg") == C else 1.0)
            return C
        return base(env, st)
    return pol


SP_POLICIES_APPROACH = {
    "採用案（v15の前詰まりの目安30〜40）": adopted_with_front_band(CFG.SPACING_FRONT_TOP_KMH),
    "＋乖離が負なら駅800m以内は30km/h以上で加速しない": adopted_with_approach_coast(0.0, 800.0),
    "＋乖離が負なら駅600m以内は30km/h以上で加速しない": adopted_with_approach_coast(0.0, 600.0),
    "＋乖離が−20秒より負なら駅800m以内は加速しない": adopted_with_approach_coast(-20.0, 800.0),
    "＋乖離が負なら惰行で駅に届くとき加速しない": adopted_with_approach_coast(0.0, 0.0, use_reach=True),
}

SP_POLICIES = {
    "採用案＋v15の前詰まりの目安（30〜40km/h）": adopted_with_front_band(CFG.SPACING_FRONT_TOP_KMH),
    "採用案＋前詰まりの帯の上端50km/h": adopted_with_front_band(50.0),
    "採用案＋v15＋先行発車後は前詰まりなら速度を上げない": adopted_with_front_band(CFG.SPACING_FRONT_TOP_KMH, True),
    "採用案（先行が発車したら加速）": after_departure_policy("加速"),
    "前詰まりなら惰行で駅へ（利用者の案）": after_departure_policy("前詰まりなら惰行"),
    "見込みで判断（発車が遅れないなら惰行）": after_departure_policy("見込み"),
    "今の規則（ルール貪欲）": rule_greedy_full,
}


def _spacing_one(args):
    import headway_measure_ymulti as HM
    sname, grp, kw, names = args
    env = _WENV
    rows = []
    pols = {**SP_POLICIES, **SP_POLICIES_APPROACH}
    for pname in names:
        env.reset(**kw)
        tr = HM.Tracker(env, kw)
        st = {"braking": False}
        e = crawl = stop = 0.0
        steps = 0
        while steps < 20000:
            a = safe_action(env, st, pols[pname](env, st))
            v0, dt, dw = env.speed, env.time_step, env.is_dwelling
            _, _, done = env.step(a)
            tr.record(env)
            if not dw and a == P:
                e += 0.5 * (GSC_power(v0) + GSC_power(env.speed)) * dt / 3.6e6
            raw = env.last_raw_state or {}
            if not env.is_dwelling and float(raw.get("dist_to_next_station") or 0.0) > 30.0:
                if env.speed <= 0.5 and env.t > 3:
                    stop += dt
                elif env.speed < 20.0 and env.t > 25:
                    crawl += dt
            steps += 1
            if done:
                break
        tr.continue_after_arrival(env)
        iv = tr.intervals()
        rec = {"シナリオ": sname, "種類": grp, "走り方": pname, "失敗": bool(env.failed),
               "蚕桑着の遅れ": env.t - (CFG.RUNNING_TIMES[0] + CFG.STD_DWELL + CFG.RUNNING_TIMES[1]) if not env.failed else np.nan,
               "力行kWh": e, "駅間停車秒": stop, "20km/h未満の秒": crawl}
        for r in iv:
            key = f"{r['駅']}{r['種別']}"
            rec[f"{key}_先行→自"] = r["先行→自列車[s]"]
            rec[f"{key}_自→後続"] = r["自列車→後続[s]"]
            rec[f"{key}_差"] = r["間隔の差[s]"]
        ego_ev = tr.ev["ego"]
        k1 = 1
        rec["白兎の停車秒"] = (ego_ev.get(k1, {}).get("dep") - ego_ev.get(k1, {}).get("arr")) if ego_ev.get(k1, {}).get("dep") is not None and ego_ev.get(k1, {}).get("arr") is not None else np.nan
        rows.append(rec)
    return rows


def cmd_spacing(a):
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(OUT_DIR, exist_ok=True)
    names = list(SP_POLICIES_APPROACH) if a.set == "approach" else list(SP_POLICIES)
    tasks = [(sn, g, kw, names) for sn, g, kw in spacing_scenarios()]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_winit, initargs=(a.stop_mode,)) as ex:
        for rs in ex.map(_spacing_one, tasks):
            rows += rs
            print(rs[0]["シナリオ"], " | ".join(f"{r['走り方'][:8]} 遅{r['蚕桑着の遅れ']:.0f}・{r['力行kWh']:.2f}kWh・"
                                              f"白兎発の差{r.get('白兎出発_差', np.nan) if r.get('白兎出発_差') is not None else np.nan}" for r in rs), flush=True)
    r = pd.DataFrame(rows)
    path = os.path.join(OUT_DIR, "先行発車後の加速と後続" + ("_駅接近" if a.set == "approach" else "") + ".csv")
    r.to_csv(path, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    for c in [c for c in r.columns if c.endswith("_差")]:
        r[c + "_絶対"] = r[c].abs()
    g = r.groupby(["種類", "走り方"], sort=False).agg(
        遅れ=("蚕桑着の遅れ", "mean"), 力行kWh=("力行kWh", "mean"), 駅間停車=("駅間停車秒", "sum"), 這う秒=("20km/h未満の秒", "mean"),
        白兎着の差=("白兎到着_差_絶対", "mean"), 白兎発の差=("白兎出発_差_絶対", "mean"),
        蚕桑着の差=("蚕桑到着_差_絶対", "mean"), 白兎の停車=("白兎の停車秒", "mean"), 失敗=("失敗", "sum"))
    print(g.round(1).to_string())
    t = r.groupby("走り方", sort=False).agg(
        遅れ=("蚕桑着の遅れ", "mean"), 力行kWh=("力行kWh", "mean"), 駅間停車=("駅間停車秒", "sum"), 這う秒=("20km/h未満の秒", "mean"),
        白兎着の差=("白兎到着_差_絶対", "mean"), 白兎発の差=("白兎出発_差_絶対", "mean"),
        蚕桑着の差=("蚕桑到着_差_絶対", "mean"), 白兎の停車=("白兎の停車秒", "mean"), 失敗=("失敗", "sum"))
    print("\n【全シナリオ】（間隔の差＝|（自列車→後続）−（先行→自列車）|。小さいほど等間隔）")
    print(t.round(1).to_string())
    print(f"\n→ {path}")


# =============================================================================
# 入口
# =============================================================================
def main():
    import prompt_slowfwd_variants_ymulti as PSV
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("policies", help="走り方の比較（LLM を使わない）")
    p1.add_argument("--stop-mode", default="rough")
    p1.add_argument("--only", nargs="*", default=None, help="比べる走り方の名前（既定は全部）")
    p1.add_argument("--workers", type=int, default=8, help="並列の数（学習中の DQN と CPU を分け合うので多くしすぎない）")
    p2 = sub.add_parser("make-rows", help="プロンプトの変種を比べる評価用の行を作る")
    p2.add_argument("--stop-mode", default="rough")
    p2.add_argument("--out-dir", default=ROW_DIR)
    p2.add_argument("--seed", type=int, default=20261030)
    p2.add_argument("--reuse-candidates", action="store_true", help="前に集めた候補（参考/候補.pkl）を使う")
    p2b = sub.add_parser("make-rows-approach", help="先行が発車したあと駅に近づく状態の評価用の行（D3a・D4 の比較）")
    p2b.add_argument("--stop-mode", default="rough")
    p2b.add_argument("--out-dir", default=ROW_DIR2)
    p2b.add_argument("--seed", type=int, default=20261030)
    p3 = sub.add_parser("run", help="変種で評価する（学習データには入れない）")
    p3.add_argument("--variant", required=True, choices=list(PSV.VARIANTS))
    p3.add_argument("--in-dir", default=ROW_DIR)
    p3.add_argument("--out-dir", default=None)
    p3.add_argument("--tag", default="", help="同じ変種を2回目に評価するときの印（出力先の名前に付ける）")
    p3.add_argument("--workers", type=int, default=1)
    p3.add_argument("--verbose", action="store_true")
    p3.add_argument("--dry-run", action="store_true")
    p4 = sub.add_parser("compare", help="変種ごとの評価を比べる")
    p4.add_argument("--in-dir", default=ROW_DIR)
    p4.add_argument("--variants", nargs="*", default=None)
    p4.add_argument("--tags", nargs="*", default=None, help="2回目などの印（run --tag と同じ）")
    p5 = sub.add_parser("spacing", help="先行が発車したあとの加速と後続列車（加速して駅で待つ／惰行で駅に入る）")
    p5.add_argument("--stop-mode", default="rough")
    p5.add_argument("--workers", type=int, default=8)
    p5.add_argument("--set", choices=["main", "approach"], default="main", help="approach＝駅接近時に加速しない目安（10/30 利用者の案）の比較")
    a = ap.parse_args()
    if a.cmd == "policies":
        cmd_policies(a)
    elif a.cmd == "make-rows":
        cmd_make_rows(a)
    elif a.cmd == "make-rows-approach":
        cmd_make_rows_approach(a)
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "compare":
        cmd_compare(a)
    elif a.cmd == "spacing":
        cmd_spacing(a)


if __name__ == "__main__":
    main()
