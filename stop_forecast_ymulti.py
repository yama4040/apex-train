# -*- coding: utf-8 -*-
"""
駅間停車の見込み（先行列車の動きを見積もり、自列車を先に走らせる）。設計メモ §10.68・§10.69・§10.72。
【2026-10-30 試作】→【v16（利用者の判断・10/30）】環境・プロンプト・ルール報酬・特徴量が共有する。
【v17（利用者の判断・11/01）】見込みの判定を「駅間で止められる」から「止められるか、信号（CBTC）に CFG.FC_HOLD_TOL_S 秒を超えて抑えられる」に広げ、
上限も「信号に抑えられない速度の上限」にした（risk・stop_free_cap。設計メモ §10.73・§10.74）。
【v20（利用者の判断・11/05）】判定に使う見込み（fc_*_max の列）を「最大」（60秒）から「所定＋観測した延び」（CFG.FC_HOW）にした（案A。
延びが起きなくても備えの帯の分だけ遅れていたため。延びを観測すると、所定の見込みに観測した延びが入って「抑えられる」に変わる。設計メモ §10.82・§10.83）。
生の状態の1行（環境の last_raw_state・評価用CSV・学習データの行）からも同じ計算ができる（fields_from_raw・ensure_fc）。
環境もこの関数で生の状態に fc_* の列を書くので、過去の学習データの行と新しい行で値の出し方が同じになる。

先行の今の位置・速度・次駅に止まっているか（止まってからの秒）・先行の遅れ・指令だけから先行の動きを見積もり、
自列車を標準運転（v_std に沿う。上限 cap があれば min(v_std, cap)）で1秒刻みに走らせて、
停止限界（先行の先頭から70m手前）で止められる秒・CBTC で制動させられる秒・次駅に着く秒を数える。
止まらない最大の速度は二分探索で求める。既存のモジュール（環境・目標速度・設定）は読むだけで、変えない。

先行の停車の見込み方（how）:
  "所定"     先行が次駅に着く前は30秒（先行が30秒以上遅れていれば45秒・指令の当該駅ならその時間）。
             止まっていれば環境の先行クリア残時間（A案込み: 見込みを超えた分は、超えた時間と同じくらい・最低15秒）
  "最大"     突発的な遅延の上限（30秒）まで延びる＝60秒（指令があればその時間との大きい方）
  "追加20秒" 利用者の目安（2026-10-30）: 標準停車（30秒）を5秒超えたら、ドアの再開閉で追加20秒かかる＝55秒で発車。
             それを超えて止まっていれば、A案と同じく超えた時間と同じくらい（最低15秒）まだ止まると見込む

使い方:
    import stop_forecast_ymulti as SF
    SF.forecast(env, "最大")                 # {"停車秒", "抑え秒", "着", "発車まで"}
    SF.stop_free_cap(env, "最大")            # 信号に抑えられない最大の速度[km/h]（標準運転でも止められも抑えられもしなければ None）

単体実行で、先行の団子のテストケースを標準運転で走らせながら見込みを表示する:
    uv run python stop_forecast_ymulti.py
"""
import os
import codecs
import types

import config_ymulti as CFG
import required_speed_ymulti as rsm

DT = 1.0                     # 見積もりの刻み[s]
FWD_TOP_KMH = 55.0           # 発車した先行が加速する上限の目安[km/h]
FWD_CRAWL_KMH = 15.0         # 走っている先行の速度がこれより遅いときも、この速度で駅へ向かうとみる
GUARD_M = 5.0                # 停止限界の手前の余裕[m]（環境の CBTC の先読みと同じ程度）
STD_DWELL = CFG.STD_DWELL    # 標準停車 30秒
WORST_DWELL = CFG.STD_DWELL + 30.0          # 突発的な遅延の上限（30秒）まで止まる＝60秒
USER_OVER_TRIGGER_S = 5.0    # 利用者の目安: 標準停車をこの秒数超えたら
USER_EXTRA_S = 20.0          # 追加でこの秒数（ドアの再開閉）かかる
HOWS = ("所定", "最大", "追加20秒")
# 環境（environment_ymulti）の定数と同じ値（環境を読み込むと循環するので手元に持つ。environment_ymulti の起動時に一致を確かめる）
DELAY_DWELL_THRESHOLD_S = 30.0     # 先行の前駅出発遅延[秒]がこれ以上なら
ASSUMED_DELAYED_DWELL_S = 45.0     # 次駅での停車を45秒とみる
UNAVOIDABLE_CAP = 5.5              # 抑えられない最大の速度がこれ以下＝どの速度でも抑えられる（避けられない）
HOLD_TOL_S = CFG.FC_HOLD_TOL_S     # 【v17】CBTC に制動させられる秒がこれ以下なら「抑えられない」とみなす


TOZAI = CFG.LINE == "tozai"     # 【2026-11-20 東西線】駅ごとの標準停車・先行のダイヤ待ち・ATC の線を見込みに入れる（山形は今までどおり）


def _std_next(env):
    """次駅の標準停車[秒]（山形はどの駅も STD_DWELL）"""
    return float(CFG.std_dwell(env.section + 1)) if TOZAI else STD_DWELL


def _sched_rem(env):
    """東西線: 先行が自列車の次駅をダイヤどおりに発車する時刻までの残り[秒]（先行は時刻表より早く出ない。山形は0）"""
    if not TOZAI:
        return 0.0
    v = getattr(env, "forward_sched_dep_remaining", 0.0)
    try:
        return max(0.0, float(v or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _atc_line(x):
    """東西線: ATC の先読みの線[km/h]（山形は無し＝None）"""
    return rsm.atc_pattern_speed(x) if TOZAI else None


def _planned_dwell(env, how):
    """先行が次駅に着く前の、次駅での停車の見込み[s]。"""
    delayed = getattr(env, "forward_train_delay", 0.0) >= DELAY_DWELL_THRESHOLD_S
    if TOZAI:
        std = _std_next(env)
        dwell = std + (ASSUMED_DELAYED_DWELL_S - 30.0) if delayed else std     # 遅れていれば標準停車＋15秒（山形の45秒＝30＋15）
        if how == "追加20秒":
            dwell = std
        if env.dispatch_active and env.dispatch_station_index == env.section + 1:
            dwell = max(dwell, env.dispatch_expected_dwell)
        if how == "最大":
            dwell = max(dwell, std + (WORST_DWELL - STD_DWELL))                # 突発的な遅延の上限（30秒）まで
        return dwell
    dwell = ASSUMED_DELAYED_DWELL_S if delayed else STD_DWELL
    if how == "追加20秒":
        dwell = STD_DWELL                     # 利用者の目安は「標準停車」から数える
    if env.dispatch_active and env.dispatch_station_index == env.section + 1:
        dwell = max(dwell, env.dispatch_expected_dwell)
    if how == "最大":
        dwell = max(dwell, WORST_DWELL)
    return dwell


def _remaining_dwell(env, how):
    """先行が次駅に止まっているときの、発車までの残り秒の見込み。"""
    if how == "所定":
        return env.forward_clear_remaining_time
    el = env.forward_dwell_elapsed
    if how == "最大":
        if TOZAI:
            return max(env.forward_clear_remaining_time, _std_next(env) + (WORST_DWELL - STD_DWELL) - el, _sched_rem(env))
        return max(env.forward_clear_remaining_time, WORST_DWELL - el)
    # 追加20秒
    planned = _std_next(env)
    if TOZAI and _sched_rem(env) > 0.0:
        planned = max(planned, el + _sched_rem(env))      # ダイヤ待ちの間は「延び」と見ない
    if env.dispatch_active and env.dispatch_station_index == env.section + 1:
        planned = max(planned, env.dispatch_expected_dwell)
    if el < planned + USER_OVER_TRIGGER_S:
        return max(planned - el, 0.0)                         # まもなく発車（5秒超えるまでは延びるとみない）
    if el < planned + USER_OVER_TRIGGER_S + USER_EXTRA_S:
        return planned + USER_OVER_TRIGGER_S + USER_EXTRA_S - el
    return CFG.expected_remaining_overstay(el - (planned + USER_OVER_TRIGGER_S + USER_EXTRA_S))


_AFTER_CACHE = {}


def _after_departure(d, x0, v0):
    """発車（または今）から d 秒後の先行の位置[km]。力行で FWD_TOP_KMH まで加速し、その後はその速度で走る。"""
    key = (round(x0, 3), round(v0))
    path = _AFTER_CACHE.get(key)
    if path is None:
        x, v, path = x0, v0, [x0]
        for _ in range(600):
            a = rsm.power_accel(x, v) if v < FWD_TOP_KMH else 0.0
            v2 = v + a * DT
            x += (v + v2) / 2.0 / 3600.0 * DT
            v = v2
            path.append(x)
        if len(_AFTER_CACHE) > 5000:
            _AFTER_CACHE.clear()
        _AFTER_CACHE[key] = path
    i = int(d / DT)
    return path[min(i, len(path) - 1)]


def forward_plan(env, how="所定"):
    """(今からの秒 t → 先行の先頭の位置[km] の関数, 先行が自列車の次駅を発車するまでの秒の見込み)。先行がいなければ (None, 0)。"""
    f = env.fowerd_train
    if f is None:
        return None, 0.0
    P = env.arrival_station["position"]
    xf, vf = f.position, f.speed
    # 次駅を発車済み。【2026-10-30 v16】駅を出た直後（駅から2m 以内で動き出している）も発車済み（環境の forward_departed_next を見る。
    # 以前は位置だけで見ており、この数歩は「これから駅に着いて止まる」とみなして、もう一度停車の見込みを足していた）
    if xf >= P + 0.002 or (getattr(env, "forward_departed_next", "") == "発車済み" and xf >= P - 0.0005):
        return (lambda t, x0=xf, v0=vf: _after_departure(t, x0, v0)), 0.0
    if abs(xf - P) < 0.01 and vf < 0.5:                  # 次駅に止まっている
        t_dep = _remaining_dwell(env, how)
        return (lambda t, td=t_dep: P if t < td else _after_departure(t - td, P, 0.0)), t_dep
    # 次駅へ走っている: 今の速度（遅すぎれば FWD_CRAWL_KMH）を保って駅に止まるとみる
    bc = rsm.get_brake_curve(P)
    vc = max(vf, FWD_CRAWL_KMH)
    x, v, t, path = xf, vf, 0.0, [xf]
    while x < P - 0.0005 and t < 600.0:
        if v >= bc.speed_at(x) - 0.3:
            a = rsm.brake_accel(x, v)
        elif v < vc - 1.0:
            a = rsm.power_accel(x, v)
        else:
            a = rsm.coast_accel(x, v)
        v2 = max(0.0, v + a * DT)
        x = min(P, x + (v + v2) / 2.0 / 3600.0 * DT)
        v = v2 if v2 > 0.05 or x >= P - 0.0005 else 3.0   # 止まりかけたら這って駅へ（見積もりなので粗くてよい）
        t += DT
        path.append(x)
    t_arr = t
    t_dep = t_arr + _planned_dwell(env, how)
    if TOZAI:
        t_dep = max(t_dep, _sched_rem(env))          # 先行は時刻表より早く発車しない

    def pos(tt, path=path, t_arr=t_arr, t_dep=t_dep):
        if tt < t_arr:
            return path[min(int(tt / DT), len(path) - 1)]
        if tt < t_dep:
            return P
        return _after_departure(tt - t_dep, P, 0.0)
    return pos, t_dep


def forecast(env, how="所定", cap=None, horizon=480.0, brake_above_cap=True, rec=None):
    """自列車を今の状態から標準運転（cap があれば min(v_std, cap)。cap+3km/h を超えたら制動で落とす。brake_above_cap=False なら惰行だけで落とす）で
    走らせた見積もり。
    【2026-11-14 v22】rec（rec_profile の戻り値）を渡すと、標準運転ではなく遅延回復の規則どおりの走りで走らせる: 目標の着時刻（rec["T"]秒後）に
    今惰行しても CFG.FC_REC_SLACK_S 秒以内で間に合わない間は天井（rec["ceil"]）−CFG.FC_REC_CEIL_MARGIN_KMH まで力行し、間に合うようになったら惰行する
    （rule_reward_ymulti.delay_recovery_case の「加速は不要」「必要な速度に届いていない」と同じ考え方。惰行の着は coast_time の表で引く）。

    戻り値 {"停車秒": 駅間で止められる秒, "抑え秒": CBTC で制動させられる秒, "着": 次駅に着くまでの秒, "発車まで": 先行の発車の見込み,
           "追いつき": 初めて CBTC に制動させられる（先行に追いつく）までの秒〔追いつかなければ None〕,
           "追いつき駅": そのとき先行が次駅に止まっているか〔True: 先行が駅に止まっている間に停止限界に着く・False: 先行が走っている途中で追いつく〕}
    【v22】先行が遅く走っていると、駅の停止限界に着く前に走っている先行に追いつく（先行の団子）。「追いつき」はどちらの場合も数える。
    """
    fpos, t_dep = forward_plan(env, how)
    P = env.arrival_station["position"]
    bc = rsm.get_brake_curve(P)
    x, v, t = env.position, env.speed, 0.0
    held = stopped = 0.0
    t_catch, catch_at_station = None, None
    sec = env.section
    braking = False
    while t < horizon:
        if x >= P - 0.0005 and v <= 0.5:
            break
        tgt = max(env.v_std_table.v_std(sec, x), 8.0)
        if cap is not None:
            tgt = min(tgt, cap)
        atc = _atc_line(x)
        if atc is not None:
            tgt = min(tgt, atc - 1.0)
        cb = False
        if fpos is not None:
            lim = fpos(t) - CFG.CBTC_HEAD_MARGIN_KM          # 停止限界
            if lim < P + 0.001:
                need = rsm.moving_stop_distance_m(v, x)
                cb = (lim - x) * 1000.0 - need <= GUARD_M + v / 3.6 * DT
        if braking or v >= bc.speed_at(x) - 0.2:
            braking = True
            a = rsm.brake_accel(x, v)
        elif atc is not None and v > atc - 0.5:
            a = rsm.brake_accel(x, v)            # 東西線: ATC の線に当たったら制動
        elif cb:
            a = rsm.brake_accel(x, v)
            held += DT
            if t_catch is None:
                t_catch = t
                catch_at_station = abs(fpos(t) - P) <= 0.005
        elif rec is not None:
            vmax = rec["ceil"] - CFG.FC_REC_CEIL_MARGIN_KMH
            if cap is not None:
                vmax = min(vmax, cap)
            if atc is not None:
                vmax = min(vmax, atc - 1.0)
            late = t + coast_time(sec, x, v) > rec["T"] + CFG.FC_REC_SLACK_S
            if late and v < vmax - 0.5:
                a = rsm.power_accel(x, v)
            elif cap is not None and v > cap + 3.0 and brake_above_cap:
                a = rsm.brake_accel(x, v)
            else:
                a = rsm.coast_accel(x, v)
        elif v < tgt - 0.5:
            a = rsm.power_accel(x, v)
        elif cap is not None and v > cap + 3.0 and brake_above_cap:
            a = rsm.brake_accel(x, v)
        else:
            a = rsm.coast_accel(x, v)
        v2 = max(0.0, v + a * DT)
        x += (v + v2) / 2.0 / 3600.0 * DT
        v = v2
        t += DT
        if v <= 0.5 and x < P - 0.02:
            stopped += DT
            if not cb:
                v = max(v, 1.0)                 # 先行が動いたのに止まっている（見積もりの粗さ）→ 動かす
    return {"停車秒": stopped, "抑え秒": held, "着": t, "発車まで": t_dep, "追いつき": t_catch, "追いつき駅": catch_at_station}


def risk(f, tol=None):
    """【v17】見込み f（forecast の戻り値）で、駅間で止められるか、信号（CBTC）に tol 秒（既定 HOLD_TOL_S）を超えて抑えられるか。
    v16 までは止められるか（停車秒 > 0）だけで見ていた。先行のすぐ後ろでは止められずに CBTC の制動で何秒か抑えられるだけの見込みが多く、
    上限が出ないまま加速して制動と力行を繰り返していた（先行の団子 d60 で 54km/h から11秒の制動。設計メモ §10.73）。"""
    tol = HOLD_TOL_S if tol is None else tol
    return f["停車秒"] > 0.0 or f["抑え秒"] > tol + 1e-9


def stop_free_cap(env, how="最大", lo=5.0, hi=70.0, iters=8, tol=None, rec=None):
    """信号に抑えられない最大の速度[km/h]（v17。駅間で止められず、CBTC に制動させられる秒も tol 以下）。標準運転で止められも抑えられもしなければ None。
    そういう速度が無ければ lo（＝どの速度でも抑えられる）。v16 は「駅間で止められない（停車秒0）最大の速度」だった（関数の名前はそのまま）。
    【v22】rec を渡すと遅延回復の規則どおりの走り（上限 cap で抑えたもの）で数える。"""
    if not risk(forecast(env, how, rec=rec), tol):
        return None
    best = lo
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        if not risk(forecast(env, how, cap=mid, rec=rec), tol):
            best, lo = mid, mid
        else:
            hi = mid
    return best


def coast_enough(env, how, cap, tol=None, rec=None):
    """今が上限より速いとき、制動を使わず惰行だけで上限まで落としても（そのあとは上限で走る）、駅間で止められず信号にも抑えられないか（v17）。"""
    if cap is None or env.speed <= cap:
        return True
    return not risk(forecast(env, how, cap=cap, brake_above_cap=False, rec=rec), tol)


# =============================================================================
# 【2026-11-14 v22・利用者の判断】遅延回復の規則どおりの走りでの見込みと、自列車が停止限界の位置に着く見込み（設計メモ §10.108）
# =============================================================================
COAST_TABLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), CFG.STOP_FORECAST_CACHE_DIR)   # 【2026-11-20】ext5 は stop_forecast_cache_ext5   # 区間ごとの惰行の着の表（路線だけで決まる）
_CT = {}


def coast_table(sec):
    """区間 sec で (位置[km], 速度[km/h]) から惰行し、制動曲線に乗ったら制動して次駅に止まるまでの秒の表（届かなければ 1e6）。
    位置10m × 速度1km/h の格子（required_speed_ymulti.simulate_trip で作る。2区間で約5秒）。作ったら COAST_TABLE_DIR に控える。"""
    if sec in _CT:
        return _CT[sec]
    import numpy as np
    path = os.path.join(COAST_TABLE_DIR, f"coast_table_{sec}.npz")
    if os.path.exists(path):
        z = np.load(path)
        _CT[sec] = (z["xs"], z["vs"], z["T"])
        return _CT[sec]
    st = _stations()
    x0, stop = st[sec], st[sec + 1]
    xs = np.arange(x0, stop + 1e-9, 0.010)
    vs = np.arange(0.0, 81.0 if TOZAI else 71.0, 1.0)      # 東西線は ATC 現示が75km/h まである
    T = np.full((len(xs), len(vs)), 1e6)
    for i, x in enumerate(xs):
        for j, v in enumerate(vs):
            if v <= 0.0:
                continue
            t, _d, ok = rsm.simulate_trip(v, v, x, stop)
            if ok:
                T[i, j] = t
    try:
        os.makedirs(COAST_TABLE_DIR, exist_ok=True)
        tmp = path + f".tmp{os.getpid()}.npz"
        np.savez(tmp, xs=xs, vs=vs, T=T)
        os.replace(tmp, path)
    except OSError:
        pass
    _CT[sec] = (xs, vs, T)
    return _CT[sec]


_CTF = {}


def _coast_table_fast(sec):
    """coast_table を Python の数のまま引けるようにしたもの（毎歩の見込みの中で数百回呼ぶので numpy を通さない）。"""
    if sec not in _CTF:
        xs, vs, T = coast_table(sec)
        _CTF[sec] = (float(xs[0]), float(xs[1] - xs[0]), len(xs), len(vs), T.tolist())
    return _CTF[sec]


def coast_time(sec, x, v):
    """(位置, 速度) から惰行して次駅に止まるまでの秒（coast_table の双一次補間。届かない格子が混じれば届かない側〔1e6〕）。
    格子は位置10m・速度1km/h の等間隔（v22_sim.coast_time と同じ値。searchsorted の代わりに割り算で引く）。"""
    x0, dx, nx, nv, T = _coast_table_fast(sec)
    fi = (x - x0) / dx
    i = int(fi // 1.0) if fi > 0.0 else 0
    if i > nx - 2:
        i = nx - 2
    fx = fi - i
    fx = 0.0 if fx < 0.0 else (1.0 if fx > 1.0 else fx)
    j = int(v // 1.0) if v > 0.0 else 0
    if j > nv - 2:
        j = nv - 2
    fv = v - j
    fv = 0.0 if fv < 0.0 else (1.0 if fv > 1.0 else fv)
    r0, r1 = T[i], T[i + 1]
    q0, q1, q2, q3 = r0[j], r1[j], r0[j + 1], r1[j + 1]
    if q0 >= 1e6 or q1 >= 1e6 or q2 >= 1e6 or q3 >= 1e6:
        return 1e6
    return q0 * (1 - fx) * (1 - fv) + q1 * fx * (1 - fv) + q2 * (1 - fx) * fv + q3 * fx * fv


def rec_profile(raw):
    """遅延回復の規則どおりの走りで見込むか（v22）。走行中・次駅への減速フェーズでない・遅れが DELAY_RECOVERY_MIN_DELAY 以上で
    取り戻す必要がある（reward_features_ymulti.recovery_needed。後続がいれば目標の遅れまで）ときだけ
    {"T": 目標の着時刻まで の秒, "ceil": 天井〔制限速度と信号の小さい方〕, "sec": 区間} を返す。それ以外は None。"""
    if _num(raw, "is_dwelling") >= 0.5:
        return None
    ph = str(raw.get("phase", "") or "")
    if ph.startswith(("次駅への減速", "駅停車完了")):
        return None
    import reward_features_ymulti as rf
    if _num(raw, "total_delay") < rf.DELAY_RECOVERY_MIN_DELAY or not rf.recovery_needed(raw):
        return None
    import rule_reward_ymulti as RR
    vals = [v for v in (_num(raw, "speed_limit"), _num(raw, "signal_speed")) if v > 0.0]
    if not vals:
        return None
    return {"T": RR.time_to_next_station_signed(raw) + rf.recovery_target_delay(raw), "ceil": min(vals),
            "sec": int(_num(raw, "section", 0.0))}


def reach_time(env, rec=None, horizon=480.0):
    """先行を考えずに、今の状態から標準運転（rec を渡せば遅延回復の規則どおりの走り）で走ったとき、駅の CFG.CBTC_HEAD_MARGIN_KM 手前
    （先行が駅に止まっているときの停止限界）に着くまでの秒（v22。状況欄で「先行が次駅を発車する見込み」と比べる。届かなければ None）。"""
    P = env.arrival_station["position"]
    target = P - CFG.CBTC_HEAD_MARGIN_KM
    if env.position >= target:
        return 0.0
    bc = rsm.get_brake_curve(P)
    x, v, t, sec, braking = env.position, env.speed, 0.0, env.section, False
    while t < horizon:
        if x >= target:
            return t
        tgt = max(env.v_std_table.v_std(sec, x), 8.0)
        atc = _atc_line(x)
        if atc is not None:
            tgt = min(tgt, atc - 1.0)
        if braking or v >= bc.speed_at(x) - 0.2:
            braking = True
            a = rsm.brake_accel(x, v)
        elif atc is not None and v > atc - 0.5:
            a = rsm.brake_accel(x, v)
        elif rec is not None:
            late = t + coast_time(sec, x, v) > rec["T"] + CFG.FC_REC_SLACK_S
            ceil = rec["ceil"] if atc is None else min(rec["ceil"], atc - 1.0 + CFG.FC_REC_CEIL_MARGIN_KMH)
            a = rsm.power_accel(x, v) if (late and v < ceil - CFG.FC_REC_CEIL_MARGIN_KMH - 0.5) else rsm.coast_accel(x, v)
        elif v < tgt - 0.5:
            a = rsm.power_accel(x, v)
        else:
            a = rsm.coast_accel(x, v)
        v2 = max(0.0, v + a * DT)
        x += (v + v2) / 2.0 / 3600.0 * DT
        v = v2
        t += DT
        if v <= 0.5 and x < target:
            v = 1.0 if not braking else v
            if braking:
                return None
    return None


def coast_reaches_limit(env):
    """惰行のまま止まるべき位置（先行が次駅にいればその停止限界〔先頭から70m手前〕・いなければ駅）まで届くか。"""
    arr = env.arrival_station["position"]
    tgt = arr
    f = env.fowerd_train
    if f is not None and f.position < arr + 0.002:
        tgt = min(arr, f.position - CFG.CBTC_HEAD_MARGIN_KM)
    x, v = env.position, env.speed
    for _ in range(900):
        if x >= tgt - 0.005:
            return True
        v2 = v + rsm.coast_accel(x, v) * DT
        if v2 <= 0.5:
            return False
        x += (v + v2) / 2.0 / 3600.0 * DT
        v = v2
    return True


# =============================================================================
# 【v16】生の状態の1行から見込みを計算する（環境・評価用CSV・学習データの行で同じ計算にする）
# =============================================================================
FC_KEYS = ("fc_dep_nom", "fc_dep_max", "fc_stop_nom", "fc_stop_max", "fc_held_nom", "fc_cap_max",
           "fc_arr_std", "fc_arr_cap_max", "fc_coast_ok_max", "fc_coast_reach_limit", "fc_held_max",
           # 【v22】遅延回復の規則どおりの走りで見込んだか（1/0）・その走りで次駅に着くまでの秒・
           # 先行を考えずに走ったとき停止限界の位置（駅の CBTC_HEAD_MARGIN_KM 手前）に着くまでの秒（標準運転／遅延回復の走り）
           "fc_rec_on", "fc_arr_rec", "fc_reach_std", "fc_reach_rec",
           # 【v22】先行に追いつく（初めて CBTC に制動させられる）までの秒と、そのとき先行が次駅に止まっているか（1/0。追いつかなければ空）。標準運転／判定に使う走り
           "fc_catch_std", "fc_catch_rec", "fc_catch_st_std", "fc_catch_st_rec")
_STATIONS = None
_VSTD = None


def _stations():
    """区間の駅の位置[km]（環境の _read_stations と同じ。input/Station.csv の CFG.STATION_INDICES の行）。"""
    global _STATIONS
    if _STATIONS is None and TOZAI:
        _STATIONS = CFG.station_positions()           # 【2026-11-20 東西線】内部の座標（東陽町＝0km）
    if _STATIONS is None:
        import pandas as pd
        base = os.path.dirname(os.path.abspath(__file__))
        with codecs.open(os.path.join(base, "input/Station.csv"), "r", "utf-8", "ignore") as fh:
            st = pd.read_csv(fh)
        _STATIONS = [float(st["position"][i]) for i in CFG.STATION_INDICES]
    return _STATIONS


def _vstd_table():
    global _VSTD
    if _VSTD is None:
        from standard_curve_ymulti import VStdTable
        _VSTD = VStdTable()
    return _VSTD


def _num(raw, key, default=0.0):
    v = raw.get(key, default) if hasattr(raw, "get") else default
    if v is None or v == "":
        return default
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return default if v != v else v


def _forward_from_info(info):
    """forward_info の文字列 → (先行がいるか, 先頭どうしの距離[m], 速度[km/h])（reward_features_ymulti と同じ読み方）。"""
    import reward_features_ymulti as rf
    ex, d, v = rf.extract_forward_info(str(info or ""))
    return ex >= 0.5, float(d), float(v)


def raw_view(raw):
    """forecast()・stop_free_cap()・coast_enough() が使う env の属性を、生の状態の値で用意したもの。走行中で先行がいなければ None。"""
    if _num(raw, "is_dwelling") >= 0.5:
        return None
    exist, fdist, fv = _forward_from_info(raw.get("forward_info", ""))
    if not exist:
        return None
    sec = int(_num(raw, "section", 0.0))
    st = _stations()
    if sec + 1 >= len(st):
        return None
    P = st[sec + 1]
    x = _num(raw, "position", float("nan"))
    if x != x:                                    # 位置の列が無い旧い行は、次駅までの距離から戻す
        x = P - _num(raw, "dist_to_next_station") / 1000.0
    ahead = _num(raw, "dispatch_station_ahead", -1.0)
    dtype = str(raw.get("dispatch_type", "none") or "none")
    return types.SimpleNamespace(
        section=sec, position=x, speed=_num(raw, "current_speed"),
        arrival_station={"position": P},
        fowerd_train=types.SimpleNamespace(position=x + fdist / 1000.0, speed=fv),
        forward_train_delay=_num(raw, "forward_train_delay"),
        forward_clear_remaining_time=_num(raw, "forward_clear_remaining_time"),
        forward_dwell_elapsed=_num(raw, "forward_dwell_elapsed"),
        dispatch_active=(dtype not in ("none", "nan", "") and ahead >= 1.0),
        dispatch_station_index=(sec + int(ahead)) if ahead >= 1.0 else -1,
        dispatch_expected_dwell=_num(raw, "dispatch_expected_dwell"),
        forward_departed_next=str(raw.get("forward_departed_next", "") or ""),
        forward_sched_dep_remaining=_num(raw, "forward_sched_dep_remaining"),
        v_std_table=_vstd_table())


JUDGE_HOW = CFG.FC_HOW     # 【v20】判定に使う見込み（fc_*_max の列）。v16〜v19 は "最大"（60秒）


def fields_from_raw(raw):
    """生の状態の1行 → fc_* の列（走行中で先行がいなければすべて None）。

    fc_dep_nom / fc_dep_max  先行が自列車の次駅を発車するまでの見込み[s]（所定／判定に使う見込み。発車済みなら0）
    fc_stop_nom / fc_stop_max 標準運転（v_std に沿う）で走ったとき、駅間で止められる秒（所定／判定に使う見込み）
    fc_held_nom / fc_held_max 標準運転で走ったとき、CBTC に制動させられる（抑えられる）秒（所定／判定に使う見込み。fc_held_max は v17）
    fc_cap_max               判定に使う見込みで信号に抑えられない最大の速度[km/h]（v17。止められず、抑えられる秒も HOLD_TOL_S 以下。
                             標準運転で止められも抑えられもしなければ None・UNAVOIDABLE_CAP 以下＝避けられない）
    fc_arr_std / fc_arr_cap_max  次駅に着くまでの秒（標準運転／上限で走る）
    fc_coast_ok_max          上限を超えているとき、惰行だけで上限まで落としても止められず抑えられもしないか（1/0）
    fc_coast_reach_limit     惰行のまま止まるべき位置（先行が次駅にいればその停止限界）まで届くか（1/0）
    「判定に使う見込み」（*_max の列。名前は v16 のまま）は、v16〜v19 は「最大」（先行の停車が突発的な遅延の上限30秒まで延びる＝60秒）、
    【v20・案A】から「所定」（30秒・先行が30秒以上遅れていれば45秒・指令の時間。止まっていれば観測した延びを含むクリア残〔A案〕）。
    【v22】自列車が遅れていて遅延回復が要るとき（rec_profile）は、判定に使う見込み（fc_stop_max・fc_held_max・fc_cap_max・fc_arr_cap_max・
    fc_coast_ok_max）を遅延回復の規則どおりの走りで計算する（fc_rec_on=1・その走りの着 fc_arr_rec）。*_nom と fc_arr_std は標準運転（v_std）のまま
    （v20 までは *_nom と *_max は同じ値だった）。あわせて、先行を考えずに走ったとき停止限界の位置に着くまでの秒（fc_reach_std・fc_reach_rec）を書く
    （プロンプトで「先行が次駅を発車する見込み」fc_dep_nom と比べる）。
    """
    out = {k: None for k in FC_KEYS}
    view = raw_view(raw)
    if view is None:
        return out
    nom = forecast(view, "所定")
    rec = rec_profile(raw)
    if rec is not None:
        mx = forecast(view, JUDGE_HOW, rec=rec)
    else:
        mx = nom if JUDGE_HOW == "所定" else forecast(view, JUDGE_HOW)
    out.update({"fc_dep_nom": nom["発車まで"], "fc_dep_max": mx["発車まで"], "fc_stop_nom": nom["停車秒"],
                "fc_stop_max": mx["停車秒"], "fc_held_nom": nom["抑え秒"], "fc_held_max": mx["抑え秒"], "fc_arr_std": nom["着"]})
    cap = stop_free_cap(view, JUDGE_HOW, rec=rec) if risk(mx) else None
    out["fc_cap_max"] = cap
    if cap is not None:
        out["fc_arr_cap_max"] = forecast(view, JUDGE_HOW, cap=cap, rec=rec)["着"]
    out["fc_coast_ok_max"] = 1.0 if coast_enough(view, JUDGE_HOW, cap, rec=rec) else 0.0
    out["fc_coast_reach_limit"] = 1.0 if coast_reaches_limit(view) else 0.0
    out["fc_rec_on"] = 1.0 if rec is not None else 0.0
    out["fc_arr_rec"] = mx["着"] if rec is not None else None
    out["fc_catch_std"] = nom["追いつき"]
    out["fc_catch_st_std"] = None if nom["追いつき"] is None else (1.0 if nom["追いつき駅"] else 0.0)
    if rec is not None:
        out["fc_catch_rec"] = mx["追いつき"]
        out["fc_catch_st_rec"] = None if mx["追いつき"] is None else (1.0 if mx["追いつき駅"] else 0.0)
    out["fc_reach_std"] = reach_time(view)
    out["fc_reach_rec"] = reach_time(view, rec=rec) if rec is not None else None
    return out


def has_fc(raw):
    """行に fc_* の列が入っているか（走行中で先行がいるのに fc_dep_nom が空なら、まだ計算していない）。"""
    if not hasattr(raw, "get"):
        return False
    v = raw.get("fc_dep_nom", None)
    if v is None or v == "":
        return False
    try:
        return float(v) == float(v)
    except (TypeError, ValueError):
        return False


def ensure_fc(raw):
    """fc_* の列が無い行（v15 までの学習データ・評価用CSV）なら計算して書き込む。書き込めない行なら値の辞書を返す。

    走行中で先行がいない行は計算しない（すべて None のまま。「見込みは無い」）。"""
    if has_fc(raw) or raw_view(raw) is None:
        return {k: raw.get(k) if hasattr(raw, "get") else None for k in FC_KEYS}
    fc = fields_from_raw(raw)
    try:
        for k, v in fc.items():
            raw[k] = v
    except TypeError:
        pass
    return fc


FC_VER = 22          # 生の状態を今の形（v22）に直したしるし（fc_ver 列。v16 で直した行は16・v17〜v19 は17・v20〜v21 は20。
                     # v20 で判定に使う見込みを「所定＋観測した延び」にしたので、17 の行も計算し直す。
                     # v22 で遅れているときの見込みを遅延回復の規則どおりの走りにし、列を4つ足したので、20 の行も計算し直す）
FC_BAND_VER_KEEP = 20   # 【v22】この版以上の環境が書いた帯の履歴（fc_band_ver）は残す（v20・v21 の帯は「所定」の見込みの履歴。上端だけ v22 の目標に直す）


def fc_state(raw):
    """(先行が自列車の次駅を塞いでいるか, 延びたら標準運転で駅間に止められるか信号に抑えられるか〔v17〕, 信号に抑えられない速度の上限)。
    見込みが無い行（停車中・先行なし）は None。"""
    if _num(raw, "is_dwelling") >= 0.5:
        return None
    dep = raw.get("fc_dep_nom") if hasattr(raw, "get") else None
    if dep is None or dep == "":
        return None
    try:
        dep = float(dep)
    except (TypeError, ValueError):
        return None
    if dep != dep:
        return None
    cap = raw.get("fc_cap_max")
    try:
        cap = None if cap is None or cap == "" else float(cap)
        cap = None if cap is not None and cap != cap else cap
    except (TypeError, ValueError):
        cap = None
    held = _num(raw, "fc_held_max", 0.0)
    return dep > 0.0, (_num(raw, "fc_stop_max") > 0.0 or held > HOLD_TOL_S + 1e-9), cap


def std_risk(raw):
    """【v22】標準運転（v_std）で走ったとき、先行に追いついて駅間で止められるか信号に抑えられる見込みか（fc_stop_nom・fc_held_nom）。"""
    return _num(raw, "fc_stop_nom") > 0.0 or _num(raw, "fc_held_nom") > HOLD_TOL_S + 1e-9


def rec_overlap(raw):
    """【2026-11-14 v22・利用者の判断】駅間停車防止と遅延回復が重なり、どちらで走るかを LLM が判断する局面か。
    自列車が遅れていて遅延回復が要り（fc_rec_on）、先行が次駅を塞いでいて、遅延回復の規則どおりの走りでは先行に追いついて
    止められるか信号に抑えられる見込み（判定に使う見込み＝fc_*_max）だが、標準運転（v_std）なら追いつかない見込みのとき。
    標準運転でも追いつくなら駅間停車防止だけ（遅れを取り戻す余地が無い）、遅延回復の走りでも追いつかないなら遅延回復だけ（帯にならない）。"""
    if not hasattr(raw, "get") or _num(raw, "is_dwelling") >= 0.5:
        return False
    upgrade_row_v16(raw)
    if _num(raw, "fc_rec_on") < 0.5:
        return False
    st = fc_state(raw)
    if st is None or not st[0] or not st[1]:
        return False
    return not std_risk(raw)


# =============================================================================
# 【2026-11-02（v17）利用者の判断（案1）】団子運転の帯を先行の状態で続ける（設計メモ §10.74・§10.75）
# 帯に入るのは、先行が自列車の次駅を塞いでいて、延びたら標準運転で止められるか信号に抑えられる見込みのとき（fc_state の2つ目）。
# いったん帯に入ったら、先行が次駅を発車するまで（同じ駅間のあいだ）は、見込みが「抑えられない」に戻っても帯を続け、上端を1秒に
# CFG.FC_BAND_RELAX_KMH ずつ CFG.FC_BAND_TOP_KMH まで緩める。帯の状態は1歩前の帯で決まる（履歴）ので、環境が1歩ごとに band_next で求めて
# 生の状態の fc_band_* の列に書く。列が無い行（v17 より前の学習データ・評価用CSV）は、その行の見込みだけで決める（band_from_raw）。
# =============================================================================
BAND_KEYS = ("fc_band_on", "fc_band_top", "fc_band_low")


def _band_low(top, raw=None):
    """帯の下端[km/h]。今までどおり max(min(FC_BAND_LOW_KMH, 上端−FC_BAND_WIDTH_KMH), 5)。
    【2026-12-15 t32（東西線だけ）】急な勾配の近くでは、力行・惰行（下りは惰行・制動）をそれぞれ CFG.T32_PHASE_S 秒以上続けられる幅まで
    下端を下げる（t32_width。上げることはない・CFG.T32_LOW_FLOOR_KMH より下げない）。raw を渡さなければ今までどおり。"""
    low = max(min(CFG.FC_BAND_LOW_KMH, top - CFG.FC_BAND_WIDTH_KMH), 5.0)
    w = t32_width(raw) if raw is not None else None
    if w is None:
        return low
    return max(min(low, top - w), min(CFG.T32_LOW_FLOOR_KMH, low))


# 【2026-12-15 t32（東西線だけ）・利用者の依頼「先行列車接近時に門前仲町-茅場町間で低速で走るのは良いが何度も加減速をしているのを解決したい」】
# 帯の幅5〜8km/h では ±35‰（隅田川の下）で力行・惰行・制動が2〜4秒ずつ入れ替わっていた（15000系は力行の加速度が大きく、急な勾配では惰行・
# 制動でも速度が速く変わる）。急な勾配の近く（先頭から後ろ T32_BEHIND_KM・前 T32_AHEAD_KM）では、その勾配で速度が最も速く変わるノッチでも
# CFG.T32_PHASE_S 秒続けられる幅に帯を広げる（後ろを見るのは、先頭が急な勾配を出た直後に下端が上がって短い力行が入るのを防ぐため）。
T32_BEHIND_KM = 0.20
T32_AHEAD_KM = 0.05
T32_STEP_KM = 0.01


def _t32_rate_at(x, v):
    """位置 x[km]・速度 v[km/h] での、急な勾配の速度の変わり方の大きい方[km/h/s]（急な勾配でなければ 0）。
    下り（惰行で CFG.T32_STEEP_ACC 以上加速）: max(惰行の加速度, 常用制動 − 惰行の加速度)、上り（惰行で同じだけ減速）: max(惰行の減速度, 力行の加速度)。"""
    ca = float(rsm.coast_accel(x, v))
    if ca >= CFG.T32_STEEP_ACC:
        return max(ca, CFG.T32_BRAKE_DECEL - ca)
    if ca <= -CFG.T32_STEEP_ACC or getattr(CFG, "T32_WIDTH_ALL", False):
        return max(-ca, float(rsm.power_accel(x, v)))      # 上り（T32_WIDTH_ALL ならどの勾配でも）: 惰行で落ちる・力行で上がる
    return 0.0


_T32_CACHE = {}


def t32_width(raw):
    """【t32】急な勾配の近くで帯を広げる幅[km/h]（当たらなければ None）。CFG.T32_STEEP_BAND（東西線・YMULTI_T32≠0）のときだけ。"""
    if not getattr(CFG, "T32_STEEP_BAND", False) or raw is None or not hasattr(raw, "get"):
        return None
    if _num(raw, "is_dwelling") >= 0.5:
        return None
    x = _num(raw, "position", float("nan"))
    if x != x:
        return None
    v = max(_num(raw, "current_speed"), 5.0)
    key = (round(x / T32_STEP_KM), round(v))
    if key in _T32_CACHE:
        rate = _T32_CACHE[key]
    else:
        x0 = key[0] * T32_STEP_KM
        n_b, n_a = int(round(T32_BEHIND_KM / T32_STEP_KM)), int(round(T32_AHEAD_KM / T32_STEP_KM))
        rate = max(_t32_rate_at(x0 + i * T32_STEP_KM, float(key[1])) for i in range(-n_b, n_a + 1))
        if len(_T32_CACHE) > 200000:
            _T32_CACHE.clear()
        _T32_CACHE[key] = rate
    if rate <= 0.0:
        return None
    return max(float(CFG.FC_BAND_WIDTH_KMH), float(CFG.T32_PHASE_S) * rate)


def t32_steep_down_here(raw):
    """【t32】先頭が急な下り（惰行で CFG.T32_STEEP_ACC 以上加速する）にいるか（帯の規則の「下端まで制動を続ける」「下端より遅くても惰行で上がる」に使う）。"""
    if not getattr(CFG, "T32_STEEP_BAND", False) or not hasattr(raw, "get") or _num(raw, "is_dwelling") >= 0.5:
        return False
    return _num(raw, "coast_accel") >= CFG.T32_STEEP_ACC


def forward_stopped_at_next(raw):
    """【v22】先行が自列車の次駅に止まっている（着いて、まだ発車していない）か。走行中で先行がいる行だけ True になりうる。"""
    if not hasattr(raw, "get") or _num(raw, "is_dwelling") >= 0.5:
        return False
    if str(raw.get("forward_departed_next", "") or "") == "発車済み":
        return False
    exist, fdist, fv = _forward_from_info(raw.get("forward_info", ""))
    if not exist:
        return False
    if _num(raw, "forward_dwell_elapsed") > 0.0:
        return True
    sec = int(_num(raw, "section", 0.0))
    st = _stations()
    if sec + 1 >= len(st):
        return False
    P = st[sec + 1]
    x = _num(raw, "position", float("nan"))
    if x != x:
        x = P - _num(raw, "dist_to_next_station") / 1000.0
    return fv < 1.0 and abs(x + fdist / 1000.0 - P) <= 0.010


def band_near(raw):
    """【v22】先行の停止限界まで CFG.FC_BAND_NEAR_M 以内に近づいているか（先行が自列車の次駅をまだ発車していないときだけ）。"""
    if not hasattr(raw, "get") or _num(raw, "is_dwelling") >= 0.5:
        return False
    if str(raw.get("forward_departed_next", "") or "") == "発車済み":
        return False
    exist, _fdist, _fv = _forward_from_info(raw.get("forward_info", ""))
    if not exist:
        return False
    return _num(raw, "dist_to_stop_limit", 1e9) <= CFG.FC_BAND_NEAR_M


def dispatch_go_band(raw):
    """【2026-11-16 v24・利用者の判断】「出発してよい」と判断した指令（運転調整など）の当該駅が自列車の次駅で、先行がまだ当該駅を発車していないか
    （走行中で先行がいる行だけ True になりうる）。このあいだは駅間停車の見込みによらず団子運転の帯で走る（運転再開までの時間は分からないので、
    先行に近づきすぎないよう速度を抑えておく。CFG.DISPATCH_GO_BAND）。判断は rule_reward_ymulti.dispatch_judgment（LLM が指令の内容から判断した控え）。"""
    if not getattr(CFG, "DISPATCH_GO_BAND", False) or not hasattr(raw, "get"):
        return False
    if _num(raw, "is_dwelling") >= 0.5:
        return False
    if str(raw.get("forward_departed_next", "") or "") == "発車済み":
        return False
    if not _forward_from_info(raw.get("forward_info", ""))[0]:
        return False
    import rule_reward_ymulti as RR            # rule_reward_ymulti がこのモジュールを読み込むので、使うときに読む
    return RR.dispatch_judgment(raw) == "出発してよい"


def band_target_top(raw):
    """【2026-11-14 v22・利用者の判断】団子運転の帯の上端の目標[km/h]。今までどおり CFG.FC_BAND_TOP_KMH（50km/h）。ただし先行が自列車の次駅に
    止まっている（まだ発車していない）か、先行の停止限界まで CFG.FC_BAND_NEAR_M（300m）以内に近づいているときは CFG.FC_BAND_TOP_NEAR_KMH（45km/h）。
    帯の上端は min(この目標, 信号に抑えられない速度の上限)（最初の加速も、下端まで落ちたあとの再力行も同じ上端）。"""
    if forward_stopped_at_next(raw) or band_near(raw):
        return float(CFG.FC_BAND_TOP_NEAR_KMH)
    return float(CFG.FC_BAND_TOP_KMH)


def band_next(raw, prev, t, section):
    """1歩前の帯 prev（この関数の戻り値。None＝まだ無い）と今の状態の見込みから、今の帯を求める。

    戻り値 {"t", "section", "on", "top", "low", "risk"}（帯でなければ on=False・top=low=None）。risk は今の見込みで抑えられるか。
    【v22】上端の目標は band_target_top（50km/h・先行が次駅に止まっているか停止限界まで300m 以内なら45km/h）。
    【2026-11-16 v24】「出発してよい」と判断した指令の先行がまだ当該駅（次駅）を発車していなければ（dispatch_go_band）、見込みで抑えられなくても帯に入る
    （上端は目標の値。見込みで抑えられるようになったら、今までどおり上限で抑える）。"""
    st = fc_state(raw)
    go = dispatch_go_band(raw)
    blocking = bool(st is not None and st[0]) or go
    risk = bool(st is not None and st[0] and st[1])
    cap = st[2] if (st is not None and st[2] is not None) else None
    target = band_target_top(raw)
    on = bool(prev is not None and prev.get("on") and blocking and prev.get("section") == section)
    dt = max(0.0, float(t) - float(prev["t"])) if prev is not None else 0.0
    top = prev.get("top") if (prev is not None and prev.get("on")) else None
    if risk:
        on = True
        top = min(target, cap) if cap is not None else 0.0
    elif on:
        top = min(target, (top if top is not None else target) + CFG.FC_BAND_RELAX_KMH * dt)
    elif go:
        on = True
        top = target
    if not on:
        return {"t": float(t), "section": section, "on": False, "top": None, "low": None, "risk": risk}
    return {"t": float(t), "section": section, "on": True, "top": float(top), "low": _band_low(float(top), raw), "risk": risk}


def write_band(raw, band):
    """帯の状態を生の状態の列に書く（帯でなければ fc_band_on=0・上端と下端は空）。"""
    try:
        raw["fc_band_on"] = 1.0 if band and band.get("on") else 0.0
        raw["fc_band_top"] = band["top"] if band and band.get("on") else None
        raw["fc_band_low"] = band["low"] if band and band.get("on") else None
        raw["fc_band_ver"] = float(FC_VER)       # 【v20】どの見込みの履歴で決めた帯か（upgrade_row_v16 が前の形の帯を消すのに使う）
    except TypeError:
        pass
    return raw


def has_band(raw):
    """行に帯の状態（fc_band_on）が書かれているか（環境が v17 で書いた行）。"""
    if not hasattr(raw, "get"):
        return False
    v = raw.get("fc_band_on", None)
    if v is None or v == "":
        return False
    try:
        return float(v) == float(v)
    except (TypeError, ValueError):
        return False


def _go_band_range(raw, st, risk):
    """【v24】帯の履歴が無い行の「指令で出発したあとの帯」の (下端, 上端)。上端は目標の値（見込みで抑えられれば上限で抑えた値）。"""
    target = band_target_top(raw)
    cap = st[2] if (st is not None and st[2] is not None) else None
    if risk:
        top = min(target, cap) if cap is not None else 0.0
    else:
        top = target
    return _band_low(top, raw), top


def band_from_raw(raw):
    """この行の帯 (帯か, 下端, 上端, 今の見込みで抑えられるか)。帯の列が無い行はその行の見込みだけで決める（v17 の帯を続ける前と同じ）。
    停車中・先行がいない行は (False, None, None, False)。
    【2026-11-16 v24】「出発してよい」と判断した指令の先行がまだ当該駅を発車していない行（dispatch_go_band）は、帯の列が「帯でない」でも
    （v23 までの環境が書いた行・列が無い行）帯とする（上端は目標の値。見込みで抑えられれば上限で抑えた値。v24 の環境はこの帯を書く）。"""
    st = fc_state(raw)
    risk = bool(st is not None and st[0] and st[1])
    if has_band(raw):
        if _num(raw, "fc_band_on") < 0.5 or st is None:
            if dispatch_go_band(raw):
                return (True,) + _go_band_range(raw, st, risk) + (risk,)
            return False, None, None, risk
        top = _num(raw, "fc_band_top", band_target_top(raw))
        low = _num(raw, "fc_band_low", _band_low(top))
        if getattr(CFG, "T32_STEEP_BAND", False):
            low = _band_low(top, raw)         # 【t32】下端は上端と勾配から決め直す（t32 より前の環境が書いた行も同じ下端になる）
        return True, low, top, risk
    if not risk:
        if dispatch_go_band(raw):
            return (True,) + _go_band_range(raw, st, risk) + (False,)
        return False, None, None, False
    cap = st[2]
    top = min(band_target_top(raw), cap) if cap is not None else 0.0
    return True, _band_low(top, raw), top, True


def v16_signal_free_speed(raw, old):
    """v16・v17 の見込みの上限（signal_free_speed の列に入れる値。プロンプトでは v16「止められない速度の上限」・v17「信号に抑えられない速度の上限」）。

    先行が次駅を塞いでいて延びたら止められる・抑えられる → 上限（どの速度でも抑えられるなら None＝「なし」）、それ以外 → 線路条件の制限速度（上限なし）。
    見込みが無い行（停車中・先行なし）は v15 までの値（old）のまま。v15 までの現示回避速度は、先行の発車後の加速を遅く見積もり、
    まだ走っている先行も駅に止まっているとみなすので、止められない場面でも低く出ていた（「標準運転で止まる」の適合率0.28。§10.68）。
    """
    st = fc_state(raw)
    if st is None:
        return old
    blocking, stop, cap = st
    if not blocking or not stop:
        return _num(raw, "speed_limit", 70.0) or 70.0
    if cap is None or cap <= CFG.FC_UNAVOIDABLE_CAP_KMH:
        return None
    return cap


def is_v16(raw):
    """今の形（v22）に直し済みか（名前は v16 のまま）。"""
    return _num(raw, "fc_ver", 0.0) >= FC_VER


def migrate_band(raw):
    """【v22】v20・v21 の環境が書いた帯の列を、v22 の見込み（遅れていれば遅延回復の走り）と上端の目標（band_target_top）で直す。
    行の中だけで決める（band_next の「1歩前の帯」の代わりにこの行の帯を使う・上端を緩める分は数えない）:
    今の見込みで抑えられる → 帯（上端＝min(目標, 上限)）、帯だった行で先行がまだ次駅を塞いでいる → 帯を続ける（上端＝min(目標, 書いてあった上端)）、それ以外 → 帯でない。"""
    st = fc_state(raw)
    blocking = bool(st is not None and st[0])
    risk = bool(st is not None and st[0] and st[1])
    target = band_target_top(raw)
    if risk:
        cap = st[2]
        top = min(target, cap) if cap is not None else 0.0
        band = {"on": True, "top": float(top), "low": _band_low(float(top), raw)}
    elif _num(raw, "fc_band_on") >= 0.5 and blocking:
        top = min(target, _num(raw, "fc_band_top", target))
        band = {"on": True, "top": float(top), "low": _band_low(float(top), raw)}
    else:
        band = {"on": False}
    return write_band(raw, band)


def upgrade_row_v16(raw):
    """生の状態を今の形（v22）に直す（fc_* の列を計算して書き、signal_free_speed を見込みの上限に置き換え、v15 までの値を
    signal_free_speed_v15 に残す）。環境は毎歩これを呼ぶ。v19 までの学習データ・評価用CSVの行もこれで直す（直し済みなら何もしない）。
    v16 で直した行（fc_ver=16）は、signal_free_speed がすでに v16 の上限なので、v15 までの値は signal_free_speed_v15 から取る。
    書き込めない行（読み取り専用）なら何もしない。"""
    if is_v16(raw):
        return raw
    try:
        old = raw.get("signal_free_speed_v15") if _num(raw, "fc_ver", 0.0) >= 16.0 else raw.get("signal_free_speed")
        if old is not None and old != "":
            try:
                old = float(old)
                old = None if old != old else old
            except (TypeError, ValueError):
                old = None
        else:
            old = None
        fc = fields_from_raw(raw)
        for k, v in fc.items():
            raw[k] = v
        raw["signal_free_speed_v15"] = old
        raw["signal_free_speed"] = v16_signal_free_speed(raw, old)
        # 【v20】v19 までの環境が書いた帯（fc_band_*）は「最大」の見込みの履歴で決まっているので消す（その行の見込みだけで帯を決める〔band_from_raw〕）。
        # v20 の環境が書いた帯には fc_band_ver（=20）が付いているので残す（fc_ver を外して見込みを計算し直すときも履歴は今の見込みのまま）。
        # 環境はこの関数のあとで今の見込みの履歴から帯を書き直す（_apply_band）
        # 【v22】v20・v21 の環境が書いた帯（fc_band_ver が FC_BAND_VER_KEEP 以上 FC_VER 未満）は消さずに、v22 の見込み・上端の目標で直す（migrate_band）
        bver = _num(raw, "fc_band_ver", 0.0)
        if bver < FC_BAND_VER_KEEP:
            for k in BAND_KEYS:
                if k in raw:
                    raw[k] = None
        raw["fc_ver"] = float(FC_VER)
        if FC_BAND_VER_KEEP <= bver < FC_VER and has_band(raw):
            migrate_band(raw)
    except TypeError:
        pass
    return raw


def summary(env):
    """プロンプトの欄やログに使う見込みの一式（所定・最大・追加20秒）。"""
    out = {}
    for how in HOWS:
        f = forecast(env, how)
        out[how] = {**f, "上限": stop_free_cap(env, how) if risk(f) else None}
        if out[how]["上限"] is not None:
            out[how]["上限で着"] = forecast(env, how, cap=out[how]["上限"])["着"]
    return out


if __name__ == "__main__":
    import io
    import contextlib
    import check_reward_sanity_ymulti as S
    import environment_ymulti as E
    with contextlib.redirect_stdout(io.StringIO()):
        env = E.EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode="rough")
    for sname, kw in S.SLOWFWD_SCENARIOS:
        env.reset(**kw)
        st, pol = {"braking": False}, S.follow()
        print(sname)
        for i in range(600):
            a = S.apply_forbid(env, st, pol(env, st))
            _, _, done = env.step(a)
            if done:
                break
            if env.is_dwelling or env.fowerd_train is None or env.forward_clear_remaining_time <= 0 or int(env.t) % 25:
                continue
            sm = summary(env)
            print(f"  t={env.t:.0f} 区間{env.section} {env.speed:.0f}km/h | "
                  + " | ".join(f"{h}: 停車{sm[h]['停車秒']:.0f}秒・上限{'—' if sm[h]['上限'] is None else round(sm[h]['上限'])}"
                               for h in HOWS))
