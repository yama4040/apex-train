# -*- coding: utf-8 -*-
"""
【試作・2026-10-30】駅間停車の見込み（先行列車の動きを見積もり、自列車を先に走らせる）。設計メモ §10.68・§10.69。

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
    SF.stop_free_cap(env, "最大")            # 止まらない最大の速度[km/h]（標準運転でも止まらなければ None）

単体実行で、先行の団子のテストケースを標準運転で走らせながら見込みを表示する:
    uv run python stop_forecast_ymulti.py
"""
import config_ymulti as CFG
import required_speed_ymulti as rsm
import environment_ymulti as E

DT = 1.0                     # 見積もりの刻み[s]
FWD_TOP_KMH = 55.0           # 発車した先行が加速する上限の目安[km/h]
FWD_CRAWL_KMH = 15.0         # 走っている先行の速度がこれより遅いときも、この速度で駅へ向かうとみる
GUARD_M = 5.0                # 停止限界の手前の余裕[m]（環境の CBTC の先読みと同じ程度）
STD_DWELL = CFG.STD_DWELL    # 標準停車 30秒
WORST_DWELL = CFG.STD_DWELL + 30.0          # 突発的な遅延の上限（30秒）まで止まる＝60秒
USER_OVER_TRIGGER_S = 5.0    # 利用者の目安: 標準停車をこの秒数超えたら
USER_EXTRA_S = 20.0          # 追加でこの秒数（ドアの再開閉）かかる
HOWS = ("所定", "最大", "追加20秒")


def _planned_dwell(env, how):
    """先行が次駅に着く前の、次駅での停車の見込み[s]。"""
    delayed = getattr(env, "forward_train_delay", 0.0) >= E.DELAY_DWELL_THRESHOLD_S
    dwell = E.ASSUMED_DELAYED_DWELL_S if delayed else STD_DWELL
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
        return max(env.forward_clear_remaining_time, WORST_DWELL - el)
    # 追加20秒
    planned = STD_DWELL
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
    if xf >= P + 0.002:                                  # 次駅を発車済み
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

    def pos(tt, path=path, t_arr=t_arr, t_dep=t_dep):
        if tt < t_arr:
            return path[min(int(tt / DT), len(path) - 1)]
        if tt < t_dep:
            return P
        return _after_departure(tt - t_dep, P, 0.0)
    return pos, t_dep


def forecast(env, how="所定", cap=None, horizon=480.0, brake_above_cap=True):
    """自列車を今の状態から標準運転（cap があれば min(v_std, cap)。cap+3km/h を超えたら制動で落とす。brake_above_cap=False なら惰行だけで落とす）で
    走らせた見積もり。

    戻り値 {"停車秒": 駅間で止められる秒, "抑え秒": CBTC で制動させられる秒, "着": 次駅に着くまでの秒, "発車まで": 先行の発車の見込み}
    """
    fpos, t_dep = forward_plan(env, how)
    P = env.arrival_station["position"]
    bc = rsm.get_brake_curve(P)
    x, v, t = env.position, env.speed, 0.0
    held = stopped = 0.0
    sec = env.section
    braking = False
    while t < horizon:
        if x >= P - 0.0005 and v <= 0.5:
            break
        tgt = max(env.v_std_table.v_std(sec, x), 8.0)
        if cap is not None:
            tgt = min(tgt, cap)
        cb = False
        if fpos is not None:
            lim = fpos(t) - CFG.CBTC_HEAD_MARGIN_KM          # 停止限界
            if lim < P + 0.001:
                need = rsm.moving_stop_distance_m(v, x)
                cb = (lim - x) * 1000.0 - need <= GUARD_M + v / 3.6 * DT
        if braking or v >= bc.speed_at(x) - 0.2:
            braking = True
            a = rsm.brake_accel(x, v)
        elif cb:
            a = rsm.brake_accel(x, v)
            held += DT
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
    return {"停車秒": stopped, "抑え秒": held, "着": t, "発車まで": t_dep}


def stop_free_cap(env, how="最大", lo=5.0, hi=70.0, iters=8):
    """駅間で止められない（停車秒0）最大の速度[km/h]。標準運転で止まらなければ None。止まらない速度が無ければ lo。"""
    if forecast(env, how)["停車秒"] <= 0.0:
        return None
    best = lo
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        if forecast(env, how, cap=mid)["停車秒"] <= 0.0:
            best, lo = mid, mid
        else:
            hi = mid
    return best


def coast_enough(env, how, cap):
    """今が上限より速いとき、制動を使わず惰行だけで上限まで落としても（そのあとは上限で走る）駅間で止められないか。"""
    if cap is None or env.speed <= cap:
        return True
    return forecast(env, how, cap=cap, brake_above_cap=False)["停車秒"] <= 0.0


def summary(env):
    """プロンプトの欄やログに使う見込みの一式（所定・最大・追加20秒）。"""
    out = {}
    for how in HOWS:
        f = forecast(env, how)
        out[how] = {**f, "上限": stop_free_cap(env, how) if f["停車秒"] > 0.0 else None}
        if out[how]["上限"] is not None:
            out[how]["上限で着"] = forecast(env, how, cap=out[how]["上限"])["着"]
    return out


if __name__ == "__main__":
    import io
    import contextlib
    import check_reward_sanity_ymulti as S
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
