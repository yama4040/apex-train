# -*- coding: utf-8 -*-
"""
評価済みの行を、**ノッチ履歴の記録順を直した環境**（2026-10-09）で作り直し、切り替えた瞬間の行を見分ける
（設計メモ §10.30）。

背景
    environment_ymulti は 2026-10-09 まで、状態を記録してからノッチの履歴を更新していた。そのため
    ノッチを切り替えた瞬間の行は「現在のノッチ・継続時間・直前のノッチ」が1つずれ、
    「力行25秒 → 惰行に切替」の歩が「惰行中・継続25秒・直前ブレーキ」と記録されていた。
    LLM はこれを「惰行を25秒続けている」と読んで評価したので、**切り替えた瞬間の行のラベルは使えない**。
    継続中の行は、継続時間が1歩ぶん（1秒・駅手前0.1秒）短く出ていただけなので、ラベルはそのまま使う。

作り直せる行（識別子 run_id から走らせ方が分かる）
    汎用CSV      "{方策}__{停車方策}__{シナリオ}"         generate_eval_csv_ymulti.py の走行をもう一度走らせ、
                                                        同じ時刻・位置の歩を探す
    DQNの走行    "{run}__c{サイクル}__ci{ケース}__k{歩}__{C/P/B}"  走行ログの操作列で歩 k まで再生し、その歩で C/P/B
    標準運転の組  "standard__{場面}__off{ずれ}__k{歩}__{C/P/B}"   標準運転で歩 k まで走り、その歩で C/P/B
    （先頭の "05__" などの番号は評価し直しのときに付けたもので、外して読む）
作り直せない行（旧世代のデータなど）は、「直前と同じノッチ」と記録されている行だけが切り替えの瞬間と確定する。

駅停車中の行は作り直さなくても直せる（停車中の操作は待機と発車だけなので）。
    発車の行   継続時間 ← 1秒、直前のノッチ ← ブレーキ、直前の継続時間 ← もとの継続時間
    待機の行   継続時間 ← もとの継続時間 + 1秒
    停車中の評価基準は継続時間・直前のノッチを使わないので、ラベルはそのまま使える。

使い方:
    uv run python replay_states_ymulti.py          # 学習に使う評価済みの行を作り直して控えを書く
                                                   # → notch_fix_ymulti/replay_cache.csv
"""
import os
import re
import io
import json
import contextlib

import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf
import standard_policy_ymulti as SP
from actions import Actions

CACHE_DIR = "notch_fix_ymulti"
CACHE_PATH = os.path.join(CACHE_DIR, "replay_cache.csv")
KEY_COLS = ["source_file", "run_id", "time"]
NOTCH = {"惰行中": int(Actions.coasting), "力行（加速）中": int(Actions.acceleration),
         "ブレーキ（減速）中": int(Actions.deceleration)}
TAG2NOTCH = {"C": int(Actions.coasting), "P": int(Actions.acceleration), "B": int(Actions.deceleration)}
_PREFIX = re.compile(r"^(\d\d__)+")
_DQN = re.compile(r"^(?P<run>\d{14}(?:_split)?)__c(?P<c>\d+)__ci(?P<ci>\d+)__k(?P<k>\d+)__(?P<tag>[CPB])$")
_STD = re.compile(r"^standard__(?P<scn>.+?)__off(?P<off>[+-]?\d+)__k(?P<k>\d+)__(?P<tag>[CPB])$")


# =============================================================================
# 判定の共通部品（refresh・評価し直しのCSV作りから使う）
# =============================================================================
def _t(x):
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return str(x)


def keys_of(d):
    """(source_file, run_id, 時刻を小数4桁にそろえた文字列) のキーの並び（読み込み方による書式の差を吸収する）。"""
    sf = d["source_file"].astype(str) if "source_file" in d else pd.Series("", index=d.index)
    return list(zip(sf, d["run_id"].astype(str), d["time"].map(_t)))


def definite_switch(d):
    """直前と同じノッチと記録されている走行中の行（旧い記録順では切り替えた瞬間としか起こらない）。"""
    run = pd.to_numeric(d["is_dwelling"], errors="coerce").fillna(0) < 0.5
    return run & (d["current_notch"].astype(str).str[:2] == d["prev_notch"].astype(str).str[:2])


def patch_dwell_history(d):
    """駅停車中の行の継続時間・直前のノッチを、直した記録順の値に置き換える（ラベルは変えない）。"""
    d = d.copy()
    dw = pd.to_numeric(d["is_dwelling"], errors="coerce").fillna(0) >= 0.5
    hold = pd.to_numeric(d["holding_time"], errors="coerce")
    dep = dw & d["current_notch"].astype(str).str.startswith("力行")
    wait = dw & ~dep
    d.loc[dep, "prev_notch_duration"] = hold[dep]
    d.loc[dep, "prev_notch"] = "ブレーキ（減速）"
    d.loc[dep, "holding_time"] = CFG.DWELL_TIME_STEP
    d.loc[wait, "holding_time"] = hold[wait] + CFG.DWELL_TIME_STEP
    return d


def load_cache():
    """作り直しの控え（無ければ None）。キーは (source_file, run_id, time) の文字列。"""
    if not os.path.exists(CACHE_PATH):
        return None
    c = pd.read_csv(CACHE_PATH, low_memory=False, encoding="utf-8-sig", dtype={k: str for k in KEY_COLS},
                    keep_default_na=False)
    c["time"] = c["time"].map(_t)
    return c.set_index(KEY_COLS)


def switch_status(d, cache):
    """各行の扱いを返す: 'switch'（作り直した結果、切り替えの瞬間）／'switch_unfixable'（作り直せないが確定）／
    'triplet'（3ノッチの組・作り直して評価し直す）／'ok'（継続中・停車中など、そのまま使える）。"""
    st = pd.Series("ok", index=d.index)
    run = pd.to_numeric(d["is_dwelling"], errors="coerce").fillna(0) < 0.5
    keys = keys_of(d)
    ok = pd.Series(False, index=d.index)
    sw = pd.Series(False, index=d.index)
    if cache is not None:
        idx = cache.index
        hit = pd.Series([k in idx for k in keys], index=d.index)
        if hit.any():
            sub = cache.loc[[k for k, h in zip(keys, hit) if h]]
            ok[hit] = (sub["replay_ok"].astype(str) == "1").values
            sw[hit] = (sub["is_switch"].astype(str) == "1").values
    trip = run & d["run_id"].astype(str).str.contains(r"__[CPB]$", regex=True) & ok
    st[run & ok & sw] = "switch"
    st[trip] = "triplet"
    st[run & ~ok & definite_switch(d)] = "switch_unfixable"
    return st


# =============================================================================
# 作り直し
# =============================================================================
def parse_run_id(rid):
    """run_id から走らせ方を読む。分からなければ None。"""
    import generate_eval_csv_ymulti as G
    base = _PREFIX.sub("", str(rid))
    m = _DQN.match(base)
    if m:
        return ("dqn", m["run"], int(m["c"]), int(m["ci"]), int(m["k"]), m["tag"])
    m = _STD.match(base)
    if m:
        return ("standard", m["scn"], float(m["off"]), int(m["k"]), m["tag"])
    parts = base.split("__")
    if len(parts) == 3 and parts[0] in G.RUNNING_POLICIES and parts[1] in G.DWELL_KINDS:
        return ("generic", parts[0], parts[1], parts[2])
    return None


def _new_env():
    from environment_ymulti import EnvironmentYMulti
    with contextlib.redirect_stdout(io.StringIO()):
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule")


def replay_generic(env, pname, kind, sname, scenarios):
    """汎用CSVの走行をもう一度走らせ、各歩の (時刻, 位置, 速度, 直前の操作, 操作, 生の状態) を返す。"""
    import generate_eval_csv_ymulti as G
    fn, _ = G.RUNNING_POLICIES[pname]
    prm = {}
    if pname == "coast_early":
        prm = {"coast_shift": -0.15}
    elif pname == "coast_late":
        prm = {"coast_shift": +0.10}
    env.reset(**scenarios[sname])
    steps, done, n = [], False, 0
    while not done and n < 9000:
        a = G.dwell_action(env, kind) if env.is_dwelling else fn(env, prm)
        forb = env.forbidden_action
        if forb[a]:
            allowed = [i for i, f in enumerate(forb) if not f]
            a = G.BRK if (env.is_dwelling and G.BRK in allowed) else allowed[0]
        pre = int(env.pre_action)
        _s, _r, done = env.step(a)
        r = dict(env.last_raw_state)
        steps.append((float(r["time"]), float(r["position"]), float(r["current_speed"]), pre, int(a), r))
        n += 1
    return steps


def replay_dqn(env, run, c, ci, targets):
    """DQNの走行ログを再生し、targets {k: [tag,...]} の各歩で C/P/B を1歩進めた生の状態を返す。"""
    p = os.path.join("data_ymulti", run, f"{c}_{ci}.csv")
    mp = p[:-4] + "_meta.json"
    if not (os.path.exists(p) and os.path.exists(mp)):
        return {}
    meta = json.load(open(mp, encoding="utf-8"))
    log = pd.read_csv(p, low_memory=False)
    env.reset(**meta.get("kw", {}))
    out, last = {}, max(targets)
    for k, row in enumerate(log.itertuples(index=False)):
        if k > last:
            break
        act = NOTCH[row.current_notch]
        if k in targets:
            snap = env.snapshot()
            pre = int(env.pre_action)
            for tag in targets[k]:
                env.restore(snap)
                env.step(TAG2NOTCH[tag])
                out[(k, tag)] = (pre, dict(env.last_raw_state))
            env.restore(snap)
        env.step(act)
        if abs(env.last_raw_state["position"] - row.position) > 1e-6:
            break                     # 走行ログと一致しなくなったら、それ以降は作り直さない
    return out


def replay_standard(env, scn, off, targets):
    """標準運転（v_std + off）で走り、targets {k: [tag,...]} の各歩で C/P/B を1歩進めた生の状態を返す。"""
    import generate_eval_csv_standard_ymulti as GS
    kw = dict(GS.SCENARIOS).get(scn)
    if kw is None:
        return {}
    env.reset(**kw)
    st, out, last = {}, {}, max(targets)
    for k in range(last + 1):
        a_ = SP.safe(env, SP.follow_action(env, st, off))
        if k in targets:
            snap = env.snapshot()
            pre = int(env.pre_action)
            for tag in targets[k]:
                env.restore(snap)
                env.step(TAG2NOTCH[tag])
                out[(k, tag)] = (pre, dict(env.last_raw_state))
            env.restore(snap)
        env.step(a_)
    return out


def _changed(old, new):
    """もとの行と直した行で、直前のノッチ・継続時間が「1歩ぶんのずれ」を超えて変わったか（＝切り替えの瞬間）。

    継続中の歩は継続時間が1歩ぶん（dt）長くなるだけ。発車直後の最初の歩は、旧い記録順でも
    発車の歩で先に数えていたので値が同じになる。それ以外の違いは切り替えの瞬間に限られる。
    """
    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")
    if str(old.get("prev_notch", ""))[:2] != str(new.get("prev_notch", ""))[:2]:
        return 1
    # 直前の継続時間も1歩ぶんまでは同じとみなす（旧い記録順では駅を発車した歩も力行に数えていたので、
    # 発車後の最初の力行の長さが1秒長く出る。意味は同じでラベルはそのまま使える）
    if abs(f(old.get("prev_notch_duration")) - f(new.get("prev_notch_duration"))) > 1.0 + 1e-3:
        return 1
    dh = f(new.get("holding_time")) - f(old.get("holding_time"))
    return int(not (-1e-3 <= dh <= 1.0 + 1e-3))


def build_cache(frames):
    """評価済みの行（DataFrame の並び）を作り直して控えを作る。"""
    import generate_eval_csv_ymulti as G
    scenarios = dict(G.build_scenarios())
    rows = pd.concat(frames, ignore_index=True)
    rows = rows.drop_duplicates(KEY_COLS)
    plan = {"generic": {}, "dqn": {}, "standard": {}}
    for i, r in rows.iterrows():
        p = parse_run_id(r["run_id"])
        if p is None:
            continue
        if p[0] == "generic":
            if p[3] in scenarios:
                plan["generic"].setdefault(p[1:], []).append(i)
        elif p[0] == "dqn":
            plan["dqn"].setdefault(p[1:4], {}).setdefault(p[4], []).append((p[5], i))
        else:
            plan["standard"].setdefault(p[1:3], {}).setdefault(p[3], []).append((p[4], i))
    env = _new_env()
    res = {}                                   # 行番号 -> (ok, is_switch, raw)
    n_ep = len(plan["generic"]) + len(plan["dqn"]) + len(plan["standard"])
    done_ep = 0
    for (pname, kind, sname), idx in plan["generic"].items():
        steps = replay_generic(env, pname, kind, sname, scenarios)
        tarr = np.array([s[0] for s in steps])
        for i in idx:
            r = rows.loc[i]
            t, pos = float(r["time"]), float(r["position"])
            j = np.where(np.abs(tarr - t) < 1e-3)[0]
            j = [x for x in j if abs(steps[x][1] - pos) < 6e-4]
            if j:
                s = steps[j[0]]
                res[i] = (1, _changed(r, s[5]), s[5])
        done_ep += 1
        if done_ep % 50 == 0:
            print(f"  作り直し {done_ep}/{n_ep} 走行")
    for (run, c, ci), ks in plan["dqn"].items():
        out = replay_dqn(env, run, c, ci, {k: [t for t, _ in v] for k, v in ks.items()})
        for k, v in ks.items():
            for tag, i in v:
                if (k, tag) in out:
                    pre, raw = out[(k, tag)]
                    res[i] = (1, _changed(rows.loc[i], raw), raw)
        done_ep += 1
    for (scn, off), ks in plan["standard"].items():
        out = replay_standard(env, scn, off, {k: [t for t, _ in v] for k, v in ks.items()})
        for k, v in ks.items():
            for tag, i in v:
                if (k, tag) in out:
                    pre, raw = out[(k, tag)]
                    res[i] = (1, _changed(rows.loc[i], raw), raw)
        done_ep += 1
    # 控えを書く（キーは元の行の文字列のまま。生の状態は直した環境の値）
    recs = []
    for i, r in rows.iterrows():
        rec = {"source_file": str(r.get("source_file", "")), "run_id": str(r["run_id"]), "time": _t(r["time"])}
        p = parse_run_id(r["run_id"])
        rec["replay_kind"] = p[0] if p else "なし"
        if i in res:
            ok, sw, raw = res[i]
            rec["replay_ok"], rec["is_switch"] = 1, sw
            for c in rf.RAW_COLS:
                if c not in KEY_COLS and c not in rf.LLM_OUTPUT_COLS:
                    rec["new__" + c] = raw.get(c, "")
        else:
            rec["replay_ok"], rec["is_switch"] = 0, ""
        recs.append(rec)
    out = pd.DataFrame(recs)
    os.makedirs(CACHE_DIR, exist_ok=True)
    out.to_csv(CACHE_PATH, index=False, encoding="utf-8-sig")
    return out


def refresh_flags():
    """控えの「切り替えの瞬間か」を、元の行と控えの値から判定し直す（作り直しはやり直さない）。"""
    from refresh_train_data_ymulti import SOURCES, source_files
    c = pd.read_csv(CACHE_PATH, low_memory=False, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    old = {}
    for src, _gen in SOURCES:
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", dtype=str, keep_default_na=False)
            for k, r in zip(keys_of(d), d.to_dict("records")):
                old[k] = r
    n0 = int((c["is_switch"] == "1").sum())
    flags = []
    for r in c.to_dict("records"):
        if r["replay_ok"] != "1":
            flags.append("")
            continue
        o = old.get((r["source_file"], r["run_id"], _t(r["time"])))
        new = {k[5:]: v for k, v in r.items() if k.startswith("new__")}
        flags.append(str(_changed(o, new)) if o is not None else r["is_switch"])
    c["is_switch"] = flags
    c.to_csv(CACHE_PATH, index=False, encoding="utf-8-sig")
    print(f"切り替えの瞬間と判定した行 {n0} → {int((c['is_switch'] == '1').sum())}")


def main():
    import sys
    if "--refresh-flags" in sys.argv:
        refresh_flags()
        return
    from refresh_train_data_ymulti import SOURCES, source_files
    frames = []
    for src, _gen in SOURCES:
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", dtype={k: str for k in KEY_COLS},
                            keep_default_na=False)
            frames.append(d)
    out = build_cache(frames)
    run = out["replay_kind"] != "なし"
    print(f"\n評価済みの行 {len(out):,}（重複を除く）")
    for k, g in out.groupby("replay_kind"):
        okn = int((g["replay_ok"] == 1).sum())
        swn = int((g["is_switch"].astype(str) == "1").sum())
        print(f"  {k:9s} {len(g):5d} 行 → 作り直せた {okn:5d} 行（うち切り替えの瞬間 {swn}）")
    print(f"→ {CACHE_PATH}")


if __name__ == "__main__":
    main()
