# -*- coding: utf-8 -*-
"""
東西線 t28 の LLM 評価用CSV（2026-12-04・利用者の依頼「追加で必要と思われる LLM 評価用データを調査し、出力してください。最大3000行」・
docs_東西線_設計.md §8.4）。

【2026-12-04 夜】t29 で作り直す: t28 に v31（先行の遅れを観測していなければ、駅の発車判断の状況②③でも状況①＝駅で備えて待たない。
rule_reward_ymulti.station_hold_relaxed）を足した版。区分に「停車・備えなし」「停車・遅れを観測」、基準変更に v31 の行を足した。
古い版（比べる相手）は t27＝t28・v31 の切り替えをすべて外した規則。
t28（東西線）: ①発車直後の20秒も通常運転では標準運転曲線に従う（rule_reward_ymulti.std_follow_departure_values）
              ②山形 v28（間隔調整のために発車予定を過ぎて駅に留まったら、乖離が −10秒を上回るまで留まる。留まり始めは東西線の37秒）
              ③山形 v29（駅間停車防止と遅延回復が重なる局面は駅間停車防止〔団子運転の帯〕を優先する）
あわせて、東西線のマルチのシミュレータ（2026-12-04 に東西線へ広げた）で生きた先行・後続を見ながら走る状態を足す
（これまでの東西線の評価は単独の環境〔走行表の先行・後続モデル〕の状態だけ）。

作り:
  1. 状態を集める: マルチのシミュレータ（東西線・乖離の標準は ma）で、協調のテスト（MT_00〜MT_34）と学習のエピソード
     （ma_scenarios_ymulti.sample_train_episode_tozai）を、全列車 規則どおり（t28）・全列車 t27 の規則どおり（t28 の変更を外した運転）・
     全列車 ATO で走らせる。区分に当たる歩で、許されるノッチを1歩ずつ試して行を作る（走行中3行・停車中2行。同じ状態で操作だけが違う）。
  2. 区分（t27 と t28 の規則の値の差は 0.15 以上を「変わる」とする）:
       走行・発車直後       通常運転の駅出発直後で、標準運転曲線がもう惰行している（t28 の①）
       走行・重なる局面     駅間停車防止と遅延回復が重なる局面（t28 の③。stop_forecast_ymulti.rec_overlap）
       走行・ほか変わる     ほかの理由で t27 と t28 の値が変わる
       走行・間隔調整 / 走行・遅延回復 / 走行・駅間停車防止 / 走行・通常   値が変わらないマルチの走行（モードで分ける）
       停車・続ける         発車予定を過ぎて間隔調整で留まっていて乖離 −37〜−10秒（t28 の②。そろうまで留まる）
       停車・37以上         乖離 −37秒以下（留まる）
       停車・そろった       発車予定を過ぎて乖離 −10秒より上（発車）
       停車・始発駅         東陽町の発車判断（後続がホームに現れる・先行の出発から90秒）
       停車・通常           ほかの発車判断（後続がいて状況①・ダイヤの発車時刻を過ぎていて・指令で待っていない）
  3. 選ぶ: 区分 × 駅（区間）× 走らせ方ごとに順に配る。同じ列車の同じ駅（走行は区間と200m ごとの位置）・区分からは1状態まで。
  4. 基準変更: 今の東西線の学習データの出どころ（評価済み）のうち、t28 で v28・v29 の基準が変わる行（prompt_versions_ymulti の changed_in_v28・v29）と、
     発車直後の確定値（t28）から大きく外れる行（label_checks_ymulti）を、元の鍵のまま書く（評価し直すと新しいラベルが古いラベルに替わる）。
出力:
  評価用csv_Tozai_ymulti_4回目_試し/00_試し評価.csv … 試し（区分ごとに少しずつ）
  評価用csv_Tozai_ymulti_4回目/01_基準変更_t29.csv  … 4 の行（v31 の行を含む）
  評価用csv_Tozai_ymulti_4回目/02_マルチ.csv        … 1〜3 の行

  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t28_ymulti.py --workers 12
"""
import argparse
import contextlib
import csv
import io
import json
import os
import random
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["YMULTI_ROUTE"] = "tozai"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
TOL = 0.15
RUN_EVERY = 2            # 走行中は2歩に1回だけ候補を調べる（隣の歩はほぼ同じ状態）
QUOTA = {"走行・発車直後": 60, "走行・重なる局面": 40, "走行・ほか変わる": 30,
         "走行・間隔調整": 50, "走行・遅延回復": 40, "走行・駅間停車防止": 40, "走行・通常": 30,
         "停車・備えなし": 45, "停車・遅れを観測": 20,
         "停車・続ける": 45, "停車・37以上": 25, "停車・そろった": 20, "停車・始発駅": 30, "停車・通常": 20}
TRIAL = {"走行・発車直後": 6, "走行・重なる局面": 4, "走行・ほか変わる": 2,
         "走行・間隔調整": 2, "走行・遅延回復": 2, "走行・駅間停車防止": 2, "走行・通常": 2,
         "停車・備えなし": 5, "停車・遅れを観測": 2,
         "停車・続ける": 5, "停車・37以上": 2, "停車・そろった": 2, "停車・始発駅": 3, "停車・通常": 2}
DRIVERS = ("rule", "rule27", "ato")


@contextlib.contextmanager
def t27(CFG):
    """t28 の変更（発車直後・v28・v29 の東西線への適用）を外す間だけ CFG の切り替えを False にする。"""
    old = (CFG.T28_DEPART_FOLLOW_STD, CFG.T28_PORT_V28_V29, CFG.HOLD_ONLY_IF_LEADER_DELAYED)
    CFG.T28_DEPART_FOLLOW_STD, CFG.T28_PORT_V28_V29, CFG.HOLD_ONLY_IF_LEADER_DELAYED = False, False, False
    try:
        yield
    finally:
        CFG.T28_DEPART_FOLLOW_STD, CFG.T28_PORT_V28_V29, CFG.HOLD_ONLY_IF_LEADER_DELAYED = old


def _value(RR, row):
    """行の規則の値（行の mode 列は使わずに、その時の設定でモードを決め直す）。"""
    r = dict(row)
    r.pop("mode", None)
    return float(RR.evaluate(r))


def _dwell_zone(raw, RR, rf, CFG):
    f = lambda k, d=0.0: rf._f(raw, k, d)
    if f("dwell_elapsed") < f("dwell_min", CFG.DWELL_MIN) or RR.dispatch_hold_waiting(raw):
        return None
    if rf.before_sched_dep(raw):
        return None
    if f("forward_clear_remaining_time") > f("time_to_stop_limit") - 30.0:
        # 【2026-12-04 v31】状況②③: 先行の遅れを観測していなければ状況①として扱う（駅で備えて待たない）・観測していれば今までどおり
        return "停車・備えなし" if RR.station_hold_relaxed(raw) else "停車・遅れを観測"
    if int(f("section")) == 0 and f("position") < 0.05:          # 東陽町（始発駅）に停車中
        return "停車・始発駅"
    if "後続列車なし" in str(raw.get("backward_info", "")):
        return None
    dev, over = f("headway_deviation"), rf.dwell_over_plan(raw)
    if dev <= -CFG.SPACING_HOLD_DEVIATION_S:
        return "停車・37以上"
    if RR.hold_even_case(raw):
        return "停車・続ける"
    if over > 0.0 and dev > -CFG.SPACING_HOLD_END_S:
        return "停車・そろった"
    return "停車・通常"


def _run_zone(rows, RR, rf, CFG, SF):
    """走行中の3行（ノッチ → 生の状態）→ 区分（当たらなければ None）と t27・t28 の値。"""
    c = rows.get(0) or next(iter(rows.values()))
    ph = str(c.get("phase", ""))
    if not (ph.startswith("巡航") or ph.startswith("次駅への減速") or ph.startswith("駅出発直後")):
        return None, None, None
    v28 = {a: _value(RR, r) for a, r in rows.items()}
    with t27(CFG):
        v27 = {a: _value(RR, r) for a, r in rows.items()}
    cc = dict(c)
    cc.pop("mode", None)
    m = rf.decide_mode(cc)
    changed = max(abs(v28[a] - v27[a]) for a in rows) >= TOL
    dep = (m == "normal" and ph.startswith("駅出発直後") and str(c.get("std_notch", "")) == "惰行")
    if dep:
        z = "走行・発車直後"
    elif SF.rec_overlap(cc):
        z = "走行・重なる局面"
    elif changed:
        z = "走行・ほか変わる"
    else:
        z = {"delay_recovery": "走行・遅延回復", "anti_mid_stop": "走行・駅間停車防止", "spacing": "走行・間隔調整"}.get(m, "走行・通常")
    return z, v27, v28


def _run(task):
    """1本走らせ、区分に当たる歩の候補（走行3行・停車2行）を返す（ワーカーで動かす）。"""
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import eval_ma_ymulti as E
        import rule_reward_ymulti as RR
        import reward_features_ymulti as rf
        import stop_forecast_ymulti as SF
        import config_ymulti as CFG
        from actions import Actions
    if "sim" not in E._W:
        cfg = {"dqn_run": None, "dqn_cycle": None, "limit_obs": False, "est": "tstd", "rule_score": False,
               "dqn_horizon": "base", "clear_cache": True, "hw_std": "ma"}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E._init_worker(cfg)
    E._reset_approx_caches()
    sim = E._W["sim"]
    C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
    found, seen = [], set()
    nstep = defaultdict(int)

    class Rule27:
        """t27 の規則どおり（t28 の変更を外す）で操作を選ぶ。"""
        def __init__(self, base):
            self.base, self.name = base, "rule27"

        def reset(self):
            self.base.reset()

        def act(self, env, u, sim_):
            with t27(CFG):
                return self.base.act(env, u, sim_)

    class Capture:
        def __init__(self, base):
            self.base, self.name = base, base.name

        def reset(self):
            self.base.reset()

        def _try(self, env, acts):
            snap = env.snapshot()
            mode0 = env.reward_mode
            rows = {}
            for a in acts:
                env.restore(snap)
                env.reward_mode = "rule"
                env.begin_step(a)
                env.advance()
                env.finish_step()
                rows[a] = dict(env.last_raw_state)
            env.restore(snap)
            env.reward_mode = mode0
            return rows

        def act(self, env, u, sim_):
            if not getattr(u, "takeover", False):
                forb = list(env.forbidden_action)
                if env.is_dwelling:
                    if not forb[P_]:
                        rows = self._try(env, (B_, P_))
                        z = _dwell_zone(rows[B_], RR, rf, CFG)
                        key = (u.name, "駅", int(env.dwell_station_index), z)
                        if z is not None and key not in seen:
                            seen.add(key)
                            vals = {a: _value(RR, r) for a, r in rows.items()}
                            with t27(CFG):
                                v27 = {a: _value(RR, r) for a, r in rows.items()}
                            found.append(self._cand(task, u, z, int(env.dwell_station_index), rows, v27, vals))
                else:
                    nstep[u.name] += 1
                    acts = tuple(a for a in (C_, P_, B_) if not forb[a])
                    if nstep[u.name] % RUN_EVERY == 0 and len(acts) >= 2:
                        rows = self._try(env, acts)
                        z, v27, v28 = _run_zone(rows, RR, rf, CFG, SF)
                        if z is not None:
                            c = rows.get(C_) or next(iter(rows.values()))
                            key = (u.name, "走行", int(rf._f(c, "section")), int(rf._f(c, "position") * 1000.0 // 200), z)
                            if key not in seen:
                                seen.add(key)
                                found.append(self._cand(task, u, z, int(rf._f(c, "section")), rows, v27, v28))
            return self.base.act(env, u, sim_)

        def _cand(self, task_, u, z, where, rows, v27, v28):
            rid = f"t28ma__{task_['tag']}__{u.name}"
            out = []
            for a, r in rows.items():
                r = dict(r)
                r["run_id"] = rid
                r["cov_stratum"] = f"{z}|{where}|{task_['driver']}"
                r["_t27"], r["_t28"] = v27[a], v28[a]
                out.append(r)
            first = rows.get(B_) if z.startswith("停車") else (rows.get(C_) or next(iter(rows.values())))
            return {"zone": z, "where": where, "driver": task_["driver"], "tag": task_["tag"], "train": u.name,
                    "dev": float(first.get("headway_deviation") or 0.0), "rows": out}

    scen = task["scen"]
    drv = task["driver"]
    base = (lambda: Rule27(E.make_driver("rule"))) if drv == "rule27" else (lambda: E.make_driver(drv))
    drivers = [Capture(base()) for _ in scen["trains"]]
    sim.setup(scen, drivers)
    sim.run()
    return found


def _changed_rows():
    """今の東西線の学習データの出どころ（評価済み）のうち、t28 で基準が変わる行（v28・v29）と、発車直後の確定値から大きく外れる行（元の鍵のまま）。"""
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import prompt_versions_ymulti as PV
        import label_checks_ymulti as LC
        import rule_reward_ymulti as RR
        from refresh_train_data_ymulti import SOURCES, source_files
    out = []
    key = "発車直後も標準運転曲線に従う（t28）の値から大きく外れる"
    for src, gen in SOURCES:
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", keep_default_na=False)
            d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
            m28, m29 = PV.changed_in_v28(d, gen), PV.changed_in_v29(d, gen)
            m31 = PV.changed_in_v31(d, gen) & ~(m28 | m29)          # 【2026-12-04 v31】駅で備えて待たない
            dep = LC.contradiction_parts(d[~(m28 | m29 | m31)])[key].reindex(d.index, fill_value=False)
            for why, m in (("基準変更_v28", m28), ("基準変更_v29", m29), ("基準変更_v31", m31), ("発車直後_t28", dep)):
                for _i, r in d[m].iterrows():
                    raw = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.to_dict().items()}
                    raw["cov_stratum"] = why
                    raw["_old"] = float(r["reward"])
                    try:
                        raw["_new"] = _value(RR, raw)
                    except Exception:
                        raw["_new"] = float("nan")
                    raw["_file"] = src
                    out.append(raw)
    return out


def _write(rows, path, cols):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({c: (json.dumps(r.get(c, ""), ensure_ascii=False) if isinstance(r.get(c, ""), (dict, list)) else r.get(c, ""))
                         for c in cols})


def _select(found, quota, rng, exclude=()):
    by = defaultdict(list)
    for k, c in enumerate(found):
        if k in exclude:
            continue
        by[(c["zone"], c["where"], c["driver"])].append(k)
    for v in by.values():
        rng.shuffle(v)
    picks = []
    for z, n in quota.items():
        groups = [g for g in by if g[0] == z]
        rng.shuffle(groups)
        taken = 0
        while taken < n and any(by[g] for g in groups):
            for g in groups:
                if by[g] and taken < n:
                    picks.append(by[g].pop())
                    taken += 1
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--random", type=int, default=40, help="学習のエピソード（sample_train_episode_tozai）の数（走らせ方ごと）")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out-dir", default="評価用csv_Tozai_ymulti_4回目")
    ap.add_argument("--trial-dir", default="評価用csv_Tozai_ymulti_4回目_試し")
    ap.add_argument("--quota-scale", type=float, default=1.0, help="QUOTA を何倍にするか（行数の調整）")
    ap.add_argument("--no-changed", action="store_true", help="基準変更の行を書かない")
    a = ap.parse_args()
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import config_ymulti as CFG
        import reward_features_ymulti as rf
        import ma_scenarios_ymulti as MSC
        import prompt_ymulti as PY
    assert CFG.ROUTE == "tozai" and PY.PROMPT_VERSION == "t29", (CFG.ROUTE, PY.PROMPT_VERSION)
    t0 = time.time()
    rng = random.Random(a.seed)
    scens = [(s["name"], s) for s in MSC.ma_cases()]
    scens += [(f"T{k:03d}", dict(MSC.sample_train_episode_tozai(rng), name=f"T{k:03d}")) for k in range(a.random)]
    tasks = [{"scen": s, "driver": d, "tag": f"{nm}_{d}"} for nm, s in scens for d in DRIVERS]
    print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × 規則どおり（{PY.PROMPT_VERSION}）・t27 の規則どおり・ATO・プロンプト {PY.PROMPT_VERSION}）", flush=True)
    found = []
    # max_tasks_per_child を付けると、100本ほどでワーカーが居なくなり親が待ち続けた（2026-12-04）。付けない（v30 の作りと同じ）
    with ProcessPoolExecutor(a.workers) as ex:
        for k, f in enumerate(ex.map(_run, tasks, chunksize=1), 1):
            found += f
            if k % 20 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"} for c in found])
    print("候補（区分 × 走らせ方）:\n" + cdf.groupby(["zone", "driver"]).size().unstack(fill_value=0).to_string(), flush=True)
    quota = {k: int(round(v * a.quota_scale)) for k, v in QUOTA.items()}
    trial = _select(found, TRIAL, rng)
    main_ = _select(found, quota, rng, exclude=set(trial))
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.trial_dir, exist_ok=True)
    for name, picks, d in (("00_試し評価.csv", trial, a.trial_dir), ("02_マルチ.csv", main_, a.out_dir)):
        rows = [r for k in picks for r in found[k]["rows"]]
        _write(rows, os.path.join(d, name), cols)
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2],
                              "t27": r["_t27"], "t29": r["_t28"]} for r in rows])
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("t29", "size"), t27=("t27", "mean"), t29=("t29", "mean")).round(2).to_string(),
              flush=True)
    if not a.no_changed:
        ch = _changed_rows()
        if ch:
            cols0 = list(rf.RAW_COLS) + [c for c in ("episode_result", "fail_avoidable") if c in ch[0]] + ["cov_stratum"]
            _write(ch, os.path.join(a.out_dir, "01_基準変更_t29.csv"), cols0)
            cc = pd.DataFrame([{"理由": r["cov_stratum"], "old": r["_old"], "new": r["_new"]} for r in ch])
            print(f"\n{os.path.join(a.out_dir, '01_基準変更_t29.csv')}: {len(ch)} 行（元の鍵のまま）\n"
                  + cc.groupby("理由").agg(n=("old", "size"), 元のラベル=("old", "mean"), t29の規則=("new", "mean")).round(2).to_string(), flush=True)
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
