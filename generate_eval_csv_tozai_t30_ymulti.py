# -*- coding: utf-8 -*-
"""
東西線 t30 の LLM 評価用CSV（2026-12-11・利用者の判断「P3 を採用し、必要な場所については LLM による評価を行って」・docs_東西線_設計.md §8.6）。
generate_eval_csv_tozai_t28_ymulti.py（4回目）の作りを写し、比べる相手を t29（CFG.T30_HOLD_FRONT を外した規則）にした。

t30（東西線だけ）:
  ①後ろの列車は、遅れた先行のために駅で待たない（指令が無ければ状況②③でも【状況①】。rule_reward_ymulti.station_hold_relaxed）。
    先行の突発的な遅延は走りながら早めに惰行して駅間停車を避ける（走行中の規則は変えていない）
  ②前の列車が駅で留まり始める乖離を 37 → 30秒（CFG.T30_HOLD_DEVIATION_S）
  ③留まるかの乖離に、後続が自列車の駅の手前の区間の余裕時分で取り戻せる分 min(後続の遅れ, 余裕時分) を足す（reward_features_ymulti.hold_deviation）
  指令（"待つ"）は今までどおり先行の運転再開まで駅で待つ

作り:
  1. 状態を集める: マルチのシミュレータ（東西線・乖離の標準は ma）で、協調のテスト（MT_00〜MT_34）と学習のエピソード
     （ma_scenarios_ymulti.sample_train_episode_tozai）を、全列車 規則どおり（t30）・全列車 t29 の規則どおり・全列車 ATO で走らせ、
     区分に当たる歩で許されるノッチを1歩ずつ試して行を作る（走行中3行・停車中2行）。
  2. 区分（停車中）:
       停車・後ろは待たない     状況②③の範囲・指令なしで、先行の遅れを観測している（t29 は待つ・t30 は発車）
       停車・備えなし           状況②③の範囲・指令なし・先行の遅れも観測していない（t29 と同じ）
       停車・指令あり           状況②③の範囲・指令あり（今までどおり）
       停車・前が留まる         駅で留まるかに使う乖離 ≦ −30秒で、乖離そのものは −37秒より上（t30 で新しく留まる）
       停車・30以上             駅で留まるかに使う乖離 ≦ −30秒（ほか）
       停車・取り戻せる分       乖離そのものは −30秒以下だが、後続が取り戻せる分を足すと −30秒より上（t30 では留まらない）
       停車・続ける / 停車・そろった / 停車・始発駅 / 停車・通常   4回目と同じ
     区分（走行中。走行中の規則は変えていないので、t30 の運転で新しく出会う状態を集める）:
       走行・先行の遅れを観測   先行が次駅で所定の停車を過ぎても止まっている（早めの惰行・無理に加速しない）
       走行・駅間停車防止 / 走行・間隔調整 / 走行・遅延回復 / 走行・通常
  3. 選ぶ: 区分 × 駅（区間）× 走らせ方ごとに順に配る。同じ列車の同じ駅（走行は区間と200m ごとの位置）・区分からは1状態まで。
  4. 基準変更: 今の東西線の学習データの出どころ（評価済み）のうち、t30 で値が 0.15 以上動く停車中の行（prompt_versions_ymulti.changed_in_v32）を元の鍵のまま書く。
出力:
  評価用csv_Tozai_ymulti_5回目_試し/00_試し評価.csv … 試し（区分ごとに少しずつ）
  評価用csv_Tozai_ymulti_5回目/01_基準変更_t30.csv  … 4 の行
  評価用csv_Tozai_ymulti_5回目/02_マルチ.csv        … 1〜3 の行

  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t30_ymulti.py --workers 12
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
QUOTA = {"停車・後ろは待たない": 80, "停車・備えなし": 25, "停車・指令あり": 25, "停車・前が留まる": 80, "停車・30以上": 30,
         "停車・取り戻せる分": 50, "停車・続ける": 50, "停車・そろった": 30, "停車・始発駅": 20, "停車・通常": 25,
         "走行・先行の遅れを観測": 80, "走行・駅間停車防止": 50, "走行・間隔調整": 40, "走行・遅延回復": 40, "走行・通常": 20}
TRIAL = {"停車・後ろは待たない": 6, "停車・備えなし": 2, "停車・指令あり": 2, "停車・前が留まる": 6, "停車・30以上": 2,
         "停車・取り戻せる分": 4, "停車・続ける": 3, "停車・そろった": 2, "停車・始発駅": 1, "停車・通常": 2,
         "走行・先行の遅れを観測": 5, "走行・駅間停車防止": 2, "走行・間隔調整": 2, "走行・遅延回復": 2, "走行・通常": 1}
DRIVERS = ("rule", "rule29", "ato")
# 【--front-only】前の列車が駅で留まる状態を足す（1回目の書き出しで「停車・前が留まる」の候補が4状態しか無かった）。後ろの列車が大きく遅れる場面だけを走らせる
FRONT_QUOTA = {"停車・前が留まる": 60, "停車・30以上": 60, "停車・続ける": 60, "停車・取り戻せる分": 50, "停車・そろった": 40}
FRONT_DRIVERS = ("rule", "rule29")


def front_scenarios(MSC):
    """後ろの列車（B〜E）が東陽町で遅れて出る・途中の駅で突発的に遅れる・後続モデルが遅れる場面（140秒と110秒）。"""
    out = []
    for hw_name, hw in (("140", float(MSC.HW)), ("110", float(MSC.MIN_HW))):
        for k in (1, 2, 3, 4):
            for d in (45, 60, 90):
                out.append(MSC._case(f"F{hw_name}_{MSC.NAMES[k]}発{d}", "", MSC._trains_min_gap(5, hw, delays={k: d})))
            for st in (1, 2):
                for d in (45, 75):
                    out.append(MSC._case(f"F{hw_name}_{MSC.NAMES[k]}駅{st}_{d}", "", MSC._trains(5, hw, extra={k: {st: d}})))
        for d in (60, 90, 150):
            out.append(MSC._case(f"F{hw_name}_後続{d}", "", MSC._trains(5, hw), tail={"delay": float(d)}))
    return out


@contextlib.contextmanager
def t29(CFG):
    """t30 の変更（CFG.T30_HOLD_FRONT）を外す間だけ False にする。"""
    old = CFG.T30_HOLD_FRONT
    CFG.T30_HOLD_FRONT = False
    try:
        yield
    finally:
        CFG.T30_HOLD_FRONT = old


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
        if (str(raw.get("dispatch_type") or "none")) != "none":
            return "停車・指令あり"
        return "停車・後ろは待たない" if RR.leader_delay_observed(raw) else "停車・備えなし"
    if int(f("section")) == 0 and f("position") < 0.05:          # 東陽町（始発駅）に停車中
        return "停車・始発駅"
    if "後続列車なし" in str(raw.get("backward_info", "")):
        return None
    dev, dh, over = f("headway_deviation"), rf.hold_deviation(raw), rf.dwell_over_plan(raw)
    if RR.hold_even_case(raw):
        return "停車・続ける"
    if dh <= -CFG.T30_HOLD_DEVIATION_S:
        return "停車・前が留まる" if dev > -CFG.SPACING_HOLD_DEVIATION_S else "停車・30以上"
    if dev <= -CFG.T30_HOLD_DEVIATION_S:
        return "停車・取り戻せる分"
    if over > 0.0 and dh > -CFG.SPACING_HOLD_END_S:
        return "停車・そろった"
    return "停車・通常"


def _run_zone(rows, RR, rf, CFG, SF):
    """走行中の3行（ノッチ → 生の状態）→ 区分（当たらなければ None）と t29・t30 の値。"""
    c = rows.get(0) or next(iter(rows.values()))
    ph = str(c.get("phase", ""))
    if not (ph.startswith("巡航") or ph.startswith("次駅への減速") or ph.startswith("駅出発直後")):
        return None, None, None
    v30 = {a: _value(RR, r) for a, r in rows.items()}
    with t29(CFG):
        v29 = {a: _value(RR, r) for a, r in rows.items()}
    cc = dict(c)
    cc.pop("mode", None)
    m = rf.decide_mode(cc)
    if rf._f(cc, "forward_observed_delay") > 0.5:
        z = "走行・先行の遅れを観測"
    else:
        z = {"delay_recovery": "走行・遅延回復", "anti_mid_stop": "走行・駅間停車防止", "spacing": "走行・間隔調整"}.get(m, "走行・通常")
    return z, v29, v30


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

    class Rule29:
        """t29 の規則どおり（t30 の変更を外す）で操作を選ぶ。"""
        def __init__(self, base):
            self.base, self.name = base, "rule29"

        def reset(self):
            self.base.reset()

        def act(self, env, u, sim_):
            with t29(CFG):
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
                            with t29(CFG):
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
            rid = f"t30ma__{task_['tag']}__{u.name}"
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
    base = (lambda: Rule29(E.make_driver("rule"))) if drv == "rule29" else (lambda: E.make_driver(drv))
    drivers = [Capture(base()) for _ in scen["trains"]]
    sim.setup(scen, drivers)
    sim.run()
    return found


def _changed_rows():
    """今の東西線の学習データの出どころ（評価済み）のうち、t30 で値が 0.15 以上動く停車中の行（changed_in_v32・元の鍵のまま）。"""
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import prompt_versions_ymulti as PV
        import rule_reward_ymulti as RR
        import config_ymulti as CFG
        from refresh_train_data_ymulti import SOURCES, source_files
    out = []
    for src, gen in SOURCES:
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", keep_default_na=False)
            d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
            m32 = PV.changed_in_v32(d, gen)
            for _i, r in d[m32].iterrows():
                raw = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.to_dict().items()}
                raw["cov_stratum"] = "基準変更_t30"
                raw["_old"] = float(r["reward"])
                try:
                    raw["_new"] = _value(RR, raw)
                    with t29(CFG):
                        raw["_t29"] = _value(RR, raw)
                except Exception:
                    raw["_new"] = raw["_t29"] = float("nan")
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
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--out-dir", default="評価用csv_Tozai_ymulti_5回目")
    ap.add_argument("--trial-dir", default="評価用csv_Tozai_ymulti_5回目_試し")
    ap.add_argument("--quota-scale", type=float, default=1.0, help="QUOTA を何倍にするか（行数の調整）")
    ap.add_argument("--no-changed", action="store_true", help="基準変更の行を書かない")
    ap.add_argument("--front-only", action="store_true", help="前の列車が駅で留まる状態だけを足す（03_前の列車の調整.csv）")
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
    assert CFG.ROUTE == "tozai" and PY.PROMPT_VERSION == "t30", (CFG.ROUTE, PY.PROMPT_VERSION)
    t0 = time.time()
    rng = random.Random(a.seed)
    if a.front_only:
        scens = [(s["name"], s) for s in front_scenarios(MSC)]
        tasks = [{"scen": s, "driver": d, "tag": f"{nm}_{d}"} for nm, s in scens for d in FRONT_DRIVERS]
    else:
        scens = [(s["name"], s) for s in MSC.ma_cases()]
        scens += [(f"T{k:03d}", dict(MSC.sample_train_episode_tozai(rng), name=f"T{k:03d}")) for k in range(a.random)]
        tasks = [{"scen": s, "driver": d, "tag": f"{nm}_{d}"} for nm, s in scens for d in DRIVERS]
    print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × 規則どおり（{PY.PROMPT_VERSION}）・t29 の規則どおり・ATO・プロンプト {PY.PROMPT_VERSION}）", flush=True)
    found = []
    # max_tasks_per_child を付けると、100本ほどでワーカーが居なくなり親が待ち続けた（2026-12-04）。付けない（v30 の作りと同じ）
    with ProcessPoolExecutor(a.workers) as ex:
        for k, f in enumerate(ex.map(_run, tasks, chunksize=1), 1):
            found += f
            if k % 20 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"} for c in found])
    print("候補（区分 × 走らせ方）:\n" + cdf.groupby(["zone", "driver"]).size().unstack(fill_value=0).to_string(), flush=True)
    quota = {k: int(round(v * a.quota_scale)) for k, v in (FRONT_QUOTA if a.front_only else QUOTA).items()}
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    os.makedirs(a.out_dir, exist_ok=True)
    if a.front_only:
        outs = (("03_前の列車の調整.csv", _select(found, quota, rng), a.out_dir),)
        a.no_changed = True
    else:
        trial = _select(found, TRIAL, rng)
        main_ = _select(found, quota, rng, exclude=set(trial))
        os.makedirs(a.trial_dir, exist_ok=True)
        outs = (("00_試し評価.csv", trial, a.trial_dir), ("02_マルチ.csv", main_, a.out_dir))
    for name, picks, d in outs:
        rows = [r for k in picks for r in found[k]["rows"]]
        _write(rows, os.path.join(d, name), cols)
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2],
                              "t29": r["_t27"], "t30": r["_t28"]} for r in rows])
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("t30", "size"), t29=("t29", "mean"), t30=("t30", "mean")).round(2).to_string(),
              flush=True)
    if not a.no_changed:
        ch = _changed_rows()
        if ch:
            cols0 = list(rf.RAW_COLS) + [c for c in ("episode_result", "fail_avoidable") if c in ch[0]] + ["cov_stratum"]
            _write(ch, os.path.join(a.out_dir, "01_基準変更_t30.csv"), cols0)
            cc = pd.DataFrame([{"出どころ": r["_file"], "ノッチ": str(r.get("current_notch", ""))[:2], "old": r["_old"], "t29": r["_t29"], "new": r["_new"]} for r in ch])
            print(f"\n{os.path.join(a.out_dir, '01_基準変更_t30.csv')}: {len(ch)} 行（元の鍵のまま）\n"
                  + cc.groupby(["出どころ", "ノッチ"]).agg(n=("old", "size"), 元のラベル=("old", "mean"), t29の規則=("t29", "mean"),
                                                      t30の規則=("new", "mean")).round(2).to_string(), flush=True)
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
