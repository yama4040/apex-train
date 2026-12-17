# -*- coding: utf-8 -*-
"""
v30（日中の運転）の LLM 評価用CSV（2026-12-04・利用者の判断・docs_マルチエージェント_設計.md §18.23）。

v30: 予定の運転間隔が240秒以上の行（日中）は、走行中に間隔調整をしない（間隔調整モード・駅接近の目安・前詰まりの目安・案C・v19 の目標を使わない）。
駅で間隔調整のために留まり始める乖離は120秒（ラッシュは60秒）。遅れを取り戻すのは今までどおり到着間隔がそろうところまで。

作り:
  1. 状態を集める: マルチのシミュレータ（5駅・乖離の標準は ma）で、日中の協調のテスト（M5_30・M5_31・M5_33）とランダムの日中のエピソード
     （ma_scenarios_ymulti.sample_daytime_episode_ext5）を、全列車 規則どおり（v30）・全列車 v29 の規則どおり（日中の規則を使わない＝
     走行中に間隔調整をし、乖離 −60秒で駅に留まる運転）・全列車 DQN（data_ma_ymulti_ext5/20261201013117_split の 5600・65次元）で走らせる。
     日中の歩で区分に当たれば、許されるノッチを1歩ずつ試して行を作る（走行中3行・停車中2行。同じ状態で操作だけが違う）。
  2. 区分（v29 と v30 の規則の値の差は 0.15 以上を「変わる」とする）:
       走行・接近       v29 で先行の発車後の駅接近の目安が当たり、値が変わる
       走行・案C        v29 で後続がいるときの着時刻（案C）が当たり、値が変わる
       走行・間隔調整   v29 で間隔調整モードになり、値が変わる
       走行・ほか変わる  ほかの理由で値が変わる（v19 の目標など）
       走行・遅延回復 / 走行・駅間停車防止 / 走行・通常   値が変わらない日中の走行（v30 のモードで分ける）
       停車・60〜120    乖離 −60〜−120秒（v29 は留まる・v30 は留まらない）
       停車・120以上    乖離 −120秒以下（留まる）
       停車・続ける     発車予定を過ぎて間隔調整で留まっていて乖離 −120〜−10秒（v30 でそろうまで留まる）
       停車・そろった   発車予定を過ぎて乖離 −10秒より上（発車）
       停車・通常       ほかの日中の発車判断（後続がいて状況①・ダイヤの発車時刻を過ぎていて・指令で待っていない）
  3. 選ぶ: 区分 × 駅（区間）× 走らせ方ごとに順に配る。同じ列車の同じ駅（走行は区間と200m ごとの位置）・区分からは1状態まで。
  4. v29 と v30 で規則の値が 0.15 以上動く今の学習データ（train_reward_csv_direct_Yamagata_ext5）の行を、元の鍵のまま書く。
出力:
  評価用csv_Yamagata_v30_試し/00_試し評価.csv … 試し（区分ごとに少しずつ。まずこれだけ評価して規則どおりかを確かめる）
  評価用csv_Yamagata_v30/01_基準変更_v30.csv … 4 の行（あれば）
  評価用csv_Yamagata_v30/02_日中.csv         … 1〜3 の行

  cd /home/haru1/apex-train
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v30_ymulti.py --workers 12
"""
import argparse
import contextlib
import csv
import glob
import io
import json
import os
import random
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YMULTI_ROUTE", "ext5")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
TRAIN_DIR = "train_reward_csv_direct_Yamagata_ext5"
DQN_RUN = os.path.join("data_ma_ymulti_ext5", "20261201013117_split")
DQN_CYCLE = 5600
TOL = 0.15
RUN_EVERY = 2            # 走行中は2歩に1回だけ候補を調べる（隣の歩はほぼ同じ状態）
QUOTA = {"走行・接近": 25, "走行・案C": 25, "走行・間隔調整": 25, "走行・ほか変わる": 15,
         "走行・遅延回復": 20, "走行・駅間停車防止": 20, "走行・通常": 20,
         "停車・60〜120": 30, "停車・120以上": 20, "停車・続ける": 30, "停車・そろった": 15, "停車・通常": 15}
TRIAL = {"走行・接近": 4, "走行・案C": 4, "走行・間隔調整": 3, "走行・ほか変わる": 2,
         "走行・遅延回復": 2, "走行・駅間停車防止": 2, "走行・通常": 2,
         "停車・60〜120": 4, "停車・120以上": 2, "停車・続ける": 3, "停車・そろった": 2, "停車・通常": 2}
DRIVERS = ("rule", "rule29", "dqn")


@contextlib.contextmanager
def v29(CFG):
    """日中の規則を使わない（v29 と同じ）設定にする間だけ CFG.DAYTIME_HEADWAY_S を0にする。"""
    old = CFG.DAYTIME_HEADWAY_S
    CFG.DAYTIME_HEADWAY_S = 0.0
    try:
        yield
    finally:
        CFG.DAYTIME_HEADWAY_S = old


def _value(RR, row):
    """行の規則の値（行の mode 列は使わずに、その時の設定でモードを決め直す）。"""
    r = dict(row)
    r.pop("mode", None)
    return float(RR.evaluate(r))


def _dwell_zone(raw, RR, rf, CFG):
    f = lambda k, d=0.0: rf._f(raw, k, d)
    if not rf.is_daytime(raw):
        return None
    if f("dwell_elapsed") < f("dwell_min", CFG.DWELL_MIN) or "後続列車なし" in str(raw.get("backward_info", "")):
        return None
    if rf.before_sched_dep(raw) or RR.dispatch_hold_waiting(raw):
        return None
    if f("forward_clear_remaining_time") > f("time_to_stop_limit") - 30.0:
        return None
    dev, over = f("headway_deviation"), rf.dwell_over_plan(raw)
    th = rf.spacing_hold_threshold(raw)
    if th is not None and dev <= -th:
        return "停車・120以上"
    if RR.hold_even_case(raw):
        return "停車・続ける"
    if dev <= -CFG.SPACING_HOLD_DEVIATION_S:
        return "停車・60〜120"
    if over > 0.0 and dev > -CFG.SPACING_HOLD_END_S:
        return "停車・そろった"
    return "停車・通常"


def _run_zone(rows, RR, rf, CFG):
    """走行中の3行（ノッチ → 生の状態）→ 区分（当たらなければ None）と v29・v30 の値。"""
    c = rows.get(0) or next(iter(rows.values()))
    if not rf.is_daytime(c):
        return None, None, None
    ph = str(c.get("phase", ""))
    if not (ph.startswith("巡航") or ph.startswith("次駅への減速") or ph.startswith("駅出発直後")):
        return None, None, None
    v30 = {a: _value(RR, r) for a, r in rows.items()}
    with v29(CFG):
        v29v = {a: _value(RR, r) for a, r in rows.items()}
        cc = dict(c)
        cc.pop("mode", None)
        ap = RR.approach_case(cc) is not None
        bal = RR.balance_case(cc) is not None
        m29 = rf.decide_mode(cc)
    changed = max(abs(v30[a] - v29v[a]) for a in rows) >= TOL
    if changed:
        z = "走行・接近" if ap else ("走行・案C" if bal else ("走行・間隔調整" if m29 == "spacing" else "走行・ほか変わる"))
    else:
        m30 = rf.decide_mode({k: v for k, v in c.items() if k != "mode"})
        z = {"delay_recovery": "走行・遅延回復", "anti_mid_stop": "走行・駅間停車防止"}.get(m30, "走行・通常")
    return z, v29v, v30


def _run(task):
    """1本走らせ、区分に当たる歩の候補（走行3行・停車2行）を返す（ワーカーで動かす）。"""
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import eval_ma_ymulti as E
        import rule_reward_ymulti as RR
        import reward_features_ymulti as rf
        import config_ymulti as CFG
        from actions import Actions
    if "sim" not in E._W:
        cfg = {"dqn_run": DQN_RUN, "dqn_cycle": DQN_CYCLE, "limit_obs": True, "est": "tstd", "rule_score": False,
               "dqn_horizon": "base", "clear_cache": True, "hw_std": "ma"}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E._init_worker(cfg)
    E._reset_approx_caches()
    sim = E._W["sim"]
    C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
    found, seen = [], set()
    nstep = defaultdict(int)

    class Rule29:
        """v29 の規則どおり（日中の規則を使わない）で操作を選ぶ。"""
        def __init__(self, base):
            self.base, self.name = base, "rule29"

        def reset(self):
            self.base.reset()

        def act(self, env, u, sim_):
            with v29(CFG):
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
                            with v29(CFG):
                                v29v = {a: _value(RR, r) for a, r in rows.items()}
                            found.append(self._cand(task, u, z, int(env.dwell_station_index), rows, v29v, vals))
                else:
                    nstep[u.name] += 1
                    acts = tuple(a for a in (C_, P_, B_) if not forb[a])
                    if nstep[u.name] % RUN_EVERY == 0 and len(acts) >= 2:
                        rows = self._try(env, acts)
                        z, v29v, v30 = _run_zone(rows, RR, rf, CFG)
                        if z is not None:
                            c = rows.get(C_) or next(iter(rows.values()))
                            key = (u.name, "走行", int(rf._f(c, "section")), int(rf._f(c, "position") * 1000.0 // 200), z)
                            if key not in seen:
                                seen.add(key)
                                found.append(self._cand(task, u, z, int(rf._f(c, "section")), rows, v29v, v30))
            return self.base.act(env, u, sim_)

        def _cand(self, task_, u, z, where, rows, v29v, v30):
            rid = f"v30__{task_['tag']}__{u.name}"
            out = []
            for a, r in rows.items():
                r = dict(r)
                r["run_id"] = rid
                r["cov_stratum"] = f"{z}|{where}|{task_['driver']}"
                r["_v29"], r["_v30"] = v29v[a], v30[a]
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
    """v29 と v30 で規則の値が TOL 以上動く学習データの行（元の鍵のまま）。"""
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import rule_reward_ymulti as RR
        import config_ymulti as CFG
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, TRAIN_DIR, "*.csv"))):
        df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
        hw = pd.to_numeric(df.get("planned_interval", df.get("standard_headway")), errors="coerce").fillna(0)
        if "planned_interval" in df.columns:
            hw = pd.to_numeric(df["planned_interval"], errors="coerce").fillna(pd.to_numeric(df["standard_headway"], errors="coerce")).fillna(0)
        for i, r in df[hw >= CFG.DAYTIME_HEADWAY_S].iterrows():
            raw = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.to_dict().items()}
            try:
                vn = _value(RR, raw)
                with v29(CFG):
                    vo = _value(RR, raw)
            except Exception:
                continue
            if abs(vn - vo) >= TOL:
                raw["cov_stratum"] = "基準変更_v30"
                raw["_old"], raw["_new"], raw["_file"] = vo, vn, os.path.basename(path)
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
    ap.add_argument("--random", type=int, default=40, help="ランダムの日中のエピソードの数（走らせ方ごと）")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out-dir", default="評価用csv_Yamagata_v30")
    ap.add_argument("--trial-dir", default="評価用csv_Yamagata_v30_試し")
    ap.add_argument("--cases", nargs="*", default=None, help="協調のテストのケース（既定 M5_30 M5_31 M5_33。none で使わない）")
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
    assert CFG.ROUTE == "ext5" and PY.PROMPT_VERSION == "v30" and CFG.DAYTIME_HEADWAY_S > 0, (CFG.ROUTE, PY.PROMPT_VERSION)
    t0 = time.time()
    rng = random.Random(a.seed)
    names = a.cases if a.cases is not None else ["M5_30", "M5_31", "M5_33"]
    scens = [(s["name"], s) for s in MSC.ma_cases() if s["name"] in names]
    scens += [(f"D{k:03d}", dict(MSC.sample_daytime_episode_ext5(rng), name=f"D{k:03d}")) for k in range(a.random)]
    tasks = [{"scen": s, "driver": d, "tag": f"{nm}_{d}"} for nm, s in scens for d in DRIVERS]
    print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × 規則どおり v30・v29 の規則どおり・DQN {DQN_CYCLE}・プロンプト {PY.PROMPT_VERSION}）", flush=True)
    found = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, f in enumerate(ex.map(_run, tasks, chunksize=1), 1):
            found += f
            if k % 20 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"} for c in found])
    print("候補（区分 × 走らせ方）:\n" + cdf.groupby(["zone", "driver"]).size().unstack(fill_value=0).to_string(), flush=True)
    trial = _select(found, TRIAL, rng)
    main_ = _select(found, QUOTA, rng, exclude=set(trial))
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.trial_dir, exist_ok=True)
    for name, picks, d in (("00_試し評価.csv", trial, a.trial_dir), ("02_日中.csv", main_, a.out_dir)):
        rows = [r for k in picks for r in found[k]["rows"]]
        _write(rows, os.path.join(d, name), cols)
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2],
                              "v29": r["_v29"], "v30": r["_v30"]} for r in rows])
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("v30", "size"), v29=("v29", "mean"), v30=("v30", "mean")).round(2).to_string(),
              flush=True)
    ch = _changed_rows()
    if ch:
        cols0 = list(rf.RAW_COLS) + [c for c in ("episode_result", "fail_avoidable", "mode", "reward", "reason") if c in ch[0]] + ["cov_stratum"]
        _write(ch, os.path.join(a.out_dir, "01_基準変更_v30.csv"), cols0)
        print(f"\n{os.path.join(a.out_dir, '01_基準変更_v30.csv')}: {len(ch)} 行（元の鍵のまま）", flush=True)
    else:
        print("\n基準変更（v29 と v30 で規則の値が動く学習データの行）: 0 行", flush=True)
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
