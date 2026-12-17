# -*- coding: utf-8 -*-
"""
東西線 t31 の LLM 評価用CSV（7回目。2026-12-14・利用者の判断「東西線だけ惰行に合わせて（先行にぶつからず、かつ駅までまだ距離がある場合は
加速してもよいと思う）」）。

t31（東西線だけ・CFG.T31_OBSERVED_COAST）:
  ①這う規則（v11 の先行の停車延長・v17 の帯の中で延びを観測・v15 の前詰まりで先行が延ばしているとき）の「目安の速度まで力行している途中（力行0.9）」は、
    5km/h 以下から力行し直した・駅を発車した「這うための力行」だけにする（reward_features_ymulti.crawl_leg_from_low）。延びを観測した時点で
    加速していた列車は、目安の速度より遅くても、その時点で力行をやめて惰行する（力行0.1・惰行0.9・制動0.3）
  ②帯の中で延びを観測しても、延びを入れた見込みで先行に追いつかず（抑えられない）、次駅まで 600m 以上あれば、帯の規則のまま（加速してよい。
    rule_reward_ymulti.t31_power_ok）

作り（generate_eval_csv_tozai_holes6_ymulti.py の集め方を写した）:
  1. 状態を集める: マルチのシミュレータ（東西線）で、協調のテスト（MT_00〜MT_34）と学習のエピソード（sample_train_episode_tozai）を、
     全列車 規則どおり（t31）・DQN（M2 20261213115442_split の 9000・10000）で走らせ、2歩おきに許されるノッチを1歩ずつ試す（走行中3行）。
  2. 区分（その状態のどれかの行に当たれば）:
       Z1延び・加速していた→惰行   延びを観測した時点で加速していた（t31 で力行0.9 → 0.1 に変わる局面）
       Z2延び・這うための力行       5km/h 以下から（駅を発車して）目安の速度まで力行している途中・5km/h 以下
       Z3延び・惰行                 延びを観測して惰行（加速をやめて惰行・目安まで加速して惰行に移った直後）
       Z4延び・帯のまま（遠い）     延びを観測したが、見込みで追いつかず次駅まで 600m 以上（帯の規則）
       Z5停車延長・這う             先行が予告なく停車を延ばしているときの這う規則（v11。延びの観測ではない）
  3. 選ぶ: 区分ごとに、報酬NN（本番＝5回目 種3。t30 の値を覚えている）と t31 の規則が食い違う状態から先に、駅（区間）× 走らせ方を順に回して選ぶ。
  4. 基準変更: 今の東西線の学習データの出どころ（評価済み）のうち、t31 で値が 0.15 以上動く走行中の行（prompt_versions_ymulti.changed_in_v33）を元の鍵のまま書く。
出力:
  評価用csv_Tozai_ymulti_7回目_試し/00_試し評価.csv … 試し（区分ごとに少しずつ）
  評価用csv_Tozai_ymulti_7回目/01_基準変更_t31.csv  … 4 の行
  評価用csv_Tozai_ymulti_7回目/02_延びの観測.csv    … 1〜3 の行

  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t31_ymulti.py --workers 12
"""
import argparse
import contextlib
import io
import os
import random
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["YMULTI_ROUTE"] = "tozai"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, ROOT)

import generate_eval_csv_tozai_holes6_ymulti as H      # noqa: E402  （_value・_hole・_write を使う）

RUN_EVERY = 2
DQN_RUN = H.DQN_RUN
DRIVERS = ("rule", "dqn9000", "dqn10000")
QUOTA = {"Z1延び・加速していた→惰行": 60, "Z2延び・這うための力行": 40, "Z3延び・惰行": 40, "Z4延び・帯のまま（遠い）": 25,
         "Z5停車延長・這う": 30}
TRIAL = {"Z1延び・加速していた→惰行": 5, "Z2延び・這うための力行": 3, "Z3延び・惰行": 3, "Z4延び・帯のまま（遠い）": 2,
         "Z5停車延長・這う": 2}


def _zone(rows, RR):
    """状態（ノッチ → 行）の t31 の区分（当たらなければ None）。"""
    obs, ok, crawl = [], False, False
    for r in rows.values():
        q = dict(r)
        q.pop("mode", None)
        try:
            c = RR.observed_delay_case(dict(q))
            if c is not None:
                obs.append(c[0])
            if RR.t31_power_ok(dict(q)) and RR.sudden_delay_observed(dict(q)):
                ok = True
            if RR.overstay_crawl_case(dict(q)) is not None:
                crawl = True
        except Exception:
            continue
    if any("加速していた" in s for s in obs):
        return "Z1延び・加速していた→惰行"
    if any(("まで力行している途中" in s) or ("このままでは駅間で止まる" in s) for s in obs):
        return "Z2延び・這うための力行"
    if obs:
        return "Z3延び・惰行"
    if ok:
        return "Z4延び・帯のまま（遠い）"
    if crawl:
        return "Z5停車延長・這う"
    return None


def _run(task):
    """1本走らせ、区分に当たる歩の候補（走行3行）を返す（ワーカーで動かす）。"""
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import eval_ma_ymulti as E
        import rule_reward_ymulti as RR
        import reward_features_ymulti as rf
        from actions import Actions
    assert rf.t31_observed_coast()
    if "sim" not in E._W:
        ns = E.dqn_num_states(DQN_RUN)
        cfg = {"dqn_run": DQN_RUN, "dqn_cycle": 10000, "est": "tstd", "rule_score": False, "dqn_horizon": "base",
               "clear_cache": True, "hw_std": "ma", "limit_obs": ns >= 65, "overspeed_fail": False,
               "rule_obs": ns >= 75, "tt_obs": ns >= 85}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E._init_worker(cfg)
        assert E._W["pred"] is not None, "報酬NN が読めません"
    E._reset_approx_caches()
    sim = E._W["sim"]
    C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
    N = {C_: "惰行", P_: "力行", B_: "制動"}
    found, seen = [], set()
    nstep = defaultdict(int)

    class Capture:
        def __init__(self, base):
            self.base, self.name = base, base.name

        def reset(self):
            self.base.reset()

        def _try(self, env, acts):
            snap = env.snapshot()
            rows, nn = {}, {}
            for a in acts:
                env.restore(snap)
                env.begin_step(a)
                env.advance()
                env.finish_step()
                rows[a] = dict(env.last_raw_state)
                nn[a] = float(env.last_llm_reward)
            env.restore(snap)
            return rows, nn

        def act(self, env, u, sim_):
            if not getattr(u, "takeover", False) and not env.is_dwelling:
                nstep[u.name] += 1
                forb = list(env.forbidden_action)
                acts = tuple(a for a in (C_, P_, B_) if not forb[a])
                if nstep[u.name] % RUN_EVERY == 0 and len(acts) >= 2:
                    v0 = float(env.speed)
                    rows, nn = self._try(env, acts)
                    z = _zone(rows, RR)
                    if z is not None:
                        c = rows.get(C_) or next(iter(rows.values()))
                        key = (u.name, int(rf._f(c, "section")), int(rf._f(c, "position") * 1000.0 // 100), z)
                        if key not in seen:
                            seen.add(key)
                            rv = {a: H._value(RR, r) for a, r in rows.items()}
                            h = H._hole(rv, nn)
                            out = []
                            for a, r in rows.items():
                                r = dict(r)
                                r["run_id"] = f"t31__{task['tag']}__{u.name}"
                                r["cov_stratum"] = f"{z}|{int(rf._f(c, 'section'))}|{task['driver']}"
                                r["_rule"], r["_nn"] = rv[a], nn[a]
                                out.append(r)
                            info = {"zone": z, "where": int(rf._f(c, "section")), "driver": task["driver"], "tag": task["tag"],
                                    "train": u.name, "hole": h, "T": float(c.get("time") or 0.0), "x": float(c.get("position") or 0.0),
                                    "v0": v0, "dist_station": rf._f(c, "dist_to_next_station"),
                                    "dist_limit": rf._f(c, "dist_to_stop_limit"), "crawl_leg_low": int(rf.crawl_leg_from_low(c))}
                            for a in rows:
                                info[f"規則_{N[a]}"] = round(rv[a], 3)
                                info[f"NN_{N[a]}"] = round(nn[a], 3)
                            found.append({**info, "rows": out})
            return self.base.act(env, u, sim_)

    scen = task["scen"]
    drv = task["driver"]
    if drv.startswith("dqn"):
        drivers = [Capture(E.make_driver("dqn", int(drv[3:]))) for _ in scen["trains"]]
    else:
        drivers = [Capture(E.make_driver(drv)) for _ in scen["trains"]]
    sim.setup(scen, drivers)
    sim.run()
    return found


def _select(found, quota, rng, exclude=()):
    """区分ごとに、穴の強い順（強い穴 → 弱い穴 → 穴でない）で、区間 × 走らせ方を順に回して選ぶ。"""
    picks = []
    for z, n in quota.items():
        taken = 0
        for lv in (2, 1, 0):
            if taken >= n:
                break
            by = defaultdict(list)
            for k, c in enumerate(found):
                if k in exclude or c["zone"] != z or c["hole"] != lv:
                    continue
                by[(c["where"], c["driver"])].append(k)
            for v in by.values():
                rng.shuffle(v)
            groups = list(by)
            rng.shuffle(groups)
            while taken < n and any(by[g] for g in groups):
                for g in groups:
                    if by[g] and taken < n:
                        picks.append(by[g].pop())
                        taken += 1
    return picks


def _changed_rows():
    """今の東西線の学習データの出どころ（評価済み）のうち、t31 で値が 0.15 以上動く走行中の行（changed_in_v33・元の鍵のまま）。"""
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import prompt_versions_ymulti as PV
        import rule_reward_ymulti as RR
        import config_ymulti as CFG
        from refresh_train_data_ymulti import SOURCES, source_files
    out = []
    for src, gen in SOURCES:
        if "Tozai" not in src:
            continue
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", keep_default_na=False)
            d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
            m = PV.changed_in_v33(d, gen)
            for _i, r in d[m].iterrows():
                raw = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.to_dict().items()}
                # 【2026-12-15】評価済みの行の source_file 列は書かない（評価ランナーが自分で source_file を書くので出力の見出しに
                # source_file が2つでき、--resume の鍵が後ろの空の列を読んで評価済みの行を見分けられず、同じ行を評価し直した）
                raw.pop("source_file", None)
                raw["cov_stratum"] = "基準変更_t31"
                raw["_old"] = float(r["reward"])
                try:
                    raw["_rule"] = H._value(RR, raw)
                    CFG.T31_OBSERVED_COAST = False
                    try:
                        raw["_t30"] = H._value(RR, raw)
                    finally:
                        CFG.T31_OBSERVED_COAST = True
                except Exception:
                    raw["_rule"] = raw["_t30"] = float("nan")
                raw["_file"] = src
                out.append(raw)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--random", type=int, default=30, help="学習のエピソード（sample_train_episode_tozai）の数（走らせ方ごと）")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--out-dir", default="評価用csv_Tozai_ymulti_7回目")
    ap.add_argument("--trial-dir", default="評価用csv_Tozai_ymulti_7回目_試し")
    ap.add_argument("--cases", nargs="*", default=None, help="協調のテストケースを絞る（試し用）")
    ap.add_argument("--reuse", action="store_true", help="候補（参考/候補.pkl）を使い回す")
    a = ap.parse_args()
    os.chdir(ROOT)
    import pickle
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import config_ymulti as CFG
        import reward_features_ymulti as rf
        import ma_scenarios_ymulti as MSC
        import prompt_ymulti as PY
    assert CFG.ROUTE == "tozai" and PY.PROMPT_VERSION == "t31", (CFG.ROUTE, PY.PROMPT_VERSION)
    t0 = time.time()
    rng = random.Random(a.seed)
    pk = os.path.join(a.out_dir, "参考", "候補.pkl")
    if a.reuse:
        found = pickle.load(open(pk, "rb"))
        rng.random()
    else:
        scens = [(s["name"], s) for s in MSC.ma_cases() if a.cases is None or s["name"] in a.cases]
        scens += [(f"T{k:03d}", dict(MSC.sample_train_episode_tozai(rng), name=f"T{k:03d}")) for k in range(a.random)]
        tasks = [{"scen": s, "driver": d, "tag": f"{nm}_{d}"} for nm, s in scens for d in DRIVERS]
        rng.shuffle(tasks)
        print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × {', '.join(DRIVERS)}・プロンプト {PY.PROMPT_VERSION}）", flush=True)
        found = []
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            for k, f in enumerate(ex.map(_run, tasks, chunksize=1), 1):
                found += f
                if k % 10 == 0 or k == len(tasks):
                    print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
        os.makedirs(os.path.dirname(pk), exist_ok=True)
        with open(pk, "wb") as fh:
            pickle.dump(found, fh)
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"} for c in found])
    print("候補（区分 × 穴の強さ〔2 強い・1 弱い・0 なし〕）:\n" + cdf.groupby(["zone", "hole"]).size().unstack(fill_value=0).to_string(), flush=True)
    print("候補（区分 × 走らせ方）:\n" + cdf.groupby(["zone", "driver"]).size().unstack(fill_value=0).to_string(), flush=True)
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    trial = _select(found, TRIAL, rng)
    main_ = _select(found, QUOTA, rng, exclude=set(trial))
    os.makedirs(a.trial_dir, exist_ok=True)
    for name, picks, d in (("00_試し評価.csv", trial, a.trial_dir), ("02_延びの観測.csv", main_, a.out_dir)):
        rows = [r for k in picks for r in found[k]["rows"]]
        H._write(rows, os.path.join(d, name), cols)
        info = pd.DataFrame([{k: v for k, v in found[k].items() if k != "rows"} for k in picks])
        os.makedirs(os.path.join(d, "参考"), exist_ok=True)
        info.to_csv(os.path.join(d, "参考", f"状態の一覧_{name}"), index=False, encoding="utf-8-sig")
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2],
                              "規則": r["_rule"], "報酬NN": r["_nn"]} for r in rows])
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態・強い穴 {int((info.hole == 2).sum())}・"
              f"弱い穴 {int((info.hole == 1).sum())}・穴でない {int((info.hole == 0).sum())}）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("規則", "size"), 規則=("規則", "mean"), 報酬NN=("報酬NN", "mean")).round(2).to_string(),
              flush=True)
    ch = _changed_rows()
    cols0 = [c for c in cols if c != "source_file"]       # 【2026-12-15】source_file の列は書かない（評価ランナーが先頭に自分で書く）
    H._write(ch, os.path.join(a.out_dir, "01_基準変更_t31.csv"), cols0)
    if ch:
        t = pd.DataFrame([{"出どころ": r["_file"], "ノッチ": str(r["current_notch"])[:2], "LLM": r["_old"], "t30": r["_t30"], "t31": r["_rule"]}
                          for r in ch])
        print(f"\n{os.path.join(a.out_dir, '01_基準変更_t31.csv')}: {len(ch)} 行（元の鍵のまま）\n"
              + t.groupby(["出どころ", "ノッチ"]).agg(n=("t31", "size"), LLM=("LLM", "mean"), t30=("t30", "mean"), t31=("t31", "mean")).round(2).to_string())
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
