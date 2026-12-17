# -*- coding: utf-8 -*-
"""
東西線 t33 の LLM 評価用CSV（9回目。2026-12-17・利用者の判断「案1で進めて」「t33の実装をそのまま進め、LLMに評価させてください」）。

t33（東西線だけ・CFG.T33_RUN_ON_SCHEDULE・YMULTI_T33=0 で t32）:
  走行中、後続がいて乖離が負（前が詰まり後ろが空いている）でも、先行に抑えられる見込み（駅間停車防止）が無ければ、間隔調整モード（遅く走る）を
  示さず通常運転（標準運転曲線に従う）で評価し、間隔の調整は駅の発車判断（t30）に任せる。案C（到着間隔がそろう着時刻より早く着かない）を当てず、
  v19 の目標の着時刻を今の遅れまでにする（reward_features_ymulti.t33_front_open・active_modes・rule_reward_ymulti.t33_spacing_to_normal）。

作り（generate_eval_csv_tozai_t32_ymulti.py の集め方を写した）:
  1. 状態を集める: マルチのシミュレータ（東西線・8時台）で、協調のテスト（MT_00〜MT_34）と学習のエピソード（sample_train_episode_tozai）を、
     全列車 規則どおり（t33）・規則どおり（t32）・DQN（M2 20261216083518_split の 9000・10000。t32 の報酬で学んだので t32 の設定で動かす）で走らせ、
     2歩おきに許されるノッチを1歩ずつ試す（走行中3行）。
  2. 区分（その状態のどれかの行で、t33 と t32 の規則の値が 0.15 以上違う状態だけ）:
       Z1定刻に遅れそうな惰行（v19）  t33 で通常運転になり「定刻（遅れていれば今の遅れ）に遅れそうな惰行」が当たる（力行0.9・惰行0.4）
       Z2前詰まりの目安が外れる（v15） t32 では間隔調整の前詰まりの目安（40km/h まで加速して惰行）が当たっていた
       Z3案Cが外れる                   t32 では案C（到着間隔がそろう着時刻より早く着かない・惰行0.9）が当たっていた
       Z4そのほか                      上のどれでもないが値が変わる状態（通常運転の表など）
  3. 選ぶ: 区分ごとに、報酬NN（本番＝8回目 種1。t32 の値を覚えている）と t33 の規則が食い違う状態から先に、区間 × 走らせ方を順に回して選ぶ。
  4. 基準変更: 今の東西線の学習データの出どころ（評価済み）のうち、t33 で値が 0.15 以上動くか運転モードの判定が変わる走行中の行
     （prompt_versions_ymulti.changed_in_v35）を元の鍵のまま書く（source_file の列は書かない＝評価ランナーが先頭に自分で書く）。
     値が動く行と、今のラベルが t33 の規則から 0.25 より離れる行を 01 に、モードだけ変わる残りを 03 に分ける（評価ランナーはファイル名の順に評価する）。
出力:
  評価用csv_Tozai_ymulti_9回目_試し/00_試し評価.csv          … 試し（区分ごとに少しずつ）
  評価用csv_Tozai_ymulti_9回目/01_基準変更_t33.csv            … 4 の値が動く行・今のラベルが離れる行
  評価用csv_Tozai_ymulti_9回目/02_走行中は駅で調整.csv        … 1〜3 の行
  評価用csv_Tozai_ymulti_9回目/03_基準変更_t33_モードだけ.csv … 4 の残り

  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t33_ymulti.py --workers 12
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
os.environ.setdefault("YMULTI_TOZAI_TT", "8")
sys.path.insert(0, ROOT)

import generate_eval_csv_tozai_holes6_ymulti as H      # noqa: E402  （_value・_hole・_write を使う）

RUN_EVERY = 2
DQN_RUN = "data_ma_ymulti_tozai/20261216083518_split"
DRIVERS = ("rule", "rule_t32", "dqn9000", "dqn10000")
TOL = 0.15
GAP = 0.25
QUOTA = {"Z1定刻に遅れそうな惰行（v19）": 50, "Z2前詰まりの目安が外れる（v15）": 35, "Z3案Cが外れる": 30, "Z4そのほか": 35}
TRIAL = {"Z1定刻に遅れそうな惰行（v19）": 4, "Z2前詰まりの目安が外れる（v15）": 4, "Z3案Cが外れる": 3, "Z4そのほか": 4}


@contextlib.contextmanager
def _t33(CFG, on):
    old = CFG.T33_RUN_ON_SCHEDULE
    CFG.T33_RUN_ON_SCHEDULE = on
    try:
        yield
    finally:
        CFG.T33_RUN_ON_SCHEDULE = old


def _values_both(RR, CFG, rows):
    """状態（ノッチ → 行）の t33 と t32 の規則の値（ノッチ → 値）と、当たる規則の目印。"""
    v33, v32, tags = {}, {}, set()
    for a, r in rows.items():
        q = dict(r)
        q.pop("mode", None)
        with _t33(CFG, True):
            v33[a] = H._value(RR, dict(r))
            try:
                if RR.normal_late_coast_case(dict(q)) is not None:
                    tags.add("v19")
            except Exception:
                pass
        with _t33(CFG, False):
            v32[a] = H._value(RR, dict(r))
            try:
                if RR.spacing_front_case(dict(q)) is not None:
                    tags.add("v15")
                if RR.balance_case(dict(q)) is not None:
                    tags.add("案C")
            except Exception:
                pass
    return v33, v32, tags


def _zone(v33, v32, tags):
    """t33 で値が変わる状態の区分（変わらなければ None）。"""
    if max(abs(v33[a] - v32[a]) for a in v33) < TOL:
        return None
    if "v19" in tags:
        return "Z1定刻に遅れそうな惰行（v19）"
    if "v15" in tags:
        return "Z2前詰まりの目安が外れる（v15）"
    if "案C" in tags:
        return "Z3案Cが外れる"
    return "Z4そのほか"


def _run(task):
    """1本走らせ、区分に当たる歩の候補（走行3行）を返す（ワーカーで動かす）。"""
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import eval_ma_ymulti as E
        import rule_reward_ymulti as RR
        import reward_features_ymulti as rf
        import config_ymulti as CFG
        from actions import Actions
    assert CFG.T33_RUN_ON_SCHEDULE and CFG.TOZAI_TT == "8", "t33・8時台で動かす（YMULTI_T33=0・YMULTI_TOZAI_TT=7 になっていないか）"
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
    t33_driver = task["driver"] == "rule"         # 規則どおり（t33）だけ t33 の設定で操作を選ぶ。ほかは t32 の設定（DQN は t32 で学んだ）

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
                    v33, v32, tags = _values_both(RR, CFG, rows)
                    z = _zone(v33, v32, tags)
                    if z is not None:
                        c = rows.get(C_) or next(iter(rows.values()))
                        key = (u.name, int(rf._f(c, "section")), int(rf._f(c, "position") * 1000.0 // 50), z)
                        if key not in seen:
                            seen.add(key)
                            h = H._hole(v33, nn)
                            out = []
                            for a, r in rows.items():
                                r = dict(r)
                                r["run_id"] = f"t33__{task['tag']}__{u.name}"
                                r["cov_stratum"] = f"{z}|{int(rf._f(c, 'section'))}|{task['driver']}"
                                r["_rule"], r["_nn"], r["_t32"] = v33[a], nn[a], v32[a]
                                out.append(r)
                            info = {"zone": z, "where": int(rf._f(c, "section")), "driver": task["driver"], "tag": task["tag"],
                                    "train": u.name, "hole": h, "T": float(c.get("time") or 0.0), "x": float(c.get("position") or 0.0),
                                    "v0": v0, "v_std": rf._f(c, "v_std"), "dev": rf._f(c, "headway_deviation"),
                                    "delay": rf._f(c, "total_delay"), "phase": str(c.get("phase", ""))[:6], "tags": "・".join(sorted(tags))}
                            for a in rows:
                                info[f"t33_{N[a]}"] = round(v33[a], 3)
                                info[f"t32_{N[a]}"] = round(v32[a], 3)
                                info[f"NN_{N[a]}"] = round(nn[a], 3)
                            found.append({**info, "rows": out})
            if t33_driver:
                return self.base.act(env, u, sim_)
            with _t33(CFG, False):
                return self.base.act(env, u, sim_)

    scen = task["scen"]
    drv = task["driver"]
    if drv.startswith("dqn"):
        drivers = [Capture(E.make_driver("dqn", int(drv[3:]))) for _ in scen["trains"]]
    else:
        drivers = [Capture(E.make_driver("rule")) for _ in scen["trains"]]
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
    """今の東西線の学習データの出どころ（評価済み）のうち、t33 で基準が変わる走行中の行（changed_in_v35・元の鍵のまま）。
    （値が動くか今のラベルが t33 の規則から離れる行, モードだけ変わる行）を返す。"""
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import prompt_versions_ymulti as PV
        import rule_reward_ymulti as RR
        import reward_features_ymulti as rf
        import config_ymulti as CFG
        from refresh_train_data_ymulti import SOURCES, source_files
    first, rest = [], []
    for src, gen in SOURCES:
        if "Tozai" not in src or PV.ORDER[gen] >= PV.ORDER["v35"]:
            continue
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", keep_default_na=False)
            d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
            m = PV.changed_in_v35(d, gen)
            for _i, r in d[m].iterrows():
                raw = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.to_dict().items()}
                for k in [k for k in raw if k == "source_file" or k.startswith("source_file.")]:
                    raw.pop(k, None)           # source_file の列は書かない（評価ランナーが先頭に自分で書く）
                raw["_old"] = float(r["reward"])
                try:
                    q = dict(PV._current_form(raw, gen))
                    q.pop("mode", None)
                    with _t33(CFG, True):
                        raw["_rule"], m33 = float(RR.evaluate(dict(q))), rf.decide_mode(dict(q))
                    with _t33(CFG, False):
                        raw["_t32"], m32 = float(RR.evaluate(dict(q))), rf.decide_mode(dict(q))
                except Exception:
                    raw["_rule"] = raw["_t32"] = float("nan")
                    m33 = m32 = ""
                raw["_file"] = src
                raw["_modes"] = f"{m32}→{m33}"
                big = (abs(raw["_rule"] - raw["_t32"]) >= TOL) or (abs(raw["_old"] - raw["_rule"]) > GAP)
                raw["cov_stratum"] = "基準変更_t33" if big else "基準変更_t33_モードだけ"
                (first if big else rest).append(raw)
    return first, rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--random", type=int, default=30, help="学習のエピソード（sample_train_episode_tozai）の数（走らせ方ごと）")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out-dir", default="評価用csv_Tozai_ymulti_9回目")
    ap.add_argument("--trial-dir", default="評価用csv_Tozai_ymulti_9回目_試し")
    ap.add_argument("--cases", nargs="*", default=None, help="協調のテストケースを絞る（試し用）")
    ap.add_argument("--reuse", action="store_true", help="候補（参考/候補.pkl）を使い回す")
    ap.add_argument("--skip-changed", action="store_true", help="基準変更の行（01・03）を作らない")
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
    assert CFG.ROUTE == "tozai" and CFG.TOZAI_TT == "8" and PY.PROMPT_VERSION == "t33", (CFG.ROUTE, CFG.TOZAI_TT, PY.PROMPT_VERSION)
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
        print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × {', '.join(DRIVERS)}・プロンプト {PY.PROMPT_VERSION}・{CFG.TIME_PERIOD_JA}）", flush=True)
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
    if len(cdf):
        print("候補（区分 × 穴の強さ〔2 強い・1 弱い・0 なし〕）:\n" + cdf.groupby(["zone", "hole"]).size().unstack(fill_value=0).to_string(), flush=True)
        print("候補（区分 × 区間）:\n" + cdf.groupby(["zone", "where"]).size().unstack(fill_value=0).to_string(), flush=True)
        print("候補（区分 × 走らせ方）:\n" + cdf.groupby(["zone", "driver"]).size().unstack(fill_value=0).to_string(), flush=True)
    cols = [c for c in list(rf.RAW_COLS) + ["cov_stratum"] if c != "source_file"]
    trial = _select(found, TRIAL, rng)
    main_ = _select(found, QUOTA, rng, exclude=set(trial))
    os.makedirs(a.trial_dir, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)
    for name, picks, d in (("00_試し評価.csv", trial, a.trial_dir), ("02_走行中は駅で調整.csv", main_, a.out_dir)):
        rows = [r for k in picks for r in found[k]["rows"]]
        H._write(rows, os.path.join(d, name), cols)
        info = pd.DataFrame([{k: v for k, v in found[k].items() if k != "rows"} for k in picks])
        os.makedirs(os.path.join(d, "参考"), exist_ok=True)
        info.to_csv(os.path.join(d, "参考", f"状態の一覧_{name}"), index=False, encoding="utf-8-sig")
        if not rows:
            print(f"\n{os.path.join(d, name)}: 0 行")
            continue
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2],
                              "t33": r["_rule"], "t32": r["_t32"], "報酬NN": r["_nn"]} for r in rows])
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態・強い穴 {int((info.hole == 2).sum())}・"
              f"弱い穴 {int((info.hole == 1).sum())}・穴でない {int((info.hole == 0).sum())}）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("t33", "size"), t33=("t33", "mean"), t32=("t32", "mean"),
                                                   報酬NN=("報酬NN", "mean")).round(2).to_string(), flush=True)
    if not a.skip_changed:
        first, rest = _changed_rows()
        for name, ch in (("01_基準変更_t33.csv", first), ("03_基準変更_t33_モードだけ.csv", rest)):
            H._write(ch, os.path.join(a.out_dir, name), cols)
            if ch:
                t = pd.DataFrame([{"出どころ": r["_file"], "モード": r["_modes"], "ノッチ": str(r["current_notch"])[:2], "LLM": r["_old"],
                                   "t32": r["_t32"], "t33": r["_rule"]} for r in ch])
                print(f"\n{os.path.join(a.out_dir, name)}: {len(ch)} 行（元の鍵のまま）\n"
                      + t.groupby(["モード", "ノッチ"]).agg(n=("t33", "size"), LLM=("LLM", "mean"), t32=("t32", "mean"),
                                                         t33=("t33", "mean")).round(2).to_string())
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
