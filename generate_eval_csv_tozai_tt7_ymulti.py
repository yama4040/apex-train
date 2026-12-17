# -*- coding: utf-8 -*-
"""
東西線 7時台の LLM 評価用CSV（10回目。2026-12-17・利用者の依頼「一つの DQN で学習できるよう、追加の評価データを作成し、
現在の評価が終了後評価を開始できるようにしてください」）。

ねらい:
  今の報酬NN（本番＝8回目 種1）は8時台の状態だけで学んだ。7時台の型（YMULTI_TOZAI_TT=7・運転時分 80・85・140・60秒・停車 60・45・45・60・50秒・
  運転間隔150秒・余裕時分 3〜9秒/区間）の状態に当てると、どれかのノッチで規則から 0.3 以上ずれる状態が 25%（8時台 20%）あり、
  減速フェーズと通常運転が弱い（logs/tozai_20261217/tt7/nn_coverage_tt.py）。7時台・8時台を1つの DQN で学ぶには、7時台の状態の
  LLM のラベルが要る。プロンプトは t33（東西線の既定）・7時台の値（評価ランナーも YMULTI_TOZAI_TT=7 で動かす）。

作り（generate_eval_csv_tozai_holes6_ymulti.py・generate_eval_csv_tozai_t33_ymulti.py の集め方を写した）:
  1. 状態を集める: マルチのシミュレータ（東西線・7時台）で、新しい協調のテストケース（TC7_00〜TC7_32）と学習のエピソード
     （sample_train_episode_tozai。東陽町で1本が60〜120秒遅れて後ろが最小の間隔で詰まる場面を含む）を、
     全列車 規則どおり（t33）・DQN（M2 20261216083518_split の 5000・10000。8時台・t32 で学んだので t32 の設定で動かす）・ATO で走らせ、
     走行中は2歩おきに許されるノッチを1歩ずつ試し（3行）、停車中は待機・発車を試す（2行）。
  2. 区分: 走行中は フェーズ（駅出発直後・巡航・次駅への減速）× 運転モード、停車中は 指令の有無。
     穴の強さ（H._hole: 2＝報酬NN と規則で最良のノッチが入れ替わり、どちらも 0.3 以上の差 / 1＝どれかのノッチで 0.3 以上ずれる / 0＝ずれない）。
  3. 選ぶ: 区分ごとに √(候補の数) で配り、穴の強い順に、区間（駅）× 走らせ方を順に回して選ぶ。穴でない状態も区分の 1/4 まで入れる
     （7時台で報酬NN が当たっている所のラベルも、7時台の値を学ぶ手がかりになる）。
出力:
  評価用csv_Tozai7_ymulti_10回目_試し/00_試し評価.csv   … 試し（区分ごとに少しずつ）
  評価用csv_Tozai7_ymulti_10回目/01_7時台の走行.csv     … 走行中（3ノッチ）
  評価用csv_Tozai7_ymulti_10回目/02_7時台の停車.csv     … 停車中（待機・発車）
  学習データへの取り込みは7時台の設定（YMULTI_TOZAI_TT=7）で特徴量を作る（refresh_train_data_ymulti の7時台の出どころ・
  train_reward_network_tozai_ymulti の "tozai7"）。8時台の学習データ置き場には混ぜない。

  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai YMULTI_TOZAI_TT=7 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_tt7_ymulti.py --workers 12
"""
import argparse
import contextlib
import io
import math
import os
import random
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ["YMULTI_ROUTE"] = "tozai"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["YMULTI_TOZAI_TT"] = "7"          # 7時台の型（ワーカーにも引き継がれる）
sys.path.insert(0, ROOT)

import generate_eval_csv_tozai_holes6_ymulti as H      # noqa: E402  （_value・_hole・_write を使う）

RUN_EVERY = 2
DQN_RUN = "data_ma_ymulti_tozai/20261216083518_split"
DRIVERS = ("rule", "dqn5000", "dqn10000", "ato")
RUN_TOTAL = 180            # 走行中の状態の数（3行ずつ）
DWELL_TOTAL = 40           # 停車中の状態の数（2行ずつ）
TRIAL_RUN, TRIAL_DWELL = 8, 4
NONHOLE_SHARE = 0.25
PHASES = (("駅出発直後", "出発直後"), ("巡航", "巡航"), ("次駅への減速", "減速"))


@contextlib.contextmanager
def _t33(CFG, on):
    old = CFG.T33_RUN_ON_SCHEDULE
    CFG.T33_RUN_ON_SCHEDULE = on
    try:
        yield
    finally:
        CFG.T33_RUN_ON_SCHEDULE = old


def _run_zone(row, rf):
    ph = str(row.get("phase", ""))
    pg = next((short for key, short in PHASES if ph.startswith(key)), None)
    if pg is None:
        return None
    r = dict(row)
    r.pop("mode", None)
    return f"走行|{pg}|{rf.decide_mode(r)}"


def _dwell_zone(row):
    return "停車|指令あり" if str(row.get("dispatch_type") or "none") != "none" else "停車|指令なし"


def _run(task):
    """1本走らせ、候補（走行3行・停車2行）を返す（ワーカーで動かす）。"""
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import eval_ma_ymulti as E
        import reward_features_ymulti as rf
        import rule_reward_ymulti as RR
        import config_ymulti as CFG
        from actions import Actions
    assert CFG.TOZAI_TT == "7" and CFG.T33_RUN_ON_SCHEDULE, (CFG.TOZAI_TT, CFG.T33_RUN_ON_SCHEDULE)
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
    rule_driver = task["driver"] == "rule"

    def _try(env, acts):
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

    def _cand(u, z, where, rows, rv, nn, h, v0, first):
        out = []
        for a, r in rows.items():
            r = dict(r)
            r["run_id"] = f"tt7__{task['tag']}__{u.name}"
            r["cov_stratum"] = f"{z}|{where}|{task['driver']}"
            r["_rule"], r["_nn"] = rv[a], nn[a]
            out.append(r)
        info = {"zone": z, "where": where, "driver": task["driver"], "tag": task["tag"], "train": u.name, "hole": h,
                "T": float(first.get("time") or 0.0), "x": float(first.get("position") or 0.0), "v0": v0,
                "v_std": first.get("v_std"), "delay": first.get("total_delay"), "dev": first.get("headway_deviation"),
                "phase": str(first.get("phase", ""))[:6], "dispatch": str(first.get("dispatch_type") or "")}
        for a in rows:
            info[f"規則_{N[a]}"] = round(rv[a], 3)
            info[f"NN_{N[a]}"] = round(nn[a], 3)
        return {**info, "rows": out}

    class Capture:
        def __init__(self, base):
            self.base, self.name = base, base.name

        def reset(self):
            self.base.reset()

        def act(self, env, u, sim_):
            if not getattr(u, "takeover", False):
                forb = list(env.forbidden_action)
                if env.is_dwelling:
                    if not forb[P_] and env.dwell_elapsed >= 1.0:
                        rows, nn = _try(env, (B_, P_))
                        rv = {a: H._value(RR, r) for a, r in rows.items()}
                        h = H._hole(rv, nn)
                        z = _dwell_zone(rows[B_])
                        st = int(env.dwell_station_index)
                        el = int(float(env.dwell_elapsed) // 30)
                        key = (u.name, "駅", st, el if h == 0 else -1, z, h)
                        if key not in seen:
                            seen.add(key)
                            found.append(_cand(u, z, st, rows, rv, nn, h, float(env.speed), rows[B_]))
                else:
                    nstep[u.name] += 1
                    acts = tuple(a for a in (C_, P_, B_) if not forb[a])
                    if nstep[u.name] % RUN_EVERY == 0 and len(acts) >= 2:
                        v0 = float(env.speed)
                        rows, nn = _try(env, acts)
                        rv = {a: H._value(RR, r) for a, r in rows.items()}
                        h = H._hole(rv, nn)
                        c = rows.get(C_) or next(iter(rows.values()))
                        z = _run_zone(c, rf)
                        if z is not None:
                            sec = int(rf._f(c, "section"))
                            key = (u.name, "走行", sec, int(rf._f(c, "position") * 1000.0 // 200), z, h)
                            if key not in seen:
                                seen.add(key)
                                found.append(_cand(u, z, sec, rows, rv, nn, h, v0, c))
            if rule_driver:
                return self.base.act(env, u, sim_)
            with _t33(CFG, False):                # DQN・ATO は t32 の設定で動かす（DQN は t32 の報酬で学んだ）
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


def _quota(found, total, prefix, min_n=4):
    """区分ごとの数（√ 候補の数〔穴 ＋ 穴でないの 1/4〕に比べる）。"""
    cnt = defaultdict(float)
    for c in found:
        if c["zone"].startswith(prefix):
            cnt[c["zone"]] += 1.0 if c["hole"] > 0 else 0.25
    if not cnt:
        return {}
    w = {z: math.sqrt(n) for z, n in cnt.items()}
    s = sum(w.values())
    q = {z: max(min_n, int(round(total * v / s))) for z, v in w.items()}
    return q


def _select(found, quota, rng, exclude=()):
    """区分ごとに、穴の強い順（強い → 弱い → 穴でない〔区分の 1/4 まで〕）で、区間（駅）× 走らせ方を順に回して選ぶ。"""
    picks = []
    for z, n in quota.items():
        n_non = int(round(n * NONHOLE_SHARE))
        taken = 0
        for lv in (2, 1, 0):
            cap = (n - taken) if lv > 0 else min(n - taken, n_non)
            if cap <= 0:
                continue
            by = defaultdict(list)
            for k, c in enumerate(found):
                if k in exclude or c["zone"] != z or c["hole"] != lv:
                    continue
                by[(c["where"], c["driver"])].append(k)
            for v in by.values():
                rng.shuffle(v)
            groups = list(by)
            rng.shuffle(groups)
            got = 0
            while got < cap and any(by[g] for g in groups):
                for g in groups:
                    if by[g] and got < cap:
                        picks.append(by[g].pop())
                        got += 1
            taken += got
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--random", type=int, default=40, help="学習のエピソード（sample_train_episode_tozai）の数（走らせ方ごと）")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out-dir", default="評価用csv_Tozai7_ymulti_10回目")
    ap.add_argument("--trial-dir", default="評価用csv_Tozai7_ymulti_10回目_試し")
    ap.add_argument("--run-total", type=int, default=RUN_TOTAL)
    ap.add_argument("--dwell-total", type=int, default=DWELL_TOTAL)
    ap.add_argument("--cases", nargs="*", default=None, help="協調のテストケースを絞る（試し用）")
    ap.add_argument("--drivers", nargs="*", default=list(DRIVERS))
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
    assert CFG.ROUTE == "tozai" and CFG.TOZAI_TT == "7" and PY.PROMPT_VERSION == "t33", (CFG.ROUTE, CFG.TOZAI_TT, PY.PROMPT_VERSION)
    t0 = time.time()
    rng = random.Random(a.seed)
    pk = os.path.join(a.out_dir, "参考", "候補.pkl")
    if a.reuse:
        found = pickle.load(open(pk, "rb"))
        rng.random()
    else:
        scens = [(s["name"], s) for s in MSC.ma_cases() if a.cases is None or s["name"] in a.cases]
        assert all(n.startswith("TC7_") for n, _ in scens), "7時台の新しいテストケース（TC7_xx）で集める"
        scens += [(f"T{k:03d}", dict(MSC.sample_train_episode_tozai(rng), name=f"T{k:03d}")) for k in range(a.random)]
        tasks = [{"scen": s, "driver": d, "tag": f"{nm}_{d}"} for nm, s in scens for d in a.drivers]
        rng.shuffle(tasks)
        print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × {', '.join(a.drivers)}・プロンプト {PY.PROMPT_VERSION}・{CFG.TIME_PERIOD_JA}・"
              f"運転時分 {CFG.RUNNING_TIMES}・停車 {[CFG.std_dwell(k) for k in range(5)]}・運転間隔 {CFG.STD_DEPARTURE_INTERVAL:.0f}秒）", flush=True)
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
        print("候補（区分 × 走らせ方）:\n" + cdf.groupby(["zone", "driver"]).size().unstack(fill_value=0).to_string(), flush=True)
    q_run = _quota(found, a.run_total, "走行")
    q_dw = _quota(found, a.dwell_total, "停車", min_n=8)
    q_tr = {}
    for z, n in list(q_run.items()):
        q_tr[z] = 0
    for z in sorted(q_run, key=lambda z: -q_run[z])[:TRIAL_RUN]:
        q_tr[z] = 1
    for z in q_dw:
        q_tr[z] = max(1, TRIAL_DWELL // max(1, len(q_dw)))
    q_tr = {z: n for z, n in q_tr.items() if n > 0}
    trial = _select(found, q_tr, rng)
    run_p = _select(found, q_run, rng, exclude=set(trial))
    dw_p = _select(found, q_dw, rng, exclude=set(trial))
    print("区分ごとの数（走行）: " + "・".join(f"{z.split('|', 1)[1]} {n}" for z, n in q_run.items()), flush=True)
    print("区分ごとの数（停車）: " + "・".join(f"{z.split('|', 1)[1]} {n}" for z, n in q_dw.items()), flush=True)
    cols = [c for c in list(rf.RAW_COLS) + ["cov_stratum"] if c != "source_file"]
    os.makedirs(a.trial_dir, exist_ok=True)
    os.makedirs(a.out_dir, exist_ok=True)
    for name, picks, d in (("00_試し評価.csv", trial, a.trial_dir), ("01_7時台の走行.csv", run_p, a.out_dir),
                           ("02_7時台の停車.csv", dw_p, a.out_dir)):
        rows = [r for k in picks for r in found[k]["rows"]]
        H._write(rows, os.path.join(d, name), cols)
        info = pd.DataFrame([{k: v for k, v in found[k].items() if k != "rows"} for k in picks])
        os.makedirs(os.path.join(d, "参考"), exist_ok=True)
        info.to_csv(os.path.join(d, "参考", f"状態の一覧_{name}"), index=False, encoding="utf-8-sig")
        if not rows:
            print(f"\n{os.path.join(d, name)}: 0 行")
            continue
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[1] + "|" + r["cov_stratum"].split("|")[2],
                              "ノッチ": str(r["current_notch"])[:2], "規則": r["_rule"], "報酬NN": r["_nn"]} for r in rows])
        vals["差"] = (vals["規則"] - vals["報酬NN"]).abs()
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態・強い穴 {int((info.hole == 2).sum())}・"
              f"弱い穴 {int((info.hole == 1).sum())}・穴でない {int((info.hole == 0).sum())}）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("規則", "size"), 規則=("規則", "mean"), 報酬NN=("報酬NN", "mean"),
                                                   差=("差", "mean")).round(2).to_string(), flush=True)
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
