# -*- coding: utf-8 -*-
"""
v28（遅延時は前を走る列車も駅で間隔調整をして列車の間隔を一定にする）の LLM 評価用CSV（2026-11-26・利用者の判断・値は 11/26 に確定・
docs_マルチエージェント_設計.md §18.9）。写し v28_staging のコード（規則・プロンプト v28・マルチのシミュレータの _pub_hold）で作る。

作り:
  1. 状態を集める: マルチのシミュレータ（5駅・乖離の標準は --hw-std ma）で、協調のテスト M5_00〜M5_32 とランダムの乱れのエピソードを、
     全列車 規則どおり（v28 の1歩貪欲）と全列車 DQN（42,800）で走らせ、駅の発車判断の歩（最低停車時間を過ぎた歩）で「待機」「発車」を1歩ずつ試して
     2行を作る（環境は時刻と停車の秒を1秒進めてから、駅を出る前に生の状態を作るので、2行は同じ停車中の状態で操作だけが違う）。
     区分（行の状態で決める。後続がいて、状況①〔先行クリア残 ≦ 停止限界到達 − 30秒〕・ダイヤの発車時刻を過ぎていて・指令で待っていない）:
       続ける  : 発車予定を過ぎて留まっていて（超過が正）乖離 −60〜−10秒 … v28 で「そろうまで留まる」（待機0.85・発車0.4）
       そろった: 超過が正で乖離 −10〜+20秒                                … 発車（v27 と同じ）
       始め    : 乖離 −60秒以下                                           … 留まる（v27 と同じ）
       最初の歩: 超過0（最初に発車できる歩）で乖離 −60〜−10秒             … 発車（v28 は当たらない。留まり始めは −60秒のまま）
  2. 選ぶ: 区分 × 停車している駅 × 走らせ方ごとに順に配る。同じ列車の同じ停車からは区分ごとに1状態まで。
  3. v27 と v28 で規則の値が 0.15 以上動く今の学習データ（train_reward_csv_direct_Yamagata_ext5）の行を、元の鍵のまま書く（作り直しで古いラベルと置き換わる）。
出力（--out-dir。既定 評価用csv_Yamagata_v28）:
  00_試し評価.csv          … 試し（区分ごとに少しずつ。まずこれだけ評価して規則どおりかを確かめる → --trial-dir に分けて書く）
  01_基準変更_v28.csv      … 3 の行（元の鍵のまま）
  02_駅で間隔をそろえる.csv … 1・2 の行

  cd /home/haru1/apex-train/v28_staging
  YMULTI_ROUTE=ext5 CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_v28_ymulti.py --workers 12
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
TRAIN_DIR = "train_reward_csv_direct_Yamagata_ext5"
TOL = 0.15
QUOTA = {"続ける": 110, "そろった": 50, "始め": 30, "最初の歩": 30}
TRIAL = {"続ける": 12, "そろった": 8, "始め": 4, "最初の歩": 8}


def _zone(raw, RR, rf, CFG):
    """行の状態の区分（当たらなければ None）。"""
    f = lambda k, d=0.0: rf._f(raw, k, d)
    if f("is_dwelling") < 0.5 or f("dwell_elapsed") < f("dwell_min", CFG.DWELL_MIN):
        return None
    if "後続列車なし" in str(raw.get("backward_info", "")):
        return None
    if rf.before_sched_dep(raw) or RR.dispatch_hold_waiting(raw):
        return None
    if f("forward_clear_remaining_time") > f("time_to_stop_limit") - 30.0:
        return None
    dev, over = f("headway_deviation"), rf.dwell_over_plan(raw)
    if dev <= -CFG.SPACING_HOLD_DEVIATION_S:
        return "始め"
    if over > 0.0 and dev <= -CFG.SPACING_HOLD_END_S:
        return "続ける"
    if over > 0.0 and dev <= 20.0:
        return "そろった"
    if over <= 0.0 and dev <= -CFG.SPACING_HOLD_END_S:
        return "最初の歩"
    return None


def _run(task):
    """1本走らせ、駅の発車判断の歩の候補（2行ずつ）を返す（ワーカーで動かす）。"""
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import eval_ma_ymulti as E
        import multi_train_sim_ymulti as MS
        import rule_reward_ymulti as RR
        import reward_features_ymulti as rf
        import config_ymulti as CFG
        from actions import Actions
    if "sim" not in E._W:
        cfg = {"dqn_run": E.EXT5_DQN_RUN, "dqn_cycle": 42800, "est": "tstd", "rule_score": False, "dqn_horizon": "base",
               "clear_cache": True, "hw_std": "ma"}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E._init_worker(cfg)
    E._reset_approx_caches()
    sim = E._W["sim"]
    B_, P_ = int(Actions.deceleration), int(Actions.acceleration)
    found = []
    seen = set()

    class Capture:
        def __init__(self, base):
            self.base, self.name = base, base.name

        def reset(self):
            self.base.reset()

        def act(self, env, u, sim_):
            if env.is_dwelling and not getattr(u, "takeover", False):
                forb = list(env.forbidden_action)
                if not forb[P_]:
                    snap = env.snapshot()
                    rows = {}
                    mode0 = env.reward_mode
                    for a in (B_, P_):
                        env.restore(snap)
                        env.begin_step(a)
                        env.advance()
                        env.finish_step()
                        rows[a] = dict(env.last_raw_state)
                    env.restore(snap)
                    env.reward_mode = mode0
                    z = _zone(rows[B_], RR, rf, CFG)
                    key = (u.name, env.dwell_station_index, z)
                    if z is not None and key not in seen:
                        seen.add(key)
                        rid = f"v28__{task['tag']}__{u.name}"
                        out = []
                        for a in (B_, P_):
                            r = rows[a]
                            r["run_id"] = rid
                            r["cov_stratum"] = f"{z}|駅{env.dwell_station_index}|{task['driver']}"
                            out.append(r)
                        found.append({"zone": z, "station": int(env.dwell_station_index), "driver": task["driver"], "tag": task["tag"],
                                      "train": u.name, "dev": float(rows[B_].get("headway_deviation") or 0.0),
                                      "over": float(rf.dwell_over_plan(rows[B_])), "rows": out})
            return self.base.act(env, u, sim_)

    scen = task["scen"]
    drivers = [Capture(E.make_driver(task["driver"])) for _ in scen["trains"]]
    sim.setup(scen, drivers)
    sim.run()
    return found


def _changed_rows(workers):
    """v27 と v28 で規則の値が TOL 以上動く学習データの停車中の行（元の鍵のまま）。"""
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import prompt_versions_ymulti as PV
        import rule_reward_ymulti as RR
    rr27 = PV._frozen_v27()
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, TRAIN_DIR, "*.csv"))):
        df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
        dw = pd.to_numeric(df.get("is_dwelling"), errors="coerce").fillna(0) >= 0.5
        for i, r in df[dw].iterrows():
            raw = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.to_dict().items()}
            try:
                vn = RR.evaluate(dict(raw), mode="hold_at_station")
                vo = rr27.evaluate(dict(raw), mode="hold_at_station")
            except Exception:
                continue
            if abs(vn - vo) >= TOL:
                raw["cov_stratum"] = "基準変更_v28"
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
        by[(c["zone"], c["station"], c["driver"])].append(k)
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
    ap.add_argument("--random", type=int, default=100, help="ランダムの乱れのエピソードの数（走らせ方ごと）")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out-dir", default="評価用csv_Yamagata_v28")
    ap.add_argument("--trial-dir", default="評価用csv_Yamagata_v28_試し")
    ap.add_argument("--cases", nargs="*", default=None, help="協調のテストのケースを絞る（確かめ用）")
    ap.add_argument("--candidates-only", default=None, metavar="PATH",
                    help="選ばずに候補（2行ずつ・区分つき）をすべて PATH に書いて終わる（報酬NN の確かめ用。--cases none でランダムのエピソードだけ）")
    a = ap.parse_args()
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import config_ymulti as CFG
        import reward_features_ymulti as rf
        import rule_reward_ymulti as RR
        import ma_scenarios_ymulti as MSC
        import prompt_ymulti as PY
    assert CFG.ROUTE == "ext5" and PY.PROMPT_VERSION == "v28", (CFG.ROUTE, PY.PROMPT_VERSION)
    t0 = time.time()
    rng = random.Random(a.seed)
    scens = [(s["name"], s) for s in MSC.ma_cases() if (a.cases is None or s["name"] in a.cases)]
    if a.cases == ["none"]:
        scens = []
    scens += [(f"R{k:03d}", dict(MSC.sample_eval_episode_ext5(rng), name=f"R{k:03d}")) for k in range(a.random)]
    tasks = [{"scen": s, "driver": d, "tag": f"{nm}_{d}"} for nm, s in scens for d in ("rule", "dqn")]
    print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × 規則どおり・DQN 42,800・プロンプト {PY.PROMPT_VERSION}）", flush=True)
    found = []
    with ProcessPoolExecutor(a.workers) as ex:      # max_tasks_per_child を使うと 3.11 でワーカーの入れ替えのあと止まった（11/26）
        for k, f in enumerate(ex.map(_run, tasks, chunksize=1), 1):
            found += f
            if k % 50 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"} for c in found])
    if a.candidates_only:
        allrows = [dict(r, cov_stratum=r["cov_stratum"]) for c in found for r in c["rows"]]
        _write(allrows, a.candidates_only, list(rf.RAW_COLS) + ["cov_stratum"])
        print(f"候補 {len(found)} 状態（{len(allrows)} 行）→ {a.candidates_only}\n" + cdf.groupby(["zone", "driver"]).size().to_string(), flush=True)
        return 0
    print("候補（区分 × 駅 × 走らせ方）:\n" + cdf.groupby(["zone", "station", "driver"]).size().unstack(fill_value=0).to_string(), flush=True)
    trial = _select(found, TRIAL, rng)
    main_ = _select(found, QUOTA, rng, exclude=set(trial))
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.trial_dir, exist_ok=True)
    for name, picks, d in (("00_試し評価.csv", trial, a.trial_dir), ("02_駅で間隔をそろえる.csv", main_, a.out_dir)):
        rows = [r for k in picks for r in found[k]["rows"]]
        _write(rows, os.path.join(d, name), cols)
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2],
                              "規則v28": RR.evaluate(dict(r), mode="hold_at_station")} for r in rows])
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("規則v28", "size"), 規則=("規則v28", "mean")).round(2).to_string(), flush=True)
    ch = _changed_rows(a.workers)
    if ch:
        cols0 = list(rf.RAW_COLS) + [c for c in ("episode_result", "fail_avoidable", "mode", "reward", "reason") if c in ch[0]] + ["cov_stratum"]
        _write(ch, os.path.join(a.out_dir, "01_基準変更_v28.csv"), cols0)
        chd = pd.DataFrame([{"ノッチ": str(r.get("current_notch"))[:2], "旧": r["_old"], "新": r["_new"], "LLM": r.get("reward")} for r in ch])
        print(f"\n{os.path.join(a.out_dir, '01_基準変更_v28.csv')}: {len(ch)} 行（元の鍵のまま）\n"
              + chd.groupby("ノッチ").agg(n=("新", "size"), 旧=("旧", "mean"), 新=("新", "mean"), LLM=("LLM", lambda s: pd.to_numeric(s, errors='coerce').mean())).round(2).to_string(),
              flush=True)
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
