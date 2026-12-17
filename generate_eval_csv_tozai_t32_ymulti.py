# -*- coding: utf-8 -*-
"""
東西線 t32 の LLM 評価用CSV（8回目。2026-12-15・利用者の依頼「先行列車接近時に門前仲町-茅場町間で低速で走るのは良いが何度も加減速をしているのを
解決したいです」）。写し t32_staging/ から動かす（本体は学習中の M2 が読むので変えない）。出力は本体のフォルダ。

t32（東西線だけ・CFG.T32_STEEP_BAND・YMULTI_T32=0 で t31）:
  ①急な勾配の近く（先頭から200m 後ろ〜50m 前）では、団子運転の帯の下端を、その勾配でも各ノッチを CFG.T32_PHASE_S 秒以上続けられる幅まで下げる
    （stop_forecast_ymulti.t32_width・_band_low）
  ②急な下りでは、上端を超えて始めた制動を下端まで続け、帯の中・下端より遅いときは惰行で上がる（rule_reward_ymulti.t32_steep_down_case）

作り（generate_eval_csv_tozai_t31_ymulti.py の集め方を写した）:
  1. 状態を集める: マルチのシミュレータ（東西線）で、協調のテスト（MT_00〜MT_34）と学習のエピソード（sample_train_episode_tozai）を、
     全列車 規則どおり（t32）・DQN（M2 20261215005041_split の 9000・10000）で走らせ、2歩おきに許されるノッチを1歩ずつ試す（走行中3行）。
  2. 区分（その状態のどれかの行で、t32 と t31 の規則の値が 0.15 以上違う状態だけ。局面の名前で分ける）:
       Y1急な下り・制動を続ける    上端を超えて始めた制動を下端まで続ける（t32 で制動0.9）
       Y2急な下り・惰行で上がる    帯の中・下端より遅いときは惰行（t32 で力行0.4。t31 では下端より遅ければ力行0.9）
       Y3急な勾配・広げた帯        下端を下げた帯の中（t31 では下端より遅く力行0.9 だった速度）
       Y5駅間停車防止・急な下り    帯で走っていない駅間停車防止の表で、急な下りを上限より遅く走る（t32 で力行0.3。t31 では遅すぎで力行0.5）
       Y4そのほか                  上のどれでもないが値が変わる状態
  3. 選ぶ: 区分ごとに、報酬NN（本番＝7回目 種3。t31 の値を覚えている）と t32 の規則が食い違う状態から先に、区間 × 走らせ方を順に回して選ぶ。
  4. 基準変更: 今の東西線の学習データの出どころ（評価済み）のうち、t32 で値が 0.15 以上動く走行中の行（prompt_versions_ymulti.changed_in_v34）を
     元の鍵のまま書く（source_file の列は書かない＝評価ランナーが先頭に自分で書く）。
出力（本体のフォルダ）:
  評価用csv_Tozai_ymulti_8回目_試し/00_試し評価.csv … 試し（区分ごとに少しずつ）
  評価用csv_Tozai_ymulti_8回目/01_基準変更_t32.csv  … 4 の行
  評価用csv_Tozai_ymulti_8回目/02_急な勾配の帯.csv  … 1〜3 の行

  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python t32_staging/generate_eval_csv_tozai_t32_ymulti.py --workers 12
"""
import argparse
import contextlib
import io
import os
import random
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))            # 写し（t32_staging）。モジュールはここから読む
PROJ = os.path.dirname(ROOT) if os.path.basename(ROOT).endswith("_staging") else ROOT   # 出力は本体のフォルダへ
os.environ["YMULTI_ROUTE"] = "tozai"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, ROOT)

import generate_eval_csv_tozai_holes6_ymulti as H      # noqa: E402  （_value・_hole・_write を使う）

RUN_EVERY = 2
DQN_RUN = "data_ma_ymulti_tozai/20261215005041_split"
DRIVERS = ("rule", "dqn9000", "dqn10000")
TOL = 0.15
QUOTA = {"Y1急な下り・制動を続ける": 45, "Y2急な下り・惰行で上がる": 35, "Y3急な勾配・広げた帯": 50,
         "Y5駅間停車防止・急な下り": 30, "Y4そのほか": 15}
TRIAL = {"Y1急な下り・制動を続ける": 4, "Y2急な下り・惰行で上がる": 3, "Y3急な勾配・広げた帯": 4,
         "Y5駅間停車防止・急な下り": 3, "Y4そのほか": 1}


def _values_both(RR, CFG, rows):
    """状態（ノッチ → 行）の t32 と t31 の規則の値（ノッチ → 値）と、t32 の局面の名前の一覧。"""
    v32, v31, names = {}, {}, []
    for a, r in rows.items():
        v32[a] = H._value(RR, dict(r))
        CFG.T32_STEEP_BAND = False
        try:
            v31[a] = H._value(RR, dict(r))
        finally:
            CFG.T32_STEEP_BAND = True
        q = dict(r)
        q.pop("mode", None)
        try:
            fc = RR.forecast_case(dict(q))
            if fc is not None:
                names.append(fc[0])
            ad = RR.t32_anti_down_case(dict(q))
            if ad is not None:
                names.append(ad[0])
        except Exception:
            pass
    return v32, v31, names


def _zone(v32, v31, names):
    """t32 で値が変わる状態の区分（変わらなければ None）。"""
    if max(abs(v32[a] - v31[a]) for a in v32) < TOL:
        return None
    if any("下端まで制動を続けてから惰行に移る" in s for s in names):
        return "Y1急な下り・制動を続ける"
    if any(("急な下りなので惰行で上がる" in s) or ("（急な下り。惰行で上端まで上がる）" in s) for s in names):
        return "Y2急な下り・惰行で上がる"
    if any("駅間停車防止・急な下りで" in s for s in names):
        return "Y5駅間停車防止・急な下り"
    if names:
        return "Y3急な勾配・広げた帯"
    return "Y4そのほか"


def _run(task):
    """1本走らせ、区分に当たる歩の候補（走行3行）を返す（ワーカーで動かす）。"""
    sys.path.insert(0, ROOT)
    os.chdir(PROJ)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import eval_ma_ymulti as E
        import rule_reward_ymulti as RR
        import reward_features_ymulti as rf
        import config_ymulti as CFG
        from actions import Actions
    assert CFG.T32_STEEP_BAND, "t32 が入っていません（YMULTI_T32=0 になっていないか）"
    assert os.path.dirname(os.path.abspath(RR.__file__)) == ROOT, RR.__file__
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
                    v32, v31, names = _values_both(RR, CFG, rows)
                    z = _zone(v32, v31, names)
                    if z is not None:
                        c = rows.get(C_) or next(iter(rows.values()))
                        key = (u.name, int(rf._f(c, "section")), int(rf._f(c, "position") * 1000.0 // 50), z)
                        if key not in seen:
                            seen.add(key)
                            h = H._hole(v32, nn)
                            out = []
                            for a, r in rows.items():
                                r = dict(r)
                                r["run_id"] = f"t32__{task['tag']}__{u.name}"
                                r["cov_stratum"] = f"{z}|{int(rf._f(c, 'section'))}|{task['driver']}"
                                r["_rule"], r["_nn"], r["_t31"] = v32[a], nn[a], v31[a]
                                out.append(r)
                            info = {"zone": z, "where": int(rf._f(c, "section")), "driver": task["driver"], "tag": task["tag"],
                                    "train": u.name, "hole": h, "T": float(c.get("time") or 0.0), "x": float(c.get("position") or 0.0),
                                    "v0": v0, "grade": rf._f(c, "current_gradient"), "coast_accel": rf._f(c, "coast_accel"),
                                    "band_low": c.get("fc_band_low"), "band_top": c.get("fc_band_top"),
                                    "case": names[0] if names else ""}
                            for a in rows:
                                info[f"t32_{N[a]}"] = round(v32[a], 3)
                                info[f"t31_{N[a]}"] = round(v31[a], 3)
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
    """今の東西線の学習データの出どころ（評価済み）のうち、t32 で値が 0.15 以上動く走行中の行（changed_in_v34・元の鍵のまま）。"""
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
            m = PV.changed_in_v34(d, gen)
            for _i, r in d[m].iterrows():
                raw = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.to_dict().items()}
                for k in [k for k in raw if k == "source_file" or k.startswith("source_file.")]:
                    raw.pop(k, None)           # source_file の列は書かない（評価ランナーが先頭に自分で書く）
                raw["cov_stratum"] = "基準変更_t32"
                raw["_old"] = float(r["reward"])
                try:
                    raw["_rule"] = H._value(RR, raw)
                    CFG.T32_STEEP_BAND = False
                    try:
                        raw["_t31"] = H._value(RR, raw)
                    finally:
                        CFG.T32_STEEP_BAND = True
                except Exception:
                    raw["_rule"] = raw["_t31"] = float("nan")
                raw["_file"] = src
                out.append(raw)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--random", type=int, default=30, help="学習のエピソード（sample_train_episode_tozai）の数（走らせ方ごと）")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out-dir", default="評価用csv_Tozai_ymulti_8回目")
    ap.add_argument("--trial-dir", default="評価用csv_Tozai_ymulti_8回目_試し")
    ap.add_argument("--cases", nargs="*", default=None, help="協調のテストケースを絞る（試し用）")
    ap.add_argument("--reuse", action="store_true", help="候補（参考/候補.pkl）を使い回す")
    ap.add_argument("--skip-01", action="store_true", help="基準変更の行（01）を作らない")
    a = ap.parse_args()
    os.chdir(PROJ)
    import pickle
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import config_ymulti as CFG
        import reward_features_ymulti as rf
        import ma_scenarios_ymulti as MSC
        import prompt_ymulti as PY
    assert CFG.ROUTE == "tozai" and PY.PROMPT_VERSION == "t32", (CFG.ROUTE, PY.PROMPT_VERSION)
    assert os.path.dirname(os.path.abspath(PY.__file__)) == ROOT, PY.__file__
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
        print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × {', '.join(DRIVERS)}・プロンプト {PY.PROMPT_VERSION}・"
              f"T32_PHASE_S {CFG.T32_PHASE_S:g}）", flush=True)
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
    for name, picks, d in (("00_試し評価.csv", trial, a.trial_dir), ("02_急な勾配の帯.csv", main_, a.out_dir)):
        rows = [r for k in picks for r in found[k]["rows"]]
        H._write(rows, os.path.join(d, name), cols)
        info = pd.DataFrame([{k: v for k, v in found[k].items() if k != "rows"} for k in picks])
        os.makedirs(os.path.join(d, "参考"), exist_ok=True)
        info.to_csv(os.path.join(d, "参考", f"状態の一覧_{name}"), index=False, encoding="utf-8-sig")
        if not rows:
            print(f"\n{os.path.join(d, name)}: 0 行")
            continue
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2],
                              "t32": r["_rule"], "t31": r["_t31"], "報酬NN": r["_nn"]} for r in rows])
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態・強い穴 {int((info.hole == 2).sum())}・"
              f"弱い穴 {int((info.hole == 1).sum())}・穴でない {int((info.hole == 0).sum())}）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("t32", "size"), t32=("t32", "mean"), t31=("t31", "mean"),
                                                   報酬NN=("報酬NN", "mean")).round(2).to_string(), flush=True)
    if not a.skip_01:
        ch = _changed_rows()
        H._write(ch, os.path.join(a.out_dir, "01_基準変更_t32.csv"), cols)
        if ch:
            t = pd.DataFrame([{"出どころ": r["_file"], "ノッチ": str(r["current_notch"])[:2], "LLM": r["_old"], "t31": r["_t31"],
                               "t32": r["_rule"]} for r in ch])
            print(f"\n{os.path.join(a.out_dir, '01_基準変更_t32.csv')}: {len(ch)} 行（元の鍵のまま）\n"
                  + t.groupby(["出どころ", "ノッチ"]).agg(n=("t32", "size"), LLM=("LLM", "mean"), t31=("t31", "mean"),
                                                         t32=("t32", "mean")).round(2).to_string())
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
