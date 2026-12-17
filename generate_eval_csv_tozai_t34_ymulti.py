# -*- coding: utf-8 -*-
"""
東西線 t34 の LLM 評価用CSV（11回目。2026-12-17・利用者の判断「t34を入れて、評価が終わったら学習を始めて」）。

t34（東西線だけ・CFG.T34_V19_TIGHT・YMULTI_T34=0 で t33）:
  通常運転の「定刻に遅れそうなときの惰行」（v19・rule_reward_ymulti.normal_late_coast_case）のしきい値を締める。
  t33 まで: v_std より2km/h 以上遅い・定刻に3秒以上遅れる見込み・駅の制動パターンまで力行の余地15秒以上 → t34: 1km/h・1秒・8秒。
  （t33 では、しきい値の手前の早めの惰行が0.9〜1.0 で、DQN は遅延なしでも v_std −1.5〜−6km/h で惰行して18秒遅れていた。
   logs/tozai_20261217/early_coast/）

作り（generate_eval_csv_tozai_t33_ymulti.py の集め方を写した）:
  1. 状態を集める: マルチのシミュレータ（東西線・--tt の時間帯）で、協調のテスト（TC{7,8}_00〜32）と学習のエピソード（sample_train_episode_tozai）を、
     全列車 規則どおり（t34）・規則どおり（t33）・DQN（M2 20261216083518_split の 9000・10000。t32 の報酬で学んだので t33・t34 を外して動かす）で走らせ、
     2歩おきに許されるノッチを1歩ずつ試す（走行中3行）。
  2. 区分（その状態のどれかの行で、t34 と t33 の規則の値が 0.15 以上違う状態だけ。判断した時点の値で、どのしきい値で新しく当たったかで分ける）:
       W1遅い1〜2km/h      v_std より1〜2km/h 遅い（t33 では「v_std の近く」）
       W2遅れ1〜3秒        定刻（目標の着時刻）に1〜3秒遅れる見込み
       W3力行の余地8〜15秒 駅の制動パターンまで力行の余地が8〜15秒（駅に近い）
       W4そのほか          上のどれでもないが値が変わる状態
  3. 選ぶ: 区分ごとに、報酬NN（本番＝8回目 種1。t33 までのしきい値を覚えている）と t34 の規則が食い違う状態から先に、区間 × 走らせ方を順に回して選ぶ。
  4. 基準変更（8時台だけ・--changed）: 今の東西線の学習データの出どころ（評価済み・世代 v35 まで）のうち、t34 で値が 0.15 以上動く走行中の行
     （prompt_versions_ymulti.changed_in_v36）を元の鍵のまま書く（source_file の列は書かない＝評価ランナーが先頭に自分で書く）。
     9回目（t33）の本評価が終わってから作る（logs/tozai_20261217/t34/after_eval_t34.sh が作る）。
出力:
  8時台（--tt 8）: 評価用csv_Tozai_ymulti_11回目_試し/00_試し評価.csv ・ 評価用csv_Tozai_ymulti_11回目/02_定刻に遅れそうな惰行.csv
                   評価用csv_Tozai_ymulti_11回目/01_基準変更_t34.csv（--changed-only）
  7時台（--tt 7）: 評価用csv_Tozai7_ymulti_11回目/02_定刻に遅れそうな惰行_7時台.csv（run_id の先頭 tt7__）

  cd /home/haru1/apex-train
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t34_ymulti.py --tt 8 --workers 12
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t34_ymulti.py --tt 7 --workers 12
  CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_t34_ymulti.py --tt 8 --changed-only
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
# 時間帯はモジュールを読む前に決める（設定・表は読み込むときに決まる）
for _k, _a in enumerate(sys.argv):
    if _a == "--tt" and _k + 1 < len(sys.argv):
        os.environ["YMULTI_TOZAI_TT"] = sys.argv[_k + 1]
os.environ.setdefault("YMULTI_TOZAI_TT", "8")
sys.path.insert(0, ROOT)

import generate_eval_csv_tozai_holes6_ymulti as H      # noqa: E402  （_value・_hole・_write を使う）

RUN_EVERY = 2
DQN_RUN = "data_ma_ymulti_tozai/20261216083518_split"
DRIVERS = ("rule", "rule_t33", "dqn9000", "dqn10000")
TOL = 0.15
ZONES = ("W1遅い1〜2km/h", "W2遅れ1〜3秒", "W3力行の余地8〜15秒", "W4そのほか")
QUOTA = {"8": {"W1遅い1〜2km/h": 35, "W2遅れ1〜3秒": 35, "W3力行の余地8〜15秒": 20, "W4そのほか": 15},
         "7": {"W1遅い1〜2km/h": 15, "W2遅れ1〜3秒": 15, "W3力行の余地8〜15秒": 10, "W4そのほか": 5}}
TRIAL = {"W1遅い1〜2km/h": 4, "W2遅れ1〜3秒": 4, "W3力行の余地8〜15秒": 3, "W4そのほか": 2}


@contextlib.contextmanager
def _flags(CFG, t33, t34):
    old = (CFG.T33_RUN_ON_SCHEDULE, CFG.T34_V19_TIGHT)
    CFG.T33_RUN_ON_SCHEDULE, CFG.T34_V19_TIGHT = t33, t34
    try:
        yield
    finally:
        CFG.T33_RUN_ON_SCHEDULE, CFG.T34_V19_TIGHT = old


def _v19_parts(RR, raw):
    """判断した時点の v19 の量（v_std との差・目標の着時刻からの遅れの見込み・力行の余地）。"""
    under = RR._f(raw, "v_std") - RR._f(raw, "current_speed")
    try:
        late = RR.projected_coast_delay_pre(raw) - RR.normal_late_target(raw)
    except Exception:
        late = float("nan")
    try:
        room, _d = RR.power_room(raw, max_s=15)
    except Exception:
        room = float("nan")
    return under, late, room


def _values_both(RR, CFG, rows):
    """状態（ノッチ → 行）の t34 と t33 の規則の値（ノッチ → 値）と、t34 で新しく当たる v19 のしきい値の区分。"""
    v34, v33, parts = {}, {}, None
    hit34 = hit33 = False
    for a, r in rows.items():
        q = dict(r)
        q.pop("mode", None)
        with _flags(CFG, True, True):
            v34[a] = H._value(RR, dict(r))
            try:
                if RR.normal_late_coast_case(dict(q)) is not None:
                    hit34 = True
                    if parts is None:
                        parts = _v19_parts(RR, dict(q))
            except Exception:
                pass
        with _flags(CFG, True, False):
            v33[a] = H._value(RR, dict(r))
            try:
                if RR.normal_late_coast_case(dict(q)) is not None:
                    hit33 = True
            except Exception:
                pass
    return v34, v33, (hit34 and not hit33), parts


def _zone(v34, v33, new_hit, parts):
    """t34 で値が変わる状態の区分（変わらなければ None）。"""
    if max(abs(v34[a] - v33[a]) for a in v34) < TOL:
        return None
    if new_hit and parts is not None:
        under, late, room = parts
        if 1.0 <= under < 2.0:
            return "W1遅い1〜2km/h"
        if 1.0 <= late < 3.0:
            return "W2遅れ1〜3秒"
        if 8.0 <= room < 15.0:
            return "W3力行の余地8〜15秒"
    return "W4そのほか"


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
    assert CFG.T34_V19_TIGHT and CFG.T33_RUN_ON_SCHEDULE and CFG.TOZAI_TT == task["tt"], "t34・t33 の東西線で動かす"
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
    drv = task["driver"]
    # 操作を選ぶときの旗: 規則どおり（t34）は t33・t34 とも入れる・規則どおり（t33）は t34 だけ外す・DQN は t32 の報酬で学んだので両方外す
    act_flags = {"rule": (True, True), "rule_t33": (True, False)}.get(drv, (False, False))
    pre = "tt7__t34__" if task["tt"] == "7" else "t34__"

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
                    with _flags(CFG, True, True):
                        rows, nn = self._try(env, acts)
                    v34, v33, new_hit, parts = _values_both(RR, CFG, rows)
                    z = _zone(v34, v33, new_hit, parts)
                    if z is not None:
                        c = rows.get(C_) or next(iter(rows.values()))
                        key = (u.name, int(rf._f(c, "section")), int(rf._f(c, "position") * 1000.0 // 50), z)
                        if key not in seen:
                            seen.add(key)
                            h = H._hole(v34, nn)
                            out = []
                            for a, r in rows.items():
                                r = dict(r)
                                r["run_id"] = f"{pre}{task['tag']}__{u.name}"
                                r["cov_stratum"] = f"{z}|{int(rf._f(c, 'section'))}|{drv}"
                                r["_rule"], r["_nn"], r["_t33"] = v34[a], nn[a], v33[a]
                                out.append(r)
                            under, late, room = parts if parts is not None else (float("nan"),) * 3
                            info = {"zone": z, "where": int(rf._f(c, "section")), "driver": drv, "tag": task["tag"],
                                    "train": u.name, "hole": h, "T": float(c.get("time") or 0.0), "x": float(c.get("position") or 0.0),
                                    "v0": v0, "v_std": rf._f(c, "v_std"), "under": under, "late": late, "room": room,
                                    "delay": rf._f(c, "total_delay"), "phase": str(c.get("phase", ""))[:6], "mode": str(c.get("mode", ""))}
                            for a in rows:
                                info[f"t34_{N[a]}"] = round(v34[a], 3)
                                info[f"t33_{N[a]}"] = round(v33[a], 3)
                                info[f"NN_{N[a]}"] = round(nn[a], 3)
                            found.append({**info, "rows": out})
            with _flags(CFG, *act_flags):
                return self.base.act(env, u, sim_)

    scen = task["scen"]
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
    """今の東西線（8時台）の学習データの出どころ（評価済み・世代 v35 まで）のうち、t34 で基準が変わる走行中の行（changed_in_v36・元の鍵のまま）。"""
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import prompt_versions_ymulti as PV
        import rule_reward_ymulti as RR
        import config_ymulti as CFG
        from refresh_train_data_ymulti import SOURCES, source_files
    rows = []
    for src, gen in SOURCES:
        if "Tozai" not in src or "Tozai7" in src or PV.ORDER[gen] >= PV.ORDER["v36"]:
            continue
        for p in source_files(src):
            d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig", keep_default_na=False)
            d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
            m = PV.changed_in_v36(d, gen)
            for _i, r in d[m].iterrows():
                raw = {k: (None if (isinstance(v, float) and v != v) else v) for k, v in r.to_dict().items()}
                for k in [k for k in raw if k == "source_file" or k.startswith("source_file.")]:
                    raw.pop(k, None)           # source_file の列は書かない（評価ランナーが先頭に自分で書く）
                raw["_old"] = float(r["reward"])
                try:
                    q = dict(PV._current_form(raw, gen))
                    q.pop("mode", None)
                    with _flags(CFG, True, True):
                        raw["_rule"] = float(RR.evaluate(dict(q)))
                    with _flags(CFG, True, False):
                        raw["_t33"] = float(RR.evaluate(dict(q)))
                except Exception:
                    raw["_rule"] = raw["_t33"] = float("nan")
                raw["_file"] = src
                raw["cov_stratum"] = "基準変更_t34"
                rows.append(raw)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tt", choices=("7", "8"), default="8", help="時間帯（モジュールを読む前に YMULTI_TOZAI_TT にする）")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--random", type=int, default=30, help="学習のエピソード（sample_train_episode_tozai）の数")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--trial-dir", default=None)
    ap.add_argument("--cases", nargs="*", default=None, help="協調のテストケースを絞る（試し用）")
    ap.add_argument("--reuse", action="store_true", help="候補（参考/候補.pkl）を使い回す")
    ap.add_argument("--changed-only", action="store_true", help="基準変更の行（01）だけを作る（8時台・9回目の本評価が終わってから）")
    ap.add_argument("--plan", action="store_true", help="候補を集めて区分の表だけ出す（書き出さない）")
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
    assert CFG.ROUTE == "tozai" and CFG.TOZAI_TT == a.tt and PY.PROMPT_VERSION == "t34", (CFG.ROUTE, CFG.TOZAI_TT, PY.PROMPT_VERSION)
    tt7 = a.tt == "7"
    out_dir = a.out_dir or ("評価用csv_Tozai7_ymulti_11回目" if tt7 else "評価用csv_Tozai_ymulti_11回目")
    trial_dir = a.trial_dir or ("" if tt7 else "評価用csv_Tozai_ymulti_11回目_試し")
    cols = [c for c in list(rf.RAW_COLS) + ["cov_stratum"] if c != "source_file"]
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    if a.changed_only:
        assert not tt7, "基準変更は8時台だけ（7時台の評価済みは10回目からで、t34 で評価する）"
        ch = _changed_rows()
        name = os.path.join(out_dir, "01_基準変更_t34.csv")
        H._write(ch, name, cols)
        if ch:
            t = pd.DataFrame([{"出どころ": r["_file"], "ノッチ": str(r["current_notch"])[:2], "LLM": r["_old"],
                               "t33": r["_t33"], "t34": r["_rule"]} for r in ch])
            print(f"{name}: {len(ch)} 行（元の鍵のまま）\n"
                  + t.groupby(["出どころ", "ノッチ"]).agg(n=("t34", "size"), LLM=("LLM", "mean"), t33=("t33", "mean"),
                                                       t34=("t34", "mean")).round(2).to_string())
        else:
            print(f"{name}: 0 行")
        print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
        return 0
    rng = random.Random(a.seed + (7 if tt7 else 0))
    pk = os.path.join(out_dir, "参考", "候補.pkl")
    if a.reuse:
        found = pickle.load(open(pk, "rb"))
        rng.random()
    else:
        scens = [(s["name"], s) for s in MSC.ma_cases() if a.cases is None or s["name"] in a.cases]
        scens += [(f"T{k:03d}", dict(MSC.sample_train_episode_tozai(rng), name=f"T{k:03d}")) for k in range(a.random)]
        tasks = [{"scen": s, "driver": d, "tag": f"{nm}_{d}", "tt": a.tt} for nm, s in scens for d in DRIVERS]
        rng.shuffle(tasks)
        print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × {', '.join(DRIVERS)}・プロンプト {PY.PROMPT_VERSION}・{CFG.TIME_PERIOD_JA}）", flush=True)
        found = []
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            for k, f in enumerate(ex.map(_run, tasks, chunksize=1), 1):
                found += f
                if k % 20 == 0 or k == len(tasks):
                    print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
        os.makedirs(os.path.dirname(pk), exist_ok=True)
        with open(pk, "wb") as fh:
            pickle.dump(found, fh)
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"} for c in found])
    if len(cdf):
        print("候補（区分 × 穴の強さ〔2 強い・1 弱い・0 なし〕）:\n" + cdf.groupby(["zone", "hole"]).size().unstack(fill_value=0).to_string(), flush=True)
        print("候補（区分 × 区間）:\n" + cdf.groupby(["zone", "where"]).size().unstack(fill_value=0).to_string(), flush=True)
        print("候補（区分 × 走らせ方）:\n" + cdf.groupby(["zone", "driver"]).size().unstack(fill_value=0).to_string(), flush=True)
    if a.plan:
        return 0
    trial = [] if tt7 else _select(found, TRIAL, rng)
    main_ = _select(found, QUOTA[a.tt], rng, exclude=set(trial))
    outs = [("02_定刻に遅れそうな惰行" + ("_7時台" if tt7 else "") + ".csv", main_, out_dir)]
    if trial_dir:
        os.makedirs(trial_dir, exist_ok=True)
        outs.insert(0, ("00_試し評価.csv", trial, trial_dir))
    for name, picks, d in outs:
        rows = [r for k in picks for r in found[k]["rows"]]
        H._write(rows, os.path.join(d, name), cols)
        info = pd.DataFrame([{k: v for k, v in found[k].items() if k != "rows"} for k in picks])
        os.makedirs(os.path.join(d, "参考"), exist_ok=True)
        info.to_csv(os.path.join(d, "参考", f"状態の一覧_{name}"), index=False, encoding="utf-8-sig")
        if not rows:
            print(f"\n{os.path.join(d, name)}: 0 行")
            continue
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2],
                              "t34": r["_rule"], "t33": r["_t33"], "報酬NN": r["_nn"]} for r in rows])
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態・強い穴 {int((info.hole == 2).sum())}・"
              f"弱い穴 {int((info.hole == 1).sum())}・穴でない {int((info.hole == 0).sum())}）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("t34", "size"), t34=("t34", "mean"), t33=("t33", "mean"),
                                                   報酬NN=("報酬NN", "mean")).round(2).to_string(), flush=True)
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
