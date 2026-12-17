# -*- coding: utf-8 -*-
"""
東西線の報酬NN の穴を埋める LLM 評価用CSV（6回目・2026-12-13・利用者の依頼
「残る失敗が報酬NNの穴かQの誤りか調べて。報酬NNに穴がある場合、追加のデータを作成後評価を開始してください」）。
プロンプトは t30 のまま（規則は変えない）。東西線だけ（山形のモジュール・本番は読むだけ）。

調べた結果（logs/tozai_20261213/probe/）: 残る失敗・気になる走りはどれも Q の誤り（同じ状態から規則どおりに続けると報酬NN でも得）。
ただし、協調のテストで DQN が通る歩の 1.7% で、報酬NN と規則（＝プロンプトの下書き。LLM のラベルはこの局面で規則どおり）の
最も高いノッチが 0.3 以上食い違う所があった。主なもの:
  H1 団子運転の帯の再力行: 駅間停車防止で帯（再力行速度〜ノッチオフ速度）の下端のすぐ下まで惰行で落ちた所。規則 力行0.9・惰行0.2、
     報酬NN 惰行0.7〜1.0・力行0.4。学習データに「下端の0〜3km/h 下で力行に切り替える」行が0行（10km/h 以上下の4行だけ）
  H2 通常運転で v_std より遅いのに惰行: 長い指令のあとの茅場町の発車（区間3・32〜41km/h・v_std 40〜43）。規則 力行0.9〜0.95、報酬NN 惰行0.75〜0.86
  H3 指令で止まる先行を待つ停車: 規則 待機0.9、報酬NN 発車0.5〜0.9（MT_18・MT_23）

作り:
  1. 状態を集める: マルチのシミュレータ（東西線・乖離の標準は ma）で、協調のテスト（MT_00〜MT_34）と学習のエピソード
     （ma_scenarios_ymulti.sample_train_episode_tozai）を、全列車 DQN（M2 20261213115442_split の 5000・9000・10000）と全列車 規則どおり（t30）で
     走らせ、各歩（走行中は2歩に1回）で許されるノッチを1歩ずつ試して、規則の値と報酬NN の値（今の本番＝5回目 種3）を計算する。
  2. 穴の判定: 規則の最良と報酬NN の最良が違い、規則の差・報酬NN の差がどちらも 0.3 以上（強い穴）、
     または、あるノッチで |報酬NN − 規則| ≧ 0.3（弱い穴）。
  3. 区分:
       H1帯・下端付近   駅間停車防止で帯が立っていて、判断の時点の速度が下端の −4〜+2km/h
       H1帯・上端付近   同じく上端の −3〜+2km/h
       H2通常・遅い     通常運転で、判断の時点の速度が v_std より 1.5km/h 以上遅い（巡航・駅出発直後）
       H3停車・指令     指令が出ている駅の停車（先行が指令で止まっている・待つ判断）
       穴・<モード>     そのほかで穴に当たる状態（走行中はモードごと・停車中はまとめて）
     どの区分も 強い穴 → 弱い穴 の順に選ぶ。H1〜H3 で穴の状態が足りないときだけ、穴でない状態を区分の 1/4 まで足す。穴・* は穴の状態だけ。
  4. 選ぶ: 区分 × 駅（区間）× 走らせ方ごとに順に配る。同じ列車の同じ駅（走行は区間と200m ごとの位置）・区分からは1状態まで。
出力:
  評価用csv_Tozai_ymulti_6回目_試し/00_試し評価.csv … 試し（区分ごとに少しずつ）
  評価用csv_Tozai_ymulti_6回目/01_穴.csv            … 本評価
  評価用csv_Tozai_ymulti_6回目/参考/状態の一覧.csv  … 選んだ状態の規則と報酬NN の値

  cd /home/haru1/apex-train
  YMULTI_ROUTE=tozai CUDA_VISIBLE_DEVICES="" nice -n 19 uv run python generate_eval_csv_tozai_holes6_ymulti.py --workers 12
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
TH = 0.3
RUN_EVERY = 2
DQN_RUN = "data_ma_ymulti_tozai/20261213115442_split"
DQN_CYCLES = (5000, 9000, 10000)
QUOTA = {"H1帯・下端付近": 90, "H1帯・上端付近": 30, "H2通常・遅い": 45, "H3停車・指令": 40,
         "穴・anti_mid_stop": 20, "穴・spacing": 30, "穴・delay_recovery": 30, "穴・normal": 25, "穴・停車": 30}
TRIAL = {"H1帯・下端付近": 5, "H1帯・上端付近": 2, "H2通常・遅い": 3, "H3停車・指令": 3,
         "穴・anti_mid_stop": 1, "穴・spacing": 2, "穴・delay_recovery": 2, "穴・normal": 1, "穴・停車": 2}
H_ZONES = ("H1帯・下端付近", "H1帯・上端付近", "H2通常・遅い", "H3停車・指令")
NONHOLE_SHARE = 0.25


def _value(RR, row):
    """行の規則の値（行の mode 列は使わずに、その時の設定でモードを決め直す）。"""
    r = dict(row)
    r.pop("mode", None)
    return float(RR.evaluate(r))


def _hole(rv, nv):
    """規則の値 rv・報酬NN の値 nv（ノッチ → 値）→ 2＝強い穴・1＝弱い穴・0＝穴でない。"""
    ks = [k for k in rv if k in nv]
    if len(ks) < 2:
        return 0
    rb = max(ks, key=lambda k: rv[k])
    nb = max(ks, key=lambda k: nv[k])
    if rb != nb and rv[rb] - rv[nb] >= TH and nv[nb] - nv[rb] >= TH:
        return 2
    if max(abs(nv[k] - rv[k]) for k in ks) >= TH:
        return 1
    return 0


def _run_zone(row, v0, rf, hole):
    ph = str(row.get("phase", ""))
    if not (ph.startswith("巡航") or ph.startswith("次駅への減速") or ph.startswith("駅出発直後")):
        return None
    r = dict(row)
    r.pop("mode", None)
    m = rf.decide_mode(r)
    f = lambda k, d=0.0: rf._f(row, k, d)
    if m == "anti_mid_stop" and f("fc_band_on") > 0.5:
        low, top = f("fc_band_low"), f("fc_band_top")
        if -4.0 <= v0 - low <= 2.0:
            return "H1帯・下端付近"
        if -3.0 <= top - v0 <= 2.0:
            return "H1帯・上端付近"
    if m == "normal" and not ph.startswith("次駅への減速") and v0 <= f("v_std") - 1.5:
        return "H2通常・遅い"
    return f"穴・{m}" if hole else None


def _dwell_zone(row, rf, hole):
    if str(row.get("dispatch_type") or "none") != "none":
        return "H3停車・指令"
    return "穴・停車" if hole else None


def _run(task):
    """1本走らせ、区分に当たる歩の候補（走行3行・停車2行）を返す（ワーカーで動かす）。"""
    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import eval_ma_ymulti as E
        import rule_reward_ymulti as RR
        import reward_features_ymulti as rf
        from actions import Actions
    if "sim" not in E._W:
        ns = E.dqn_num_states(DQN_RUN)
        cfg = {"dqn_run": DQN_RUN, "dqn_cycle": DQN_CYCLES[-1], "est": "tstd", "rule_score": False, "dqn_horizon": "base",
               "clear_cache": True, "hw_std": "ma", "limit_obs": ns >= 65, "overspeed_fail": False,
               "rule_obs": ns >= 75, "tt_obs": ns >= 85}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            E._init_worker(cfg)
        assert E._W["pred"] is not None, "報酬NN が読めません"
    E._reset_approx_caches()
    sim = E._W["sim"]
    C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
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
            if not getattr(u, "takeover", False):
                forb = list(env.forbidden_action)
                if env.is_dwelling:
                    if not forb[P_] and env.dwell_elapsed >= 1.0:
                        rows, nn = self._try(env, (B_, P_))
                        rv = {a: _value(RR, r) for a, r in rows.items()}
                        h = _hole(rv, nn)
                        z = _dwell_zone(rows[B_], rf, h)
                        key = (u.name, "駅", int(env.dwell_station_index), z, h)
                        if z is not None and key not in seen:
                            seen.add(key)
                            found.append(self._cand(task, u, z, int(env.dwell_station_index), rows, rv, nn, h, float(env.speed)))
                else:
                    nstep[u.name] += 1
                    acts = tuple(a for a in (C_, P_, B_) if not forb[a])
                    if nstep[u.name] % RUN_EVERY == 0 and len(acts) >= 2:
                        v0 = float(env.speed)
                        rows, nn = self._try(env, acts)
                        rv = {a: _value(RR, r) for a, r in rows.items()}
                        h = _hole(rv, nn)
                        c = rows.get(C_) or next(iter(rows.values()))
                        z = _run_zone(c, v0, rf, h)
                        if z is not None:
                            key = (u.name, "走行", int(rf._f(c, "section")), int(rf._f(c, "position") * 1000.0 // 200), z, h)
                            if key not in seen:
                                seen.add(key)
                                found.append(self._cand(task, u, z, int(rf._f(c, "section")), rows, rv, nn, h, v0))
            return self.base.act(env, u, sim_)

        def _cand(self, task_, u, z, where, rows, rv, nn, h, v0):
            rid = f"holes6__{task_['tag']}__{u.name}"
            out = []
            for a, r in rows.items():
                r = dict(r)
                r["run_id"] = rid
                r["cov_stratum"] = f"{z}|{where}|{task_['driver']}"
                r["_rule"], r["_nn"] = rv[a], nn[a]
                out.append(r)
            first = rows.get(B_) if z.startswith("H3") or z == "穴・停車" else (rows.get(C_) or next(iter(rows.values())))
            N = {C_: "惰行", P_: "力行", B_: "制動"}
            info = {"zone": z, "where": where, "driver": task_["driver"], "tag": task_["tag"], "train": u.name, "hole": h,
                    "T": float(first.get("time") or 0.0), "x": float(first.get("position") or 0.0), "v0": v0,
                    "mode": str(first.get("mode", "")), "pre_notch": str(first.get("prev_notch", "")),
                    "fc_band_low": first.get("fc_band_low"), "fc_band_top": first.get("fc_band_top"), "v_std": first.get("v_std"),
                    "dispatch": str(first.get("dispatch_type") or "")}
            for a in rows:
                info[f"規則_{N[a]}"] = round(rv[a], 3)
                info[f"NN_{N[a]}"] = round(nn[a], 3)
            return {**info, "rows": out}

    scen = task["scen"]
    drv = task["driver"]
    if drv.startswith("dqn"):
        cyc = int(drv[3:])
        drivers = [Capture(E.make_driver("dqn", cyc)) for _ in scen["trains"]]
    else:
        drivers = [Capture(E.make_driver(drv)) for _ in scen["trains"]]
    sim.setup(scen, drivers)
    sim.run()
    return found


def _write(rows, path, cols):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({c: (json.dumps(r.get(c, ""), ensure_ascii=False) if isinstance(r.get(c, ""), (dict, list)) else r.get(c, ""))
                         for c in cols})


def _select(found, quota, rng, exclude=()):
    """区分ごとに、穴の強い順（強い穴 → 弱い穴 → 穴でない〔H1〜H3 だけ・区分の 1/4 まで〕）で、駅（区間）× 走らせ方を順に回して選ぶ。"""
    picks = []
    for z, n in quota.items():
        n_non = int(round(n * NONHOLE_SHARE)) if z in H_ZONES else 0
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
            if lv > 0 and taken >= n:
                break
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--random", type=int, default=30, help="学習のエピソード（sample_train_episode_tozai）の数（走らせ方ごと）")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out-dir", default="評価用csv_Tozai_ymulti_6回目")
    ap.add_argument("--trial-dir", default="評価用csv_Tozai_ymulti_6回目_試し")
    ap.add_argument("--quota-scale", type=float, default=1.0)
    ap.add_argument("--cases", nargs="*", default=None, help="協調のテストケースを絞る（試し用）")
    a = ap.parse_args()
    sys.path.insert(0, ROOT)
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
    assert CFG.ROUTE == "tozai" and PY.PROMPT_VERSION == "t30", (CFG.ROUTE, PY.PROMPT_VERSION)
    t0 = time.time()
    rng = random.Random(a.seed)
    scens = [(s["name"], s) for s in MSC.ma_cases() if a.cases is None or s["name"] in a.cases]
    scens += [(f"T{k:03d}", dict(MSC.sample_train_episode_tozai(rng), name=f"T{k:03d}")) for k in range(a.random)]
    drivers = [f"dqn{c}" for c in DQN_CYCLES] + ["rule"]
    tasks = [{"scen": s, "driver": d, "tag": f"{nm}_{d}"} for nm, s in scens for d in drivers]
    rng.shuffle(tasks)
    print(f"走らせる {len(tasks)} 本（ケース {len(scens)} × {', '.join(drivers)}・プロンプト {PY.PROMPT_VERSION}）", flush=True)
    found = []
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for k, f in enumerate(ex.map(_run, tasks, chunksize=1), 1):
            found += f
            if k % 10 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)}（候補 {len(found)}・{time.time() - t0:.0f}秒）", flush=True)
    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    with open(os.path.join(a.out_dir, "参考", "候補.pkl"), "wb") as fh:
        pickle.dump(found, fh)
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"} for c in found])
    print("候補（区分 × 穴の強さ〔2 強い・1 弱い・0 なし〕）:\n" + cdf.groupby(["zone", "hole"]).size().unstack(fill_value=0).to_string(), flush=True)
    print("候補（区分 × 走らせ方・穴の状態だけ）:\n" + cdf[cdf.hole > 0].groupby(["zone", "driver"]).size().unstack(fill_value=0).to_string(), flush=True)
    quota = {k: int(round(v * a.quota_scale)) for k, v in QUOTA.items()}
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    trial = _select(found, TRIAL, rng)
    main_ = _select(found, quota, rng, exclude=set(trial))
    os.makedirs(a.trial_dir, exist_ok=True)
    for name, picks, d in (("00_試し評価.csv", trial, a.trial_dir), ("01_穴.csv", main_, a.out_dir)):
        rows = [r for k in picks for r in found[k]["rows"]]
        _write(rows, os.path.join(d, name), cols)
        info = pd.DataFrame([{k: v for k, v in found[k].items() if k != "rows"} for k in picks])
        os.makedirs(os.path.join(d, "参考"), exist_ok=True)
        info.to_csv(os.path.join(d, "参考", f"状態の一覧_{name}"), index=False, encoding="utf-8-sig")
        vals = pd.DataFrame([{"区分": r["cov_stratum"].split("|")[0], "ノッチ": str(r["current_notch"])[:2],
                              "規則": r["_rule"], "報酬NN": r["_nn"]} for r in rows])
        print(f"\n{os.path.join(d, name)}: {len(rows)} 行（{len(picks)} 状態・強い穴 {int((info.hole == 2).sum())}・"
              f"弱い穴 {int((info.hole == 1).sum())}・穴でない {int((info.hole == 0).sum())}）\n"
              + vals.groupby(["区分", "ノッチ"]).agg(n=("規則", "size"), 規則=("規則", "mean"), 報酬NN=("報酬NN", "mean")).round(2).to_string(),
              flush=True)
    print(f"\n終わり（{time.time() - t0:.0f}秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
