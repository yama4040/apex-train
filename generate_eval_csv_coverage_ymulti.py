# -*- coding: utf-8 -*-
"""
報酬NNの学習データ（評価し直し予定の行を含む）で**網羅できていない状態**を探し、LLM評価用CSVにする
（2026-10-09・プロンプト v6・設計メモ §10.30）。

「これから出会う状態」を2通りで集める（どちらもノッチ履歴の記録順を直した環境で作る）
    決まった方策   標準運転（v_std に沿う・＋3・−5km/h）、駅間停車防止・停車判断の正例、正例・負例の方策
                   （generate_eval_csv_ymulti の方策）を、先行・後続・指令を組み合わせた68シナリオで走らせる
    DQN           最新の学習（--dqn-run）の最後のサイクル（--dqn-cycles）のテスト走行を再生する

範囲外の判定（generate_eval_csv_visited_ymulti と同じ考え方）
    学習データ置き場の行と評価し直し用CSVの行を「網羅済み」とし、標準化した101次元の特徴量で
    網羅済みどうしの最近傍距離の95%点より遠い状態を「範囲外」とする。

選び方
    区分（走行中は 区間 × 走行フェーズ × 運転モード（重複していれば「重複」）× 後続の有無、
    停車中は 駅 × 状況①②③ × 後続の有無 × 指令の有無）ごとに、範囲外の状態の数の平方根に比例して枠を配り、
    区分の中では網羅済みから遠い状態から順に、互いに離れた状態を選ぶ（最遠点の貪欲法）。

書き出し
    走行中の状態は惰行・力行・制動の3行、停車中は待機・発車の2行（禁止された行動は除く。
    最低停車時間の前は発車が選べないので候補にしない）。合計が --rows（既定5000）以下になるよう状態数を決める。
    出力は 評価用csv_Yamagata_v6_gap/。評価ランナーはファイル名の順に処理する。

【2026-10-16】①環境は DQN の run の停止のモード（run_config.json の stop_mode。ざっくり停止の学習は駅手前も1秒刻み）で作る
（記録したノッチで再生するので、刻みが違うと走行ログと一致しない）②網羅済みに --covered-extra（既定: 知識の試験の入力
評価用csv_Yamagata_knowledge。K0 は今のプロンプトそのもので、試験が終われば学習データに足せる）を加える
③候補の控えは DQN の run ごとに分ける（coverage_ymulti/candidates_<run>.pkl。前の run の控えを上書きしない）

使い方:
    uv run python generate_eval_csv_coverage_ymulti.py --plan            # 調査結果と件数だけ表示
    uv run python generate_eval_csv_coverage_ymulti.py                   # 書き出す
    uv run python generate_eval_csv_coverage_ymulti.py --reuse-candidates  # 前回集めた候補を使い回す
"""
import os
import io
import re
import csv
import glob
import json
import math
import argparse
import contextlib
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import config_ymulti as CFG
import reward_features_ymulti as rf
import standard_policy_ymulti as SP
import generate_eval_csv_ymulti as G
from generate_eval_csv_visited_ymulti import farthest_points, available_cycles
from actions import Actions

OUT_DIR_DEFAULT = "評価用csv_Yamagata_v6_gap"
REEVAL_DIR = "評価用csv_Yamagata_v6_reeval"
CAND_PATH = os.path.join("coverage_ymulti", "candidates.pkl")
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261007122459_split")
NOTCH = {"惰行中": int(Actions.coasting), "力行（加速）中": int(Actions.acceleration),
         "ブレーキ（減速）中": int(Actions.deceleration)}
TAG = {int(Actions.coasting): "C", int(Actions.acceleration): "P", int(Actions.deceleration): "B"}
C_, P_, B_ = int(Actions.coasting), int(Actions.acceleration), int(Actions.deceleration)
DWELL_CHECK = {30, 31, 32, 35, 40, 50, 60, 75, 90, 120, 150, 180, 240, 300, 360}
FILE_OF = {"停車": "01_停車中の発車判断", "減速": "02_次駅への減速", "駅手前": "02_次駅への減速",
           "巡航": "03_巡航", "出発直後": "04_駅出発直後"}


# =============================================================================
# 走らせ方（決まった方策・DQNの走行ログ）
# =============================================================================
def build_jobs(dqn_run, dqn_cycles):
    sc = G.build_scenarios()
    jobs = []
    for sname, _kw in sc:
        for off in (0.0, 3.0, -5.0):
            jobs.append(("sp", off, sname))
        for dk in ("on_time", "wait_for_forward"):
            jobs.append(("policy", "anti_mid_stop", dk, sname))
    for sname, _kw in sc[::2]:
        for dk in ("hold_60", "hold_120"):
            jobs.append(("policy", "std", dk, sname))
    others = ["coast_early", "coast_late", "delay_recovery", "early_coast", "over_power",
              "useless_brake", "sawtooth", "late_brake", "early_brake", "creep"]
    for pname in others:
        for sname, _kw in sc[::3]:
            jobs.append(("policy", pname, "on_time", sname))
    if dqn_run and os.path.isdir(dqn_run):
        cyc = dqn_cycles or available_cycles(dqn_run)[-2:]
        for c in cyc:
            for p in sorted(glob.glob(os.path.join(dqn_run, f"{c}_*.csv"))):
                m = re.match(rf"{c}_(\d+)\.csv$", os.path.basename(p))
                if m and os.path.exists(p[:-4] + "_meta.json"):
                    jobs.append(("dqn", os.path.basename(os.path.normpath(dqn_run)), c, int(m.group(1))))
    return jobs


def job_tag(job):
    if job[0] == "sp":
        return f"sp{job[1]:+.0f}__{job[2]}"
    if job[0] == "policy":
        return f"{job[1]}__{job[2]}__{job[3]}"
    return f"{job[1]}__c{job[2]}__ci{job[3]}"


def walk(env, job, scenarios, before=None, after=None, max_steps=9000):
    """job を最後まで走らせる。before(k) は歩 k を進める前、after(k, a) は進めた後に呼ぶ。"""
    if job[0] == "dqn":
        _, run, c, ci = job
        p = os.path.join("data_ymulti", run, f"{c}_{ci}.csv")
        meta = json.load(open(p[:-4] + "_meta.json", encoding="utf-8"))
        log = pd.read_csv(p, low_memory=False)
        env.reset(**meta.get("kw", {}))
        for k, row in enumerate(log.itertuples(index=False)):
            if before:
                before(k)
            a = NOTCH[row.current_notch]
            env.step(a)
            if abs(env.last_raw_state["position"] - row.position) > 1e-6:
                return                      # 走行ログと一致しなくなったら打ち切る
            if after:
                after(k, a)
        return
    if job[0] == "sp":
        _, off, sname = job
        env.reset(**scenarios[sname])
        st = {}
        pol = lambda: SP.safe(env, SP.follow_action(env, st, off))
    else:
        _, pname, dk, sname = job
        fn = G.RUNNING_POLICIES[pname][0]
        prm = {"coast_shift": -0.15} if pname == "coast_early" else ({"coast_shift": +0.10} if pname == "coast_late" else {})
        env.reset(**scenarios[sname])

        def pol():
            a = G.dwell_action(env, dk) if env.is_dwelling else fn(env, prm)
            forb = env.forbidden_action
            if forb[a]:
                allowed = [i for i, f in enumerate(forb) if not f]
                a = G.BRK if (env.is_dwelling and G.BRK in allowed) else allowed[0]
            return a
    done, k = False, 0
    while not done and k < max_steps:
        if before:
            before(k)
        a = pol()
        _s, _r, done = env.step(a)
        if after:
            after(k, a)
        k += 1


# =============================================================================
# 区分
# =============================================================================
def phase_group(r):
    ph = str(r["phase"])
    if float(r["is_dwelling"]) >= 0.5:
        return "停車"
    if ph.startswith("駅出発直後"):
        return "出発直後"
    if ph.startswith("次駅への減速"):
        return "駅手前" if float(r["dist_to_next_station"]) <= 100.0 else "減速"
    if ph.startswith("駅停車完了"):
        return "停車完了"
    return "巡航"


def stratum(r):
    sec = int(float(r["section"]))
    bwd = "後続なし" if "後続列車なし" in str(r.get("backward_info", "")) else "後続あり"
    g = phase_group(r)
    if g == "停車":
        clear, reach = float(r["forward_clear_remaining_time"]), float(r["time_to_stop_limit"])
        sit = "①" if clear <= reach - 30.0 else ("②" if clear <= reach else "③")
        disp = "指令なし" if str(r.get("dispatch_type") or "none") == "none" else "指令あり"
        return f"停車|{('羽前成田', '白兎', '蚕桑')[min(sec, 2)]}|{sit}|{bwd}|{disp}"   # 停車中の section は停車駅の番号
    ms = [m[0] for m in rf.active_modes(r)]
    m = "重複" if len(ms) >= 2 else ms[0]
    return f"走行|区間{sec}|{g}|{m}|{bwd}"


# =============================================================================
STOP_MODE = "precise"      # main() が DQN の run に合わせて決める（並列のワーカーは fork で引き継ぐ）


def _make_env():
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=STOP_MODE)


def _collect_chunk(args):
    """並列の1単位: 走行のまとまりを走らせて候補（走行番号・歩・生の状態）を返す。"""
    items = args
    scenarios = dict(G.build_scenarios())
    env = _make_env()
    cands = []
    for ji, job in items:
        def after(k, a, ji=ji):
            r = env.last_raw_state
            if float(r["is_dwelling"]) >= 0.5:
                e = round(float(r["dwell_elapsed"]))
                if float(r["dwell_elapsed"]) < float(r["dwell_min"]) - 1e-6:
                    return                   # 最低停車前は発車が選べない
                if e not in DWELL_CHECK and a != P_:
                    return
            else:
                near = float(r["dist_to_next_station"]) <= 100.0
                if (near and k % 15) or (not near and k % 3):
                    return
            cands.append((ji, k, dict(r)))
        walk(env, job, scenarios, after=after)
    return cands


def collect_candidates(jobs, workers):
    from concurrent.futures import ProcessPoolExecutor
    items = list(enumerate(jobs))
    chunks = [items[i::workers * 4] for i in range(workers * 4)]
    cands = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n, part in enumerate(ex.map(_collect_chunk, chunks), 1):
            cands += part
            if n % 8 == 0:
                print(f"  候補を集める {n}/{len(chunks)} まとまり  累計 {len(cands):,} 状態")
    return cands


def _variants_chunk(args):
    """並列の1単位: 選んだ状態の直前まで作り直し、各ノッチを1歩進めた行を返す。"""
    items = args                       # [(ji, job, {k: (区分, グループ)}), ...]
    scenarios = dict(G.build_scenarios())
    env = _make_env()
    out = defaultdict(list)
    for ji, job, ks in items:
        def before(k, ks=ks, job=job):
            if k not in ks:
                return
            snap = env.snapshot()
            trial = [B_, P_] if env.is_dwelling else [C_, P_, B_]
            # 禁止のフラグは元の状態で1回だけ取る（2026-10-20。以前はループの中で、1つ前に試したノッチを進めたあとの状態で
            # 判定しており、禁止の境目の近くで許される力行の行が抜けたり、禁止された力行の行が混ざったりした）
            forb = list(env.forbidden_action)
            for b in trial:
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                raw["run_id"] = f"cov__{job_tag(job)}__k{k}__{TAG[b]}"
                raw["cov_stratum"] = ks[k][0]
                out[FILE_OF.get(ks[k][1], "05_その他")].append(raw)
            env.restore(snap)
        walk(env, job, scenarios, before=before)
    return dict(out)


def main():
    ap = argparse.ArgumentParser(description="学習データで網羅できていない状態を選んでLLM評価用CSVにする")
    ap.add_argument("--rows", type=int, default=5000, help="書き出す行数の上限")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None)
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--plan", action="store_true", help="調査結果と件数だけ表示して書き出さない")
    ap.add_argument("--reuse-candidates", action="store_true", help=f"前回集めた候補（{CAND_PATH}）を使う")
    ap.add_argument("--workers", type=int, default=16, help="並列に走らせるプロセス数")
    ap.add_argument("--stop-mode", choices=["auto", "precise", "rough"], default="auto",
                    help="環境の停止のモード（auto＝DQN の run の run_config.json に合わせる。無ければ precise）")
    ap.add_argument("--covered-extra", nargs="*", default=["評価用csv_Yamagata_knowledge"],
                    help="網羅済みとして足すCSVの置き場（直下の *.csv）")
    a = ap.parse_args()
    global STOP_MODE
    STOP_MODE = a.stop_mode
    if STOP_MODE == "auto":
        cfg = os.path.join(a.dqn_run or "", "run_config.json")
        STOP_MODE = json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    cand_path = os.path.join(os.path.dirname(CAND_PATH), f"candidates_{os.path.basename(os.path.normpath(a.dqn_run or 'none'))}.pkl")
    print(f"停止のモード: {STOP_MODE} / 候補の控え: {cand_path}")

    scenarios = dict(G.build_scenarios())
    jobs = build_jobs(a.dqn_run, a.dqn_cycles)
    print(f"走らせる走行 {len(jobs)} 本（決まった方策 {sum(j[0] != 'dqn' for j in jobs)}・DQN {sum(j[0] == 'dqn' for j in jobs)}）")

    # --- 1. 網羅済みの状態（学習データ置き場＋評価し直し用CSV）---
    extra = [p for d in (a.covered_extra or []) for p in glob.glob(os.path.join(d, "*.csv"))]
    cov = [pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
           for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")) + glob.glob(os.path.join(REEVAL_DIR, "*.csv")) + extra]
    cov = pd.concat(cov, ignore_index=True)
    Xc = rf.build_state_matrix(cov)[0]
    sc = StandardScaler().fit(Xc)
    Xc = sc.transform(Xc)
    nn = NearestNeighbors(n_neighbors=2).fit(Xc)
    thr = float(np.percentile(nn.kneighbors(Xc)[0][:, 1], 95))
    print(f"網羅済み {len(cov):,} 行（学習データ置き場＋評価し直し用CSV＋{len(extra)}ファイル）/ 範囲外の基準 {thr:.2f}")
    cov_strata = pd.Series([stratum(r) for r in cov.to_dict("records")]).value_counts()

    # --- 2. これから出会う状態 ---
    if a.reuse_candidates and os.path.exists(cand_path):
        cands = joblib.load(cand_path)
        print(f"前回集めた候補を使います: {len(cands):,} 状態")
    else:
        cands = collect_candidates(jobs, a.workers)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        joblib.dump(cands, cand_path)
    cd = pd.DataFrame([r for _, _, r in cands])
    cd["_job"] = [j for j, _, _ in cands]
    cd["_k"] = [k for _, k, _ in cands]
    cd = cd[~cd["phase"].astype(str).str.startswith("駅停車完了")].reset_index(drop=True)   # 止まった瞬間は選ばない
    Xd = sc.transform(rf.build_state_matrix(cd)[0])
    dist = nn.kneighbors(Xd, n_neighbors=1)[0][:, 0]
    cd["_dist"] = dist
    cd["_stratum"] = [stratum(r) for r in cd.to_dict("records")]
    cd["_group"] = cd.apply(lambda r: phase_group(r), axis=1)
    out_mask = dist > thr
    print(f"候補 {len(cd):,} 状態のうち範囲外 {int(out_mask.sum()):,}（{out_mask.mean():.0%}）")

    # --- 3. 区分ごとの枠（範囲外の数の平方根に比例）。行数の上限に収まる状態数を二分探索で決める ---
    oo = cd[out_mask]
    n_out = oo["_stratum"].value_counts()
    w = np.sqrt(n_out)

    def alloc(S):
        q = (S * w / w.sum()).apply(math.ceil)
        return np.minimum(q, n_out)

    def rows_of(q):
        return int(sum(q[s] * (2 if s.startswith("停車") else 3) for s in q.index))
    lo, hi = 1, int(n_out.sum())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if rows_of(alloc(mid)) <= a.rows:
            lo = mid
        else:
            hi = mid - 1
    quota = alloc(lo)
    print(f"\n選ぶ状態 {int(quota.sum()):,}（最大 {rows_of(quota):,} 行・上限 {a.rows:,} 行）")
    tab = pd.DataFrame({"網羅済み": cov_strata.reindex(n_out.index).fillna(0).astype(int),
                        "候補": cd["_stratum"].value_counts().reindex(n_out.index).fillna(0).astype(int),
                        "範囲外": n_out, "選ぶ": quota})
    tab["範囲外の割合"] = (tab["範囲外"] / tab["候補"]).round(2)
    pd.set_option("display.width", 200)
    print(tab.sort_values("選ぶ", ascending=False).to_string())
    if a.plan:
        return

    chosen = []
    for s, q in quota.items():
        if q <= 0:
            continue
        ix = np.where((cd["_stratum"] == s).values & out_mask)[0]
        sel = farthest_points(Xd[ix], int(q), cd["_dist"].values[ix])
        chosen += [int(ix[j]) for j in sel]
    pick = cd.iloc[chosen]

    # --- 4. 作り直して、選んだ状態で各ノッチを1歩進めた行を作る ---
    want = defaultdict(dict)
    for r in pick[["_job", "_k", "_stratum", "_group"]].itertuples(index=False):
        want[int(r[0])][int(r[1])] = (r[2], r[3])
    from concurrent.futures import ProcessPoolExecutor
    items = [(ji, jobs[ji], ks) for ji, ks in sorted(want.items())]
    chunks = [items[i::a.workers * 2] for i in range(a.workers * 2)]
    out = defaultdict(list)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for part in ex.map(_variants_chunk, chunks):
            for f, rows in part.items():
                out[f] += rows

    os.makedirs(a.out_dir, exist_ok=True)
    cols = list(rf.RAW_COLS) + ["cov_stratum"]
    total = 0
    for f, rows in sorted(out.items()):
        path = os.path.join(a.out_dir, f"{f}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            for r in rows:
                o = {c: ("" if r.get(c) is None else r.get(c, "")) for c in cols}
                for c in rf.LLM_OUTPUT_COLS:
                    o[c] = ""
                for c, v in o.items():
                    if isinstance(v, float):
                        o[c] = f"{v:.4f}"
                wr.writerow(o)
        total += len(rows)
        print(f"  → {path}  {len(rows)} 行")
    print(f"合計 {total:,} 行（LLMが毎時60行なら約{total/60:.0f}時間）")


if __name__ == "__main__":
    main()
