# -*- coding: utf-8 -*-
"""
先行列車・後続列車がいる状況を厚くした LLM 評価用CSVを作る（2026-10-18・利用者の依頼「先行列車や後続列車が存在する状況を強化」）。

考え方は generate_eval_csv_coverage_ymulti.py と同じで、学習データで網羅できていない状態（範囲外）を区分ごとに
√件数で配って、区分の中では互いに離れた順に選ぶ。違うのは次の3点。

  ① シナリオを先行・後続のある組み合わせに広げる。今の評価用CSVの68シナリオ（generate_eval_csv_ymulti.build_scenarios）は、
     先行の惰行ポイントが65・50の2通り、先行と後続が両方いるのは15本、指令と後続の組み合わせは0本だった。
       A  先行＋後続（間隔調整）       後続の遅れ 0/60/120/240/360秒 × 先行5パターン（惰行ポイント45〜65・停車の組を変える）
       A2 自列車も遅れている先行＋後続 自列車の遅れ 30/90秒 × 後続の遅れ 0/120/360秒
       B  先行だけ（駅間停車防止）     惰行ポイント 40/45/55/60 × 停車の組4通り × 出発間隔 90/120秒
       C  指令＋後続                   指令5種 × 当該駅（白兎・蚕桑）× 後続の遅れ 0/120秒
       E  先行が長く塞ぐ＋後続         先行が白兎か蚕桑で300/420秒停車 × 後続の遅れ 0/120/360秒
     **後続だけ（先行なし）の場面は入れない**。先行までの間隔が上限値になり、乖離が＋400秒前後の「後ろが詰まっている」に
     張り付くため（作り物の状態になる。DQN のテストにも無い）。
  ② 候補は、先行か後続が効いている状態だけにする。先行は「次駅をまだ発車していない・信号現示を下げている・2km 以内」の
     どれかで効いているとみなす（遠くを走っている先行は、いないのと同じ）。後続はいれば効いているとみなす。
  ③ 区分に「先行のみ／後続のみ／先行と後続」と指令の有無を入れる（走行中: 区間 × フェーズ × モード〔重複〕× 列車 × 指令、
     停車中: 駅 × 状況①②③ × 列車 × 指令）。走行中に指令の有無を入れないと、学習データにほとんど無い「指令＋後続」が
     範囲外の遠い方に並び、行の63%を占めた（指令の無い先行＋後続は6%）。
  ④ 指令ありの区分には行の --dispatch-share（既定 1/3）までしか配らない。指令ありの状態はほぼすべてが範囲外なので、
     区分を分けても配分は指令ありに寄った（343:168 状態）。実現したいことの中心は指令の無い運転での間隔調整・駅間停車の回避。

走らせ方は、決まった方策（標準運転 v_std・＋3・−5km/h、駅間停車防止の正例、停車60秒・120秒、正例・負例の方策）と、
最新の DQN（--dqn-run）の最後の2サイクルのテスト走行の再生。網羅済みは、学習データ置き場・評価し直し用CSV・
知識の試験の入力・網羅性の評価用CSV（評価用csv_Yamagata_coverage2。評価が済めば学習データに入る）。

書き出し: 走行中の状態は惰行・力行・制動の3行、停車中は待機・発車の2行（禁止された行動は除く）。合計が --rows 以下に
なるように状態数を決める。指令ありの区分には行の --dispatch-share（既定 1/3）までしか配らない（④）。列はどのファイルも同じ（rf.RAW_COLS ＋ cov_stratum）。出力は 評価用csv_Yamagata_v7_trains/
（01_停車中の発車判断〜04_駅出発直後）と、参考/（区分の表・シナリオの一覧）。

使い方:
    uv run python generate_eval_csv_trains_ymulti.py --plan              # 区分の表と件数だけ
    uv run python generate_eval_csv_trains_ymulti.py --rows 1500         # 書き出す
    uv run python generate_eval_csv_trains_ymulti.py --reuse-candidates  # 前回集めた候補を使い回す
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
import generate_eval_csv_coverage_ymulti as COV
from generate_eval_csv_visited_ymulti import farthest_points, available_cycles

OUT_DIR_DEFAULT = "評価用csv_Yamagata_v7_trains"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261016144137_split")
COVERED_DEFAULT = ["評価用csv_Yamagata_v6_reeval", "評価用csv_Yamagata_knowledge", "評価用csv_Yamagata_coverage2"]
FORWARD_NEAR_KM = 2.0          # 先行がこれより近ければ「効いている」とみなす
STOP_MODE = "precise"          # main() が DQN の run に合わせて決める（並列のワーカーは fork で引き継ぐ）
OTHER_POLICIES = ["coast_early", "coast_late", "delay_recovery", "early_coast", "over_power",
                  "useless_brake", "sawtooth", "late_brake", "early_brake", "creep"]


# =============================================================================
# シナリオ・走らせ方
# =============================================================================
def build_train_scenarios():
    """(名前, reset引数) のリスト。先行・後続・指令の組み合わせを今の68シナリオより広げる（docstring の A〜E）。"""
    f = CFG.f_train_csv
    sc = []
    for bd in (0, 60, 120, 240, 360):                                         # A 先行＋後続
        for v, b, c in ((45, 30, 30), (55, 30, 60), (60, 45, 45), (65, 60, 30), (50, 30, 120)):
            sc.append((f"tA_bw{bd}_v{v}_b{b}_c{c}",
                       {"f_train_csv": f(v, b, c), "headway": 120.0, "backward_delay": float(bd)}))
    for d in (30, 90):                                                         # A2 自列車も遅れている
        for bd in (0, 120, 360):
            sc.append((f"tA2_d{d}_bw{bd}_v55_b30_c30",
                       {"f_train_csv": f(55, 30, 30), "headway": 120.0, "backward_delay": float(bd), "delay": float(d)}))
    for v in (40, 45, 55, 60):                                                 # B 先行だけ
        for b, c in ((30, 30), (60, 60), (30, 180), (45, 30)):
            for hw in (90, 120):
                sc.append((f"tB_hw{hw}_v{v}_b{b}_c{c}", {"f_train_csv": f(v, b, c), "headway": float(hw)}))
    for dtype in ("sick", "accident", "door", "emergency", "adjust"):         # C 指令＋後続
        for st in (2, 1):
            for bd in (0, 120):
                kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(55, dtype, st), "headway": 120.0,
                      "dispatch": {"type": dtype, "station": st}, "backward_delay": float(bd)}
                if st == 1:
                    kw["start_dwell"] = True          # 当該駅が白兎なら羽前成田に留まる判断から始める
                sc.append((f"tC_{dtype}_st{st}_bw{bd}", kw))
    for v, b, c, sd in ((65, 300, 30, True), (55, 420, 30, True), (65, 30, 300, False), (55, 30, 420, False)):   # E
        for bd in (0, 120, 360):
            kw = {"f_train_csv": f(v, b, c), "headway": 120.0, "backward_delay": float(bd)}
            if sd:
                kw["start_dwell"] = True              # 先行が白兎で長く塞ぐなら羽前成田の停車から
            sc.append((f"tE_bw{bd}_v{v}_b{b}_c{c}", kw))
    for name, kw in sc:
        assert os.path.exists(kw["f_train_csv"]), f"先行列車のCSVがありません: {kw['f_train_csv']}（{name}）"
    return sc


def build_jobs(scenarios, dqn_run, dqn_cycles):
    """COV.walk が読む形の走らせ方の一覧。"""
    jobs = []
    for sname, _kw in scenarios:
        for off in (0.0, 3.0, -5.0):
            jobs.append(("sp", off, sname))
        for dk in ("on_time", "wait_for_forward"):
            jobs.append(("policy", "anti_mid_stop", dk, sname))
        for dk in ("hold_60", "hold_120"):
            jobs.append(("policy", "std", dk, sname))
    for pname in OTHER_POLICIES:
        for sname, _kw in scenarios[::3]:
            jobs.append(("policy", pname, "on_time", sname))
    if dqn_run and os.path.isdir(dqn_run):
        cyc = dqn_cycles or available_cycles(dqn_run)[-2:]
        for c in cyc:
            for ci in range(64):
                p = os.path.join(dqn_run, f"{c}_{ci}.csv")
                if os.path.exists(p) and os.path.exists(p[:-4] + "_meta.json"):
                    jobs.append(("dqn", os.path.basename(os.path.normpath(dqn_run)), c, ci))
    return jobs


# =============================================================================
# 列車の効き方と区分
# =============================================================================
def _num(r, k, default=0.0):
    try:
        v = float(r.get(k))
        return default if v != v else v
    except (TypeError, ValueError):
        return default


def trains(r):
    """'先行と後続'／'先行のみ'／'後続のみ'／None（どちらも効いていない）。"""
    fi = str(r.get("forward_info", ""))
    fwd = False
    if "先行列車なし" not in fi and fi.strip():
        m = re.search(r"前方\s*([0-9.]+)\s*m", fi)
        dist_km = float(m.group(1)) / 1000.0 if m else 99.0
        lim, sig = _num(r, "speed_limit"), _num(r, "signal_speed")
        fwd = (_num(r, "forward_clear_remaining_time") > 0.0 or (lim > 0.0 and sig < lim - 0.5)
               or dist_km <= FORWARD_NEAR_KM)
    bwd = "後続列車なし" not in str(r.get("backward_info", "後続列車なし"))
    if fwd and bwd:
        return "先行と後続"
    if fwd:
        return "先行のみ"
    if bwd:
        return "後続のみ"
    return None


def stratum(r):
    tr = trains(r)
    sec = int(_num(r, "section"))
    g = COV.phase_group(r)
    if g == "停車":
        clear, reach = _num(r, "forward_clear_remaining_time"), _num(r, "time_to_stop_limit")
        sit = "①" if clear <= reach - 30.0 else ("②" if clear <= reach else "③")
        disp = "指令なし" if str(r.get("dispatch_type") or "none") == "none" else "指令あり"
        return f"停車|{('羽前成田', '白兎', '蚕桑')[min(sec, 2)]}|{sit}|{tr}|{disp}"   # 停車中の section は停車駅の番号
    ms = [m[0] for m in rf.active_modes(r)]
    m = "重複" if len(ms) >= 2 else ms[0]
    # 走行中も指令の有無で分ける。分けないと、学習データにほとんど無い「指令＋後続」の状態が範囲外の遠い方に並び、
    # 1回目の書き出しでは行の63%を占めた（指令の無い先行＋後続は6%）
    disp = "指令なし" if str(r.get("dispatch_type") or "none") == "none" else "指令あり"
    return f"走行|区間{sec}|{g}|{m}|{tr}|{disp}"


# =============================================================================
# 並列の1単位（シナリオは build_train_scenarios で作り直す）
# =============================================================================
def _make_env():
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=STOP_MODE)


def _collect_chunk(items):
    """走行のまとまりを走らせて候補（走行番号・歩・生の状態）を返す。拾い方は COV._collect_chunk と同じ。"""
    scenarios = dict(build_train_scenarios())
    env = _make_env()
    cands = []
    for ji, job in items:
        def after(k, a, ji=ji):
            r = env.last_raw_state
            if _num(r, "is_dwelling") >= 0.5:
                e = round(_num(r, "dwell_elapsed"))
                if _num(r, "dwell_elapsed") < _num(r, "dwell_min") - 1e-6:
                    return                   # 最低停車前は発車が選べない
                if e not in COV.DWELL_CHECK and a != COV.P_:
                    return
            else:
                near = _num(r, "dist_to_next_station") <= 100.0
                if (near and k % 15) or (not near and k % 3):
                    return
            cands.append((ji, k, dict(r)))
        COV.walk(env, job, scenarios, after=after)
    return cands


def _variants_chunk(items):
    """選んだ状態の直前まで作り直し、許される各ノッチを1歩進めた行を返す。"""
    scenarios = dict(build_train_scenarios())
    env = _make_env()
    out = defaultdict(list)
    for ji, job, ks in items:
        def before(k, ks=ks, job=job):
            if k not in ks:
                return
            snap = env.snapshot()
            trial = [COV.B_, COV.P_] if env.is_dwelling else [COV.C_, COV.P_, COV.B_]
            # 禁止のフラグは元の状態で1回だけ取る（2026-10-20。以前はループの中で、1つ前に試したノッチを進めたあとの状態で
            # 判定しており、禁止の境目の近くで許される力行の行が抜けたり、禁止された力行の行が混ざったりした）
            forb = list(env.forbidden_action)
            for b in trial:
                if forb[b]:
                    continue
                env.restore(snap)
                env.step(b)
                raw = dict(env.last_raw_state)
                raw["run_id"] = f"trn__{COV.job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = ks[k][0]
                out[COV.FILE_OF.get(ks[k][1], "05_その他")].append(raw)
            env.restore(snap)
        COV.walk(env, job, scenarios, before=before)
    return dict(out)


def _pool_map(fn, items, workers, parts):
    from concurrent.futures import ProcessPoolExecutor
    chunks = [items[i::parts] for i in range(parts)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, chunks)


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="先行列車・後続列車がいる状況を厚くした LLM 評価用CSVを作る")
    ap.add_argument("--rows", type=int, default=1500, help="書き出す行数の上限（既定1500）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None, help="再生する DQN のサイクル（既定は最後の2つ）")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--covered-extra", nargs="*", default=COVERED_DEFAULT, help="網羅済みとして足すCSVの置き場（直下の *.csv）")
    ap.add_argument("--dispatch-share", type=float, default=1 / 3,
                    help="指令ありの区分に配る行の割合の上限（既定 1/3。指令なしで配り切れなかった分は指令ありに回す）")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--plan", action="store_true", help="区分の表と件数だけ表示して書き出さない")
    ap.add_argument("--reuse-candidates", action="store_true", help="前回集めた候補を使い回す")
    a = ap.parse_args()

    global STOP_MODE
    cfg = os.path.join(a.dqn_run or "", "run_config.json")
    STOP_MODE = json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    cand_path = os.path.join("coverage_ymulti", f"candidates_trains_{os.path.basename(os.path.normpath(a.dqn_run or 'none'))}.pkl")
    scenarios = build_train_scenarios()
    jobs = build_jobs(scenarios, a.dqn_run, a.dqn_cycles)
    print(f"停止のモード: {STOP_MODE} / シナリオ {len(scenarios)} 本 / 走らせる走行 {len(jobs)} 本"
          f"（決まった方策 {sum(j[0] != 'dqn' for j in jobs)}・DQN {sum(j[0] == 'dqn' for j in jobs)}）/ 候補の控え {cand_path}")

    # --- 1. 網羅済みの状態 ---
    paths =glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")) + [p for d in a.covered_extra for p in glob.glob(os.path.join(d, "*.csv"))]
    cov = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig") for p in paths], ignore_index=True)
    Xc = rf.build_state_matrix(cov)[0]
    sc = StandardScaler().fit(Xc)
    Xc = sc.transform(Xc)
    nn = NearestNeighbors(n_neighbors=2).fit(Xc)
    thr = float(np.percentile(nn.kneighbors(Xc)[0][:, 1], 95))
    cov_tr = pd.Series([trains(r) or "列車なし" for r in cov.to_dict("records")]).value_counts()
    print(f"網羅済み {len(cov):,} 行（{len(paths)} ファイル）/ 範囲外の基準 {thr:.2f} / 列車の内訳: "
          + "・".join(f"{k} {v:,}" for k, v in cov_tr.items()))
    cov_strata = pd.Series([stratum(r) for r in cov.to_dict("records") if trains(r)]).value_counts()

    # --- 2. これから出会う状態（先行か後続が効いている状態だけ）---
    if a.reuse_candidates and os.path.exists(cand_path):
        cands = joblib.load(cand_path)
        print(f"前回集めた候補を使います: {len(cands):,} 状態")
    else:
        cands, n = [], 0
        parts = a.workers * 4
        for part in _pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 16 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態", flush=True)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        joblib.dump(cands, cand_path)
    cd = pd.DataFrame([r for _, _, r in cands])
    cd["_job"] = [j for j, _, _ in cands]
    cd["_k"] = [k for _, k, _ in cands]
    cd = cd[~cd["phase"].astype(str).str.startswith("駅停車完了")].reset_index(drop=True)
    cd["_trains"] = [trains(r) for r in cd.to_dict("records")]
    n_all = len(cd)
    cd = cd[cd["_trains"].notna()].reset_index(drop=True)
    print(f"候補 {n_all:,} 状態のうち、先行か後続が効いている状態 {len(cd):,}（"
          + "・".join(f"{k} {v:,}" for k, v in cd["_trains"].value_counts().items()) + "）")
    Xd = sc.transform(rf.build_state_matrix(cd)[0])
    cd["_dist"] = nn.kneighbors(Xd, n_neighbors=1)[0][:, 0]
    cd["_stratum"] = [stratum(r) for r in cd.to_dict("records")]
    cd["_group"] = [COV.phase_group(r) for r in cd.to_dict("records")]
    out_mask = (cd["_dist"] > thr).values
    print(f"範囲外 {int(out_mask.sum()):,}（{out_mask.mean():.0%}）")

    # --- 3. 区分ごとの枠（範囲外の数の平方根に比例）。行数の上限に収まる状態数を二分探索で決める ---
    # 指令ありの区分には行の --dispatch-share までしか配らない（指令ありの状態はほぼすべてが範囲外なので、
    # 配分を範囲外の数だけで決めると指令ありに寄る。区分に指令の有無を入れても 343:168 状態だった）。
    # 指令なしの区分に残りの行を配り、配り切れなかった分は指令ありに回す
    oo = cd[out_mask]
    n_out = oo["_stratum"].value_counts()

    def rows_of(q):
        return int(sum(q[s] * (2 if s.startswith("停車") else 3) for s in q.index))

    def alloc_group(strata, budget):
        n = n_out[strata]
        if n.empty or budget <= 0:
            return n * 0
        w = np.sqrt(n)
        f = lambda S: np.minimum((S * w / w.sum()).apply(math.ceil), n)
        lo, hi = 0, int(n.sum())
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if rows_of(f(mid)) <= budget:
                lo = mid
            else:
                hi = mid - 1
        return f(lo)
    disp_strata = [s for s in n_out.index if s.endswith("指令あり")]
    nod_strata = [s for s in n_out.index if not s.endswith("指令あり")]
    q_nod = alloc_group(nod_strata, a.rows - int(round(a.rows * a.dispatch_share)))
    q_disp = alloc_group(disp_strata, a.rows - rows_of(q_nod))
    quota = pd.concat([q_nod, q_disp]).reindex(n_out.index).fillna(0).astype(int)
    tab = pd.DataFrame({"網羅済み": cov_strata.reindex(n_out.index).fillna(0).astype(int),
                        "候補": cd["_stratum"].value_counts().reindex(n_out.index).fillna(0).astype(int),
                        "範囲外": n_out, "選ぶ": quota})
    tab["範囲外の割合"] = (tab["範囲外"] / tab["候補"]).round(2)
    tab = tab.sort_values("選ぶ", ascending=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    print(f"\n選ぶ状態 {int(quota.sum()):,}（最大 {rows_of(quota):,} 行・上限 {a.rows:,} 行）")
    print(tab.to_string())
    tr_of = lambda s: s.split("|")[3] if s.startswith("停車") else s.split("|")[4]
    by_tr = quota.groupby([tr_of(s) for s in quota.index]).sum()
    by_disp = quota.groupby([s.split("|")[-1] for s in quota.index]).sum()
    print("列車ごとの選ぶ状態: " + "・".join(f"{k} {v}" for k, v in by_tr.items())
          + " / 指令: " + "・".join(f"{k} {v}" for k, v in by_disp.items()))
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
    items = [(ji, jobs[ji], ks) for ji, ks in sorted(want.items())]
    out = defaultdict(list)
    for part in _pool_map(_variants_chunk, items, a.workers, a.workers * 2):
        for f, rows in part.items():
            out[f] += rows

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    cols = list(rf.RAW_COLS) + ["cov_stratum"]        # どのファイルも同じ列にする（評価ランナーは列をそろえて書く）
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
    tab.to_csv(os.path.join(a.out_dir, "参考", "区分の表.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                  for n, kw in scenarios]).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"合計 {total:,} 行（LLMが毎時53行なら約{total/53:.0f}時間）")


if __name__ == "__main__":
    main()
