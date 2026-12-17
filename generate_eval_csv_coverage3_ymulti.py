# -*- coding: utf-8 -*-
"""
報酬NNの学習データの網羅性を高める LLM 評価用CSVを、駅停車中と走行中に分けて作る（2026-10-19・利用者の依頼）。
  ・駅停車中の発車判断   --dwell-rows（既定800行）
  ・走行中で網羅できていないところ   --running-rows（既定800行）

選び方は generate_eval_csv_coverage_ymulti.py・generate_eval_csv_trains_ymulti.py と同じで、学習データから遠い状態（範囲外）を
区分ごとに√件数で配り、区分の中では互いに離れた順に選ぶ。違うのは次の点。

  ① 候補を広く集める。シナリオは3系統（今の汎用CSVの68本・先行後続を厚くした95本・駅停車の判断のための36本〔下〕）で、
     走らせ方は標準運転（v_std・＋3・−5km/h）・駅間停車防止の正例・停車の長さを変えた運転（30・60・120・200秒・先行が出るまで待つ）・
     負例の方策、と最新の DQN（--dqn-run）の最後の2サイクルのテスト走行。
       tD  白兎での判断   先行が蚕桑に止まる時間 60/120/180秒 × 出発間隔 60/90/150秒 × 後続 なし/120秒遅れ
       tDs 羽前成田での判断（起点駅の停車から）  先行が白兎に止まる時間 60/300/420秒 × 出発間隔 90/150秒 × 後続 なし/定時/360秒遅れ
  ② 駅停車中と走行中で「遠さ」を別々に測る（網羅済みの停車中の行どうし・走行中の行どうしの最近傍距離の95%点を基準にする）。
     範囲外の状態が枠に足りなければ、基準を90・85・80%点へ下げる。
  ③ 駅停車中は1秒ごとに状態が変わるので、停車中は5秒ごと（120秒まで）・15秒ごと（それより後）と発車の瞬間を候補にする。
     区分は 駅 × 状況の余裕の帯 × 標準停車からの超過の帯 × 列車 × 指令。状況の余裕＝停止限界到達時間 − 30 − 先行クリア残時間
     （正なら状況①）。①と③の切り替わりの境目は以前から手薄だった（generate_eval_csv_dwell_ymulti.py の冒頭）ので、
     余裕の帯を −60/−20/0/+20/+60 秒で細かく切る。
  ④ 走行中の区分は 区間 × フェーズ × モード〔重複〕× 列車（先行と後続／先行のみ／後続のみ／列車なし）× 指令。
  ⑤ 禁止された行動の行は書かないので、状態数から行数がそろわない。目標の行数より多めに選んでから、各区分の最後に選んだ状態
     （選んだ数が多い区分から）を外して、目標の行数に合わせる。
  ⑦ 特徴量がまったく同じ候補は1つにまとめてから配る（起点駅の停車から始めるシナリオでは発車するまで走らせ方によらず同じ状態に
     なる。まとめないと同じ状態で枠を埋め、1回目の書き出しでは駅停車中の514状態のうち約100が重なっていた）。
  ⑥ 指令ありの区分には状態の --dispatch-share（既定0.4）までしか配らない。指令ありの状態はほぼすべてが範囲外なので、範囲外の数だけで
     配ると指令ありに寄る（上限なしでは上位の区分のほとんどが指令ありだった）。学習データの指令ありは37%、DQN の学習では30%のエピソード。

網羅済みは学習データ置き場（train_reward_csv_direct_Yamagata）と --covered-extra。並列のワーカーは --workers（既定12。
報酬NNの学習などと並べて動かすときに CPU を取り合わないよう、32の半分にしてある）。
出力は 評価用csv_Yamagata_v7_coverage3/（01_停車中の発車判断・02_次駅への減速・03_巡航・04_駅出発直後。どのファイルも同じ列）と
参考/（区分の表・シナリオの一覧・生成ログ）。

使い方:
    uv run python generate_eval_csv_coverage3_ymulti.py --plan               # 区分の表と件数だけ
    uv run python generate_eval_csv_coverage3_ymulti.py                      # 書き出す（停車中800行・走行中800行）
    uv run python generate_eval_csv_coverage3_ymulti.py --reuse-candidates   # 前回集めた候補を使い回す
"""
import os
import io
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
import generate_eval_csv_ymulti as G
import generate_eval_csv_coverage_ymulti as COV
import generate_eval_csv_trains_ymulti as TR
from generate_eval_csv_visited_ymulti import farthest_points, available_cycles

OUT_DIR_DEFAULT = "評価用csv_Yamagata_v7_coverage3"
DQN_RUN_DEFAULT = os.path.join("data_ymulti", "20261016144137_split")
STOP_MODE = "precise"          # main() が DQN の run に合わせて決める（並列のワーカーは fork で引き継ぐ）
DISPATCH_SHARE = 0.4           # 指令ありの区分に配る状態の割合の上限（main() が --dispatch-share で上書き）
DWELL_KINDS = ("on_time", "wait_for_forward", "hold_60", "hold_120", "hold_200")
MARGIN_EDGES = (-60.0, -20.0, 0.0, 20.0, 60.0)      # 状況の余裕の帯の境目[秒]
OVER_EDGES = (5.0, 30.0, 90.0, 200.0)               # 標準停車からの超過の帯の境目[秒]


# =============================================================================
# シナリオ・走らせ方
# =============================================================================
def build_dwell_scenarios():
    """駅停車中の判断を厚くするシナリオ（docstring の tD・tDs）。"""
    f = CFG.f_train_csv
    sc = []
    for c in (60, 120, 180):
        for hw in (60, 90, 150):
            for bd in (None, 120.0):
                kw = {"f_train_csv": f(55, 30, c), "headway": float(hw)}
                if bd is not None:
                    kw["backward_delay"] = bd
                sc.append((f"tD_c{c}_hw{hw}_bw{'なし' if bd is None else int(bd)}", kw))
    for b, c in ((60, 60), (300, 30), (420, 30)):
        for hw in (90, 150):
            for bd in (None, 0.0, 360.0):
                kw = {"f_train_csv": f(55, b, c), "headway": float(hw), "start_dwell": True}
                if bd is not None:
                    kw["backward_delay"] = bd
                sc.append((f"tDs_b{b}_c{c}_hw{hw}_bw{'なし' if bd is None else int(bd)}", kw))
    for name, kw in sc:
        assert os.path.exists(kw["f_train_csv"]), f"先行列車のCSVがありません: {kw['f_train_csv']}（{name}）"
    return sc


def build_all_scenarios():
    sc = list(G.build_scenarios()) + TR.build_train_scenarios() + build_dwell_scenarios()
    names = [n for n, _ in sc]
    assert len(names) == len(set(names)), "シナリオの名前が重なっている"
    return sc


def build_jobs(scenarios, dqn_run, dqn_cycles):
    jobs = []
    for sname, _kw in scenarios:
        for off in (0.0, 3.0, -5.0):
            jobs.append(("sp", off, sname))
        for dk in ("on_time", "wait_for_forward"):
            jobs.append(("policy", "anti_mid_stop", dk, sname))
        for dk in ("hold_60", "hold_120", "hold_200"):
            jobs.append(("policy", "std", dk, sname))
    for pname in TR.OTHER_POLICIES:
        for sname, _kw in scenarios[::4]:
            jobs.append(("policy", pname, "on_time", sname))
    if dqn_run and os.path.isdir(dqn_run):
        for c in (dqn_cycles or available_cycles(dqn_run)[-2:]):
            for ci in range(64):
                p = os.path.join(dqn_run, f"{c}_{ci}.csv")
                if os.path.exists(p) and os.path.exists(p[:-4] + "_meta.json"):
                    jobs.append(("dqn", os.path.basename(os.path.normpath(dqn_run)), c, ci))
    return jobs


# =============================================================================
# 区分
# =============================================================================
_num = TR._num


def _band(x, edges, labels):
    for e, lab in zip(edges, labels):
        if x < e:
            return lab
    return labels[-1]


def dwell_margin(r):
    """状況の余裕[秒]（正なら状況①）。"""
    return _num(r, "time_to_stop_limit") - 30.0 - _num(r, "forward_clear_remaining_time")


def stratum(r):
    tr = TR.trains(r) or "列車なし"
    sec = int(_num(r, "section"))
    disp = "指令なし" if str(r.get("dispatch_type") or "none") == "none" else "指令あり"
    g = COV.phase_group(r)
    if g == "停車":
        mg = _band(dwell_margin(r), MARGIN_EDGES, ["余裕<-60", "-60〜-20", "-20〜0", "0〜20", "20〜60", "余裕>60"])
        ov = _band(_num(r, "dwell_elapsed") - CFG.STD_DWELL, OVER_EDGES, ["超過<5", "5〜30", "30〜90", "90〜200", "超過>200"])
        return f"停車|{('羽前成田', '白兎', '蚕桑')[min(sec, 2)]}|{mg}|{ov}|{tr}|{disp}"   # 停車中の section は停車駅の番号
    ms = [m[0] for m in rf.active_modes(r)]
    m = "重複" if len(ms) >= 2 else ms[0]
    return f"走行|区間{sec}|{g}|{m}|{tr}|{disp}"


# =============================================================================
# 並列の1単位
# =============================================================================
def _make_env():
    with contextlib.redirect_stdout(io.StringIO()):
        from environment_ymulti import EnvironmentYMulti
        return EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule", stop_mode=STOP_MODE)


def _collect_chunk(items):
    """走行のまとまりを走らせて候補（走行番号・歩・生の状態）を返す。"""
    scenarios = dict(build_all_scenarios())
    env = _make_env()
    cands = []
    for ji, job in items:
        def after(k, a, ji=ji):
            r = env.last_raw_state
            if _num(r, "is_dwelling") >= 0.5:
                if _num(r, "dwell_elapsed") < _num(r, "dwell_min") - 1e-6:
                    return                   # 最低停車前は発車が選べない
                e = round(_num(r, "dwell_elapsed"))
                if not (a == COV.P_ or (e <= 120 and e % 5 == 0) or e % 15 == 0):
                    return
            else:
                near = _num(r, "dist_to_next_station") <= 100.0
                if (near and k % 20) or (not near and k % 4):
                    return
            cands.append((ji, k, dict(r)))
        COV.walk(env, job, scenarios, after=after)
    return cands


def _variants_chunk(items):
    """選んだ状態の直前まで作り直し、許される各ノッチを1歩進めた行を返す。"""
    scenarios = dict(build_all_scenarios())
    env = _make_env()
    out = []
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
                raw["run_id"] = f"cv3__{COV.job_tag(job)}__k{k}__{COV.TAG[b]}"
                raw["cov_stratum"] = ks[k][0]
                raw["_file"] = COV.FILE_OF.get(ks[k][1], "05_その他")
                raw["_key"] = (ji, k)
                out.append(raw)
            env.restore(snap)
        COV.walk(env, job, scenarios, before=before)
    return out


def _pool_map(fn, items, workers, parts):
    from concurrent.futures import ProcessPoolExecutor
    chunks = [items[i::parts] for i in range(parts)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        yield from ex.map(fn, chunks)


# =============================================================================
# 選び方
# =============================================================================
def select_part(cd, Xd, cov_X, cov_mask, part_mask, rows_target, rows_per_state, label):
    """part_mask の候補から、網羅済み（cov_mask の行）から遠い状態を区分ごとに選ぶ。

    返り値: [(候補の行番号, 区分, 区分の中の順位)]（順位は小さいほど先に選んだ＝離れている）, 区分の表"""
    nn = NearestNeighbors(n_neighbors=2).fit(cov_X[cov_mask])
    d_cov = nn.kneighbors(cov_X[cov_mask])[0][:, 1]
    ix_part = np.where(part_mask)[0]
    dist = nn.kneighbors(Xd[ix_part], n_neighbors=1)[0][:, 0]
    want_states = int(math.ceil(rows_target / rows_per_state * 1.25))     # ⑤ 多めに選んでから削る
    for pct in (95, 90, 85, 80, 70):
        thr = float(np.percentile(d_cov, pct))
        far = dist > thr
        if far.sum() >= want_states:
            break
    print(f"\n[{label}] 候補 {len(ix_part):,} 状態 / 網羅済み {int(cov_mask.sum()):,} 行 / 範囲外の基準 {pct}%点 {thr:.2f} → 範囲外 {int(far.sum()):,}")
    strata = cd["_stratum"].values[ix_part]
    n_out = pd.Series(strata[far]).value_counts()

    def alloc(group, want):
        """group の区分に、合計 want 状態を √件数に比例して配る（区分の範囲外の数を超えない）。"""
        n = n_out[[s for s in n_out.index if s in group]]
        if n.empty or want <= 0:
            return n * 0
        w = np.sqrt(n)
        S = want
        for _ in range(80):
            q = np.minimum((S * w / w.sum()).apply(math.ceil), n)
            if q.sum() >= want or q.sum() >= n.sum():
                return q
            S = int(S * 1.15) + 1
        return q
    # ⑥ 指令ありの区分には状態の DISPATCH_SHARE までしか配らない（指令ありの状態はほぼすべてが範囲外なので、
    # 範囲外の数だけで配ると指令ありに寄る）。指令なしで配り切れなかった分は指令ありに回す
    disp = {s for s in n_out.index if s.endswith("指令あり")}
    q_nod = alloc(set(n_out.index) - disp, want_states - int(round(want_states * DISPATCH_SHARE)))
    q_disp = alloc(disp, want_states - int(q_nod.sum()))
    q = pd.concat([q_nod, q_disp]).astype(int)
    print(f"  選ぶ状態（削る前）: 指令なし {int(q_nod.sum())}・指令あり {int(q_disp.sum())}")
    picks = []
    for s, qq in q.items():
        if qq <= 0:
            continue
        sub = np.where(far & (strata == s))[0]
        sel = farthest_points(Xd[ix_part[sub]], int(qq), dist[sub])
        picks += [(int(ix_part[sub[j]]), s, rank) for rank, j in enumerate(sel)]
    tab = pd.DataFrame({"候補": pd.Series(strata).value_counts(), "範囲外": n_out, "選ぶ（削る前）": q}).fillna(0).astype(int)
    tab = tab[tab["範囲外"] > 0].sort_values("選ぶ（削る前）", ascending=False)
    return picks, tab


KEYS = {}                                     # 候補の行番号 → (走行番号, 歩)。main() が埋める


def trim_rows(rows, picks, target):
    """⑤ 目標の行数に合わせて状態を外す。外す順は「区分の中の順位 ÷ その区分の枠」が大きい状態から
    （区分の中で後に選んだ＝近くの状態が残っているものから）。同じなら枠の大きい区分から。"""
    by_key = defaultdict(list)
    for r in rows:
        by_key[r["_key"]].append(r)
    quota = pd.Series([s for _, s, _ in picks]).value_counts().to_dict()
    order = sorted(((rank / quota[s], quota[s], KEYS[i]) for i, s, rank in picks), reverse=True)
    total, drop = len(rows), set()
    for _ratio, _q, key in order:
        if total <= target:
            break
        if key in by_key and key not in drop:
            total -= len(by_key[key])
            drop.add(key)
    return [r for r in rows if r["_key"] not in drop], len(drop)


# =============================================================================
def main():
    global STOP_MODE, DISPATCH_SHARE
    ap = argparse.ArgumentParser(description="報酬NNの網羅性を高める評価用CSVを、駅停車中と走行中に分けて作る")
    ap.add_argument("--dwell-rows", type=int, default=800, help="駅停車中の行数（既定800）")
    ap.add_argument("--running-rows", type=int, default=800, help="走行中の行数（既定800）")
    ap.add_argument("--dqn-run", default=DQN_RUN_DEFAULT)
    ap.add_argument("--dqn-cycles", type=int, nargs="*", default=None)
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--covered-extra", nargs="*", default=[], help="網羅済みとして足すCSVの置き場（直下の *.csv）")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dispatch-share", type=float, default=DISPATCH_SHARE,
                    help="指令ありの区分に配る状態の割合の上限（既定0.4。学習データでは37%・DQN の学習では30%のエピソード）")
    ap.add_argument("--plan", action="store_true", help="区分の表と件数だけ表示して書き出さない")
    ap.add_argument("--reuse-candidates", action="store_true", help="前回集めた候補を使い回す")
    a = ap.parse_args()
    DISPATCH_SHARE = a.dispatch_share
    cfg = os.path.join(a.dqn_run or "", "run_config.json")
    STOP_MODE = json.load(open(cfg, encoding="utf-8")).get("stop_mode", "precise") if os.path.exists(cfg) else "precise"
    cand_path = os.path.join("coverage_ymulti", f"candidates_coverage3_{os.path.basename(os.path.normpath(a.dqn_run or 'none'))}.pkl")
    scenarios = build_all_scenarios()
    jobs = build_jobs(scenarios, a.dqn_run, a.dqn_cycles)
    print(f"停止のモード: {STOP_MODE} / シナリオ {len(scenarios)} 本 / 走らせる走行 {len(jobs)} 本"
          f"（決まった方策 {sum(j[0] != 'dqn' for j in jobs)}・DQN {sum(j[0] == 'dqn' for j in jobs)}）/ 並列 {a.workers}")

    # --- 1. 網羅済みの状態 ---
    paths = glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv")) + [p for d in a.covered_extra for p in glob.glob(os.path.join(d, "*.csv"))]
    cov = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig") for p in paths], ignore_index=True)
    sc = StandardScaler().fit(rf.build_state_matrix(cov)[0])
    cov_X = sc.transform(rf.build_state_matrix(cov)[0])
    cov_dwell = (pd.to_numeric(cov["is_dwelling"], errors="coerce").fillna(0) >= 0.5).values
    print(f"網羅済み {len(cov):,} 行（{len(paths)} ファイル。停車中 {int(cov_dwell.sum()):,}・走行中 {int((~cov_dwell).sum()):,}）")

    # --- 2. これから出会う状態 ---
    if a.reuse_candidates and os.path.exists(cand_path):
        cands = joblib.load(cand_path)
        print(f"前回集めた候補を使います: {len(cands):,} 状態")
    else:
        cands, n, parts = [], 0, a.workers * 4
        for part in _pool_map(_collect_chunk, list(enumerate(jobs)), a.workers, parts):
            cands += part
            n += 1
            if n % 12 == 0 or n == parts:
                print(f"  候補を集める {n}/{parts} まとまり  累計 {len(cands):,} 状態", flush=True)
        os.makedirs(os.path.dirname(cand_path), exist_ok=True)
        joblib.dump(cands, cand_path)
    cd = pd.DataFrame([r for _, _, r in cands])
    cd["_job"] = [j for j, _, _ in cands]
    cd["_k"] = [k for _, k, _ in cands]
    del cands
    cd = cd[~cd["phase"].astype(str).str.startswith("駅停車完了")]
    cd = cd.drop_duplicates(["_job", "_k"]).reset_index(drop=True)
    Xd = sc.transform(rf.build_state_matrix(cd)[0])
    # 特徴量がまったく同じ候補は1つにまとめる（起点駅の停車から始めるシナリオでは、発車するまで走らせ方によらず
    # 同じ状態になる）。まとめないと、区分の枠を同じ状態で埋めてしまう
    _u, first = np.unique(np.round(Xd, 6), axis=0, return_index=True)
    keep = np.sort(first)
    print(f"候補 {len(cd):,} 状態のうち、特徴量が同じものをまとめて {len(keep):,} 状態")
    cd = cd.iloc[keep].reset_index(drop=True)
    Xd = Xd[keep]
    cd["_stratum"] = [stratum(r) for r in cd.to_dict("records")]
    cd["_group"] = [COV.phase_group(r) for r in cd.to_dict("records")]
    is_dwell = (cd["_group"] == "停車").values
    KEYS.update({i: (int(j), int(k)) for i, (j, k) in enumerate(zip(cd["_job"], cd["_k"]))})

    # --- 3. 駅停車中と走行中を別々に選ぶ ---
    picks_d, tab_d = select_part(cd, Xd, cov_X, cov_dwell, is_dwell, a.dwell_rows, 2.0, "駅停車中")
    picks_r, tab_r = select_part(cd, Xd, cov_X, ~cov_dwell, ~is_dwell, a.running_rows, 2.55, "走行中")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    for lab, tab in (("駅停車中", tab_d), ("走行中", tab_r)):
        print(f"\n[{lab}] 区分の表（範囲外がある区分のみ・上位40）")
        print(tab.head(40).to_string())
        print(f"  区分 {len(tab)} 個・選ぶ状態（削る前）{int(tab['選ぶ（削る前）'].sum())}")
    if a.plan:
        return

    # --- 4. 作り直して、選んだ状態で各ノッチを1歩進めた行を作り、目標の行数に削る ---
    out_parts = {}
    for lab, picks, target in (("駅停車中", picks_d, a.dwell_rows), ("走行中", picks_r, a.running_rows)):
        want = defaultdict(dict)
        for i, s, _rank in picks:
            r = cd.iloc[i]
            want[int(r["_job"])][int(r["_k"])] = (s, r["_group"])
        items = [(ji, jobs[ji], ks) for ji, ks in sorted(want.items())]
        rows = []
        for part in _pool_map(_variants_chunk, items, a.workers, a.workers * 2):
            rows += part
        n0 = len(rows)
        rows, n_drop = trim_rows(rows, picks, target)
        print(f"[{lab}] 作った行 {n0:,} → 目標 {target} 行に合わせて {n_drop} 状態を外し {len(rows):,} 行")
        out_parts[lab] = rows

    os.makedirs(os.path.join(a.out_dir, "参考"), exist_ok=True)
    cols = list(rf.RAW_COLS) + ["cov_stratum"]        # どのファイルも同じ列にする
    by_file = defaultdict(list)
    for rows in out_parts.values():
        for r in rows:
            by_file[r["_file"]].append(r)
    total = 0
    for f, rows in sorted(by_file.items()):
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
    tab_d.to_csv(os.path.join(a.out_dir, "参考", "区分の表_駅停車中.csv"), encoding="utf-8-sig")
    tab_r.to_csv(os.path.join(a.out_dir, "参考", "区分の表_走行中.csv"), encoding="utf-8-sig")
    pd.DataFrame([{"シナリオ": n, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in kw.items()}}
                  for n, kw in scenarios]).to_csv(os.path.join(a.out_dir, "参考", "シナリオの一覧.csv"), index=False, encoding="utf-8-sig")
    print(f"合計 {total:,} 行（LLMが毎時53行なら約{total/53:.0f}時間）")


if __name__ == "__main__":
    main()
