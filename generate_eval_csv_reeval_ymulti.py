# -*- coding: utf-8 -*-
"""
過去の世代で評価した状態を、**今のプロンプトで評価し直す**ためのLLM評価用CSVを作る
（報酬NNの学習データが足りない所を優先する・2026-10-07・設計メモ §10.27）。

過去のラベルはプロンプトの規則が古いので使えない（§10.22: 巡航・減速は偶然の2〜3倍ずれていた）が、
**状態そのものは有効**なので、今のプロンプトで評価し直せば学習データの網羅を広げられる。

候補（旧世代）
    train_reward_csv_direct_Yamagata_旧世代_20261005150033/  ymulti〜ymulti4・legacy（単一区間から変換）・gap_batch1
    評価済ログ_Yamagata_dwell/ ・ _gap/ ・ _gap2/ ・ _dqn/ ・ 評価済ログ_Yamagata_旧世代_20260929142048/
    train_reward_csv_direct_Yamagata_退避/                   ラベルの矛盾で外した行（状態は有効）
    同じ評価が別名で残っているものは (run_id, time, current_notch, 位置) で1つにする。

変換（今の環境が作る行と同じ列・同じ値にする）
    - 新しい11列（現示回避速度・実効停止余裕・CBTC停止限界までの距離・後続・車間）を環境と同じ式で埋める。
      旧世代には後続列車が無いので、後続・車間は既定値（後続なし・乖離0）になる。
      現示回避速度はキャッシュを通さず厳密に計算する（環境のキャッシュは升目内の最初の状態の値を返すため、
      同じ状態でも最大6km/hずれる）。
    - legacy（単一区間から変換した行）は、先行のいない区間内の行だけを使い、**目標速度・制動距離・停止余裕・
      信号現示を今の関数で計算し直す**（変換時に古い環境の値のまま残っていた。実測で必要速度が600行中116行で
      最大69km/h、制動距離が322行で最大91mずれていた）。ymulti系は今の環境と一致していた（v_std 0.21・制動距離0.00）。

選び方
    今の学習データ（train_reward_csv_direct_Yamagata/ の全CSV）で標準化した101次元の特徴量で、各候補の
    学習データへの最近傍距離を測り、学習データどうしの最近傍距離の95%点を超える行を「範囲外」とする。
    範囲外の行をフェーズのグループに分け、グループには√件数に比例して枠を配り、
    グループ内は層（区間×モード×ノッチ×直前ノッチ×v_stdとの差×駅までの距離×先行×指令）ごとに
    互いに離れた順で選ぶ（最遠点の貪欲法）。

出力（`--out-dir`・既定 評価用csv_Yamagata_reeval/）。評価ランナーはファイル名の順に処理する。
    01_停車完了 / 02_減速 / 03_出発直後 / 04_駅停車 / 05_巡航_通常運転以外 / 06_その他
    09_保留_巡航_通常運転   … 通常運転の巡航。v_std付近の力行・v_stdを上回った惰行の評価規則を見直す
                               可能性があるので（§10.27）、規則が決まってから評価する

使い方:
    uv run python generate_eval_csv_reeval_ymulti.py --plan          # 件数だけ表示
    uv run python generate_eval_csv_reeval_ymulti.py                 # 書き出す（既定1,200行）
    uv run python generate_eval_csv_reeval_ymulti.py --rows 2000
"""
import os
import re
import csv
import glob
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import config_ymulti as CFG
import reward_features_ymulti as rf
import required_speed_ymulti as rsm
from standard_curve_ymulti import VStdTable
from headway_table_ymulti import HeadwayTable, V_REF_KMH, CAP_S, SECTION_DISTANCE_KM
from environment_ymulti import _read_stations

OUT_DIR_DEFAULT = "評価用csv_Yamagata_reeval"
SOURCES = [("train_reward_csv_direct_Yamagata_旧世代_20261005150033", "*.csv"),
           ("評価済ログ_Yamagata_dwell", "llm_evaluated_dataset_ymulti.csv"),
           ("評価済ログ_Yamagata_gap", "llm_evaluated_dataset_ymulti*.csv"),
           ("評価済ログ_Yamagata_gap2", "llm_evaluated_dataset_ymulti*.csv"),
           ("評価済ログ_Yamagata_dqn", "llm_evaluated_dataset_ymulti*.csv"),
           ("評価済ログ_Yamagata_旧世代_20260929142048", "llm_evaluated_dataset_ymulti*.csv"),
           ("train_reward_csv_direct_Yamagata_退避", "*.csv")]
SKIP_FILES = ("prompt_fix_",)      # 今回のプロンプト修正で控えた行（評価し直し済み）
STOP_CAP = 120                     # 停車完了の上限
NOTCH_VOCAB = {"惰行中", "力行（加速）中", "ブレーキ（減速）中"}          # 今の環境が出すノッチ
PREV_VOCAB = {"なし（または停止）", "惰行", "力行（加速）", "ブレーキ（減速）"}
STATIONS = [s["position"] for s in _read_stations()]
VSTD = VStdTable()
HW = HeadwayTable()


def _num(x, default=0.0):
    """数値に直す。空欄・NaN は既定値にする（過去の行には空欄が混ざる）。"""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return default
    return default if f != f else f


def reeval_key(r):
    """取り込み元によらない行の鍵（同じ評価が別名で残っているのを1つにし、再利用との重複も避ける）。"""
    return (f"{r.get('run_id', '')}|{r.get('time', '')}|{r.get('current_notch', '')}|"
            f"{float(r.get('position', 0) or 0):.4f}")


# =============================================================================
# 変換
# =============================================================================
def sfs_exact(position, speed, stop_position, clear_remaining, speed_limit):
    """現示回避速度をキャッシュを通さずに求める（rsm.signal_free_speed と同じ探索）。"""
    if clear_remaining <= 0.0 or stop_position - position <= 0.0:
        return speed_limit
    if rsm._runs_clear_of_signal(speed_limit, position, speed, stop_position, clear_remaining, speed_limit):
        return speed_limit
    lo, hi, best = 0.0, speed_limit, None
    for _ in range(rsm.SIGNAL_BISECT_ITERS):
        mid = (lo + hi) / 2.0
        if rsm._runs_clear_of_signal(mid, position, speed, stop_position, clear_remaining, speed_limit):
            best, lo = mid, mid
        else:
            hi = mid
    return best


def recompute_legacy(r):
    """legacy（単一区間から変換・先行なし）の速度の基準を今の関数で計算し直す（環境の走行中の計算と同じ）。"""
    sec, pos, v = int(r["section"]), float(r["position"]), float(r["current_speed"])
    # 制限速度も今の路線データで引き直す（legacy には 80km/h の行が2.6%あった）
    arr, lim = STATIONS[sec + 1], rsm.speed_limit_at(pos)
    r["speed_limit"] = lim
    rem = _num(r["time_to_next_station"]) - _num(r.get("delay"))     # 環境の remaining_time
    req = rsm.calculate_required_speed(v, pos, arr, rem, lim)
    r["required_speed"] = req
    r["target_speed_no_stop"] = rsm.calculate_no_stop_target_speed(v, pos, arr, rem, 0.0, lim)
    r["req_stop_dist"] = rsm.station_stop_distance_m(v, arr)
    r["delta_stop"] = float(r["dist_to_next_station"]) - r["req_stop_dist"]
    r["signal_speed"] = lim
    r["v_std"] = VSTD.v_std(sec, pos)
    r["v_std_deviation"] = v - r["v_std"]
    r["coast_accel"], r["power_accel"] = rsm.coast_accel(pos, v), rsm.power_accel(pos, v)
    ok, cv = rsm.coast_probe(pos, v, arr)
    r["coast_reachable"], r["coast_arrival_speed"] = (1.0 if ok else 0.0), cv
    return r


def fill_new(r, exact=False):
    """新しい11列を環境と同じ式で埋める（後続はいない世代）。exact=True で現示回避速度を厳密に計算する。"""
    sec, pos = int(r["section"]), float(r["position"])
    arr = STATIONS[sec + 1]
    v = 0.0 if _num(r.get("is_dwelling")) >= 0.5 else _num(r["current_speed"])
    f_exist, f_dist, _ = rf.extract_forward_info(str(r["forward_info"]))
    dist_next = _num(r["dist_to_next_station"])
    if f_exist >= 0.5:
        fp = pos + f_dist / 1000.0
        dlim = (fp - CFG.CBTC_HEAD_MARGIN_KM - pos) * 1000.0
        hf = min(CAP_S, max(0.0, fp - pos) * 1000.0 / (V_REF_KMH[min(sec, len(V_REF_KMH) - 1)] / 3.6))
    else:
        dlim, hf = dist_next, CAP_S
    clear = _num(r.get("forward_clear_remaining_time"))
    lim = _num(r["speed_limit"], 70.0)
    r["signal_free_speed"] = (sfs_exact if exact else rsm.signal_free_speed)(pos, v, arr, clear, lim)
    r["dist_to_stop_limit"] = dlim
    r["delta_stop_eff"] = min(dist_next, dlim) - _num(r["req_stop_dist"])
    r.update(backward_info="後続列車なし", backward_train_delay=0.0, backward_dwell_elapsed=0.0,
             backward_departed=0.0, backward_time_to_ego=600.0, headway_forward=hf, headway_backward=CAP_S,
             headway_std_imbalance=HW.standard(sec, pos), headway_deviation=0.0)
    if not r.get("dispatch_type") or str(r.get("dispatch_type")) == "nan":
        r.update(dispatch_type="none", dispatch_info="指令なし", dispatch_station_ahead=-1.0,
                 dispatch_elapsed=0.0, dispatch_expected_dwell=0.0)
    return r


def reachable(r):
    """今の環境で起こりうる状態か。過走を構造的に禁止する前の生成器は、駅を過ぎて走る行や
    止まり切れない行を作っていた（ymulti系で359〜635行・legacyで3,656行）。今の新世代データには0行。"""
    if r.get("current_notch") not in NOTCH_VOCAB or r.get("prev_notch") not in PREV_VOCAB:
        return False
    if _num(r.get("is_dwelling")) >= 0.5:
        return True
    dist = _num(r.get("dist_to_next_station"))
    if str(r.get("phase", "")).startswith("駅停車完了"):
        return abs(dist) <= 10.0 and _num(r.get("current_speed")) <= 1.0
    return dist >= 0.0 and _num(r.get("delta_stop")) >= -1.0


def load_candidates():
    seen, rows, n_src = set(), [], {}
    for d, pat in SOURCES:
        for p in sorted(glob.glob(os.path.join(d, pat))):
            name = os.path.basename(p)
            if name.startswith(SKIP_FILES) or "failed" in name:
                continue
            df = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
            if "forward_info" not in df or "position" not in df:
                continue
            legacy = name.startswith("legacy")
            if legacy:
                df = df[df["forward_info"].astype(str).str.contains("先行列車なし")]
                L = df["section"].fillna(0).astype(int).map({i: x * 1000.0 for i, x in enumerate(SECTION_DISTANCE_KM)})
                df = df[df["dist_to_next_station"].astype(float) <= L + 1.0]
            n = 0
            for r in df.to_dict("records"):
                k = reeval_key(r)
                if k in seen:
                    continue
                seen.add(k)
                r = {c: r.get(c) for c in rf.RAW_COLS if c in r}
                r["reeval_src"] = f"{d}/{name}"
                r["reeval_key"] = k
                r["_legacy"] = legacy
                rows.append(r)
                n += 1
            n_src[f"{d}/{name}"] = n
    return rows, n_src


# =============================================================================
def group_of(r):
    ph = str(r["phase"])
    if _num(r.get("is_dwelling")) >= 0.5:
        return "04_駅停車"
    if ph.startswith("駅停車完了"):
        return "01_停車完了"
    if ph.startswith("次駅への減速"):
        return "02_減速"
    if ph.startswith("駅出発直後"):
        return "03_出発直後"
    if ph.startswith("巡航"):
        return "09_保留_巡航_通常運転" if r["mode"] == "normal" else "05_巡航_通常運転以外"
    return "06_その他"


def stratum_of(r):
    dv = float(r["current_speed"]) - float(r["v_std"])
    return (int(r["section"]), r["mode"], str(r["current_notch"])[:2], str(r.get("prev_notch", ""))[:2],
            int(np.digitize(dv, [-15, -5, -2, 0, 2, 5, 10])),
            int(np.digitize(float(r["dist_to_next_station"]), [20, 100, 400, 1000])),
            int(rf.extract_forward_info(str(r["forward_info"]))[0] >= 0.5), str(r.get("dispatch_type")))


def farthest_points(X, k, seed_d):
    if k >= len(X):
        return list(range(len(X)))
    picked = [int(np.argmax(seed_d))]
    dmin = np.linalg.norm(X - X[picked[0]], axis=1)
    while len(picked) < k:
        i = int(np.argmax(dmin))
        picked.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[i], axis=1))
    return picked


def _pick(gv, q, cand, Xc):
    """候補 gv から q 行を選ぶ。層ごとに√件数で枠を配り、層の中は互いに離れた順に選ぶ。"""
    if q <= 0 or not len(gv):
        return []
    st = defaultdict(list)
    for i, r in zip(gv.index, gv.to_dict("records")):
        st[stratum_of(r)].append(i)
    ws = {k: np.sqrt(len(ix)) for k, ix in st.items()}
    tot = sum(ws.values())
    chosen = []
    for k, ix in st.items():
        qq = max(1, int(round(q * ws[k] / tot)))
        loc = [cand.index.get_loc(i) for i in ix]
        sel = farthest_points(Xc[loc], min(qq, len(ix)), cand.loc[ix, "_dist"].values)
        chosen += [ix[j] for j in sel]
    return sorted(chosen, key=lambda i: -cand.loc[i, "_dist"])[:q]


def main():
    ap = argparse.ArgumentParser(description="過去の世代で評価した状態を、今のプロンプトで評価し直すCSVを作る")
    ap.add_argument("--rows", type=int, default=1200, help="書き出す行数の目安（保留分を含む）")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--plan", action="store_true", help="件数だけ表示して書き出さない")
    a = ap.parse_args()

    rows, n_src = load_candidates()
    print(f"候補（重複を除く）{len(rows):,} 行")
    for k, v in n_src.items():
        print(f"   {k[-64:]:64s} {v:6,}")
    rows = [recompute_legacy(r) if r["_legacy"] else r for r in rows]
    n0 = len(rows)
    rows = [r for r in rows if reachable(r)]
    print(f"今の環境で起こらない状態・語彙に無いノッチの行を除く: {n0:,} → {len(rows):,} 行")
    rows = [fill_new(r) for r in rows]
    cand = pd.DataFrame(rows)
    cand["mode"] = [rf.decide_mode(r) for r in cand.to_dict("records")]

    # 今の学習データからの距離
    tr = pd.concat([pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
                    for p in glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))], ignore_index=True)
    Xt = rf.build_state_matrix(tr)[0]
    sc = StandardScaler().fit(Xt)
    Xt = sc.transform(Xt)
    nn = NearestNeighbors(n_neighbors=2).fit(Xt)
    thr = float(np.percentile(nn.kneighbors(Xt)[0][:, 1], 95))
    Xc = sc.transform(rf.build_state_matrix(cand)[0])
    cand["_dist"] = nn.kneighbors(Xc, n_neighbors=1)[0][:, 0]
    cand["_group"] = [group_of(r) for r in cand.to_dict("records")]
    ood = cand[cand["_dist"] > thr]
    print(f"\n今の学習データ {len(tr):,} 行 / 範囲外の基準 {thr:.2f} / 範囲外の候補 {len(ood):,} 行")

    # グループへの枠（√件数に比例・停車完了は上限あり）
    cnt = ood["_group"].value_counts().to_dict()
    w = {g: np.sqrt(n) for g, n in cnt.items()}
    quota = {g: int(round(a.rows * w[g] / sum(w.values()))) for g in w}
    if "01_停車完了" in quota and quota["01_停車完了"] > STOP_CAP:
        extra = quota["01_停車完了"] - STOP_CAP
        quota["01_停車完了"] = STOP_CAP
        others = [g for g in quota if g != "01_停車完了"]
        for g in others:
            quota[g] += int(round(extra * w[g] / sum(w[o] for o in others)))
    picks = {}
    for g, q in quota.items():
        gv_all = ood[ood["_group"] == g]
        # 区間0と区間1に半分ずつ配る（legacy は単一区間＝区間0だけなので、件数比だと区間1が埋もれる）。
        # 片方の候補が足りなければ残りをもう片方へ回す。
        secs = sorted(gv_all["section"].astype(int).unique())
        q_sec = {sc_: q // len(secs) for sc_ in secs}
        for sc_ in secs:
            short = q_sec[sc_] - int((gv_all["section"].astype(int) == sc_).sum())
            if short > 0:
                q_sec[sc_] -= short
                for o in secs:
                    if o != sc_:
                        q_sec[o] += short
        chosen_all = []
        for sc_ in secs:
            chosen_all += _pick(gv_all[gv_all["section"].astype(int) == sc_], q_sec[sc_], cand, Xc)
        picks[g] = cand.loc[chosen_all]

    print("\n■ グループ別（範囲外の候補 → 選ぶ行）")
    for g in sorted(quota):
        sub = picks[g]
        print(f"   {g:22s} {cnt[g]:6,} → {len(sub):4d} 行  区間{sub['section'].value_counts().sort_index().to_dict()}"
              f" モード{sub['mode'].value_counts().to_dict()}")
    now = sum(len(v) for g, v in picks.items() if not g.startswith("09"))
    hold = sum(len(v) for g, v in picks.items() if g.startswith("09"))
    print(f"   合計 {now + hold} 行（すぐ評価してよい {now} 行 ＋ 保留 {hold} 行）"
          f" → LLMが毎時60行なら約{now/60:.0f}時間＋{hold/60:.0f}時間")
    if a.plan:
        return

    os.makedirs(a.out_dir, exist_ok=True)
    cols = list(rf.RAW_COLS) + ["reeval_src", "reeval_key"]
    for g, sub in sorted(picks.items()):
        path = os.path.join(a.out_dir, f"{g}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            for r in sub.to_dict("records"):
                r = fill_new(r, exact=True)          # 現示回避速度を厳密に計算し直す
                out = {c: ("" if (r.get(c) is None or (isinstance(r.get(c), float) and np.isnan(r.get(c))))
                           else r.get(c)) for c in cols}
                for c in rf.LLM_OUTPUT_COLS:
                    out[c] = ""
                wr.writerow(out)
        print(f"  → {path}  {len(sub)} 行")


if __name__ == "__main__":
    main()
