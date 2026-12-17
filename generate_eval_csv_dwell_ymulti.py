# -*- coding: utf-8 -*-
"""駅停車中の発車判断（mode=hold_at_station）を**網羅的に**評価させるためのCSVを作る。

【なぜ専用のジェネレータが要るか】2026-09-10 の実測
    報酬NNは「指令なし・状況①」の超過停車は正しく0.0まで落とせている（ラベル0.002 / NN 0.026）。
    ところが**指令交信ありで状況③→①へ切り替わった直後**は落ちきらない。

      状況の余裕 = 停止限界到達時間 − 30 − 先行クリア残時間
      ┌──────────────┬─────────┬────────┬────────┐
      │ 余裕[秒]       │ LLMラベル │ 報酬NN  │ 学習行数 │
      ├──────────────┼─────────┼────────┼────────┤
      │ −60未満（状況③）│  0.899  │ 0.897  │  450  │
      │ −60〜−20      │  0.709  │ 0.725  │   70  │
      │ −20〜0（境界）  │  0.533  │ 0.574  │    6  │← 極薄
      │ 0〜20（①ぎりぎり）│  0.164 │ 0.465  │   42  │← 大きくずれる
      │ 20〜60        │  0.144  │ 0.600  │   39  │← 大きくずれる
      │ 60超          │  0.025  │ 0.019  │   24  │
      └──────────────┴─────────┴────────┴────────┘

    プロンプト（Step B / Step C）とLLMのラベルは正しい。**足りないのは境界帯の学習行**である。
    既存 `generate_eval_csv_ymulti.py` は停車行を1エピソードあたり2〜12行に間引くため、
    ①⇔③の切り替わりが起きる数十秒間がほとんど残らない。

【このスクリプトの方針】
    行数ではなく**セルの網羅**を優先する。停車行を
      (停車駅 × 行動 × 状況の余裕帯 × 標準停車からの超過帯 × 指令種別)
    で層化し、**1セルあたり `--cap` 行**を上限に等間隔で拾う。空セルは埋めようがないが、
    到達可能なセルはすべて埋まる。走行行は発車直後の加速フェーズだけ少量を添える
    （発車判断の結果を評価する行なので、停車行とセットで見られるようにする）。

【使い方】
    uv run python generate_eval_csv_dwell_ymulti.py --plan      # シナリオとセルの見積りだけ表示
    uv run python generate_eval_csv_dwell_ymulti.py             # → 評価用csv_Yamagata_dwell/
    uv run python generate_eval_csv_dwell_ymulti.py --cap 16 --jobs 6

    生成後のLLM評価（既存の評価が終わってから実行すること）:
    uv run python evaluate_csv_with_llm_ymulti.py \
        --in-dir 評価用csv_Yamagata_dwell --out-dir 評価済ログ_Yamagata_dwell \
        --resume --workers 4 --verbose
"""

import argparse
import csv
import os
from collections import defaultdict, Counter

import config_ymulti as CFG
import reward_features_ymulti as rf
from actions import Actions
from environment_ymulti import EnvironmentYMulti

ACC, BRK = int(Actions.acceleration), int(Actions.deceleration)
OUT_DIR_DEFAULT = "評価用csv_Yamagata_dwell"

# --- 層化の境界 ---
# 状況の余裕[秒] = 停止限界到達時間 − 30 − 先行クリア残時間（プロンプト Step B の判定式そのもの）
MARGIN_EDGES = [-120.0, -60.0, -20.0, 0.0, 20.0, 60.0, 120.0]
MARGIN_LABELS = ["③−120未満", "③−120〜−60", "③−60〜−20", "境界−20〜0",
                 "①0〜20", "①20〜60", "①60〜120", "①120超"]
# 標準停車（30秒）からの超過[秒]
OVER_EDGES = [0.001, 10.0, 20.0, 30.0, 60.0, 120.0, 240.0]
OVER_LABELS = ["超過0", "〜10", "〜20", "〜30", "〜60", "〜120", "〜240", "240超"]


def _bucket(v, edges, labels):
    for i, e in enumerate(edges):
        if v < e:
            return labels[i]
    return labels[-1]


def backward_key(r):
    """後続列車の状況を4つに分ける（2026-09-29追加）。

    プロンプトの Step B-2 は「乖離の符号」と「後続が自列車に達する時間」で
    発車／待機の正解が入れ替わる。この軸が無いと、後続ありの行が既存セルに
    埋もれて間引かれ、**新しい発車判断の帯がデータに残らない**。
    """
    if "後続列車なし" in str(r.get("backward_info", "")):
        return "後続なし"
    dev = float(r.get("headway_deviation") or 0.0)
    reach = float(r.get("backward_time_to_ego") or 600.0)
    # 【実測】乖離の符号と後続の距離は同じことを言っている（相関 −0.69）。
    # 乖離 −45 秒以下の行では後続到達時間が最小 127 秒＝接近していないので、
    # 「乖離負・後続接近」というセルは**構造的に空**になる。軸を分けない。
    if dev >= CFG.SPACING_DEVIATION_S:
        return "乖離正(後続接近)" if reach <= 120.0 else "乖離正(後続遠い)"
    if dev <= -CFG.SPACING_HOLD_DEVIATION_S:
        return "乖離負(後続遠い)"
    return "乖離小"


def strata_key(r):
    """停車行1件の層（セル）を返す。"""
    act = "発車" if r["current_notch"] == "力行（加速）中" else "待機"
    station = CFG.STATION_NAMES_JA[CFG.STATION_INDICES[int(r["section"])]]
    disp = r["dispatch_type"] or "none"
    bwd = backward_key(r)
    if float(r["dwell_elapsed"]) < CFG.DWELL_MIN:
        return (station, act, "最低停車未満", "最低停車未満", disp, bwd)
    margin = float(r["time_to_stop_limit"]) - 30.0 - float(r["forward_clear_remaining_time"])
    return (station, act,
            _bucket(margin, MARGIN_EDGES, MARGIN_LABELS),
            _bucket(float(r["dwell_over_std"]), OVER_EDGES, OVER_LABELS),
            disp, bwd)


# =============================================================================
# シナリオ（状況の余裕を広く動かすための組み合わせ）
# =============================================================================
def build_scenarios():
    """(名前, reset引数) のリスト。

    余裕の値を決めるのは「先行クリア残時間」で、これは
      ・先行の次駅での停車時間（f_train CSV の b / c）
      ・出発間隔 headway
      ・自列車が停車を続けた実時間（待つほど残時間は減る）
    の3つで動く。3つ目のおかげで**1エピソードの中で ③→②→① を通過する**ので、
    停車行を間引かずに拾えば境界帯が自然に埋まる。
    """
    sc = []
    # --- 先行なし（＝常に状況①。超過停車の減点が素直に効く局面）---
    for d in (0.0, 20.0, 60.0):
        sc.append((f"solo_d{int(d)}", {"delay": d}))
        sc.append((f"solo_d{int(d)}_sd", {"delay": d, "start_dwell": True}))

    # --- 先行あり・指令なし（先行の次駅停車が長いほど ③ から始まる）---
    for hw in (120.0, 90.0, 60.0):
        for coast in (65, 50):
            for b, c in ((30, 30), (30, 45), (30, 120), (30, 180),
                         (45, 45), (60, 60), (30, 300), (30, 420)):
                sc.append((f"hw{int(hw)}_v{coast}_b{b}_c{c}",
                           {"f_train_csv": CFG.f_train_csv(coast, b, c), "headway": hw}))

    # --- 指令交信あり ---
    # station=2（蚕桑）… 白兎に留まるのが正解。**白兎の停車行が採れる主経路**
    # station=1（白兎）… 羽前成田に留まるのが正解。起点駅の停車フェーズから始める
    for dtype in ("sick", "accident", "door", "emergency", "adjust"):
        for station in (2, 1):
            for hw in (120.0, 90.0, 60.0):
                kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, station),
                      "headway": hw,
                      "dispatch": {"type": dtype, "station": station}}
                if station == 1:
                    kw["start_dwell"] = True
                sc.append((f"disp_{dtype}_st{station}_hw{int(hw)}", kw))

    # --- 後続列車あり（2026-09-29追加）---
    # 発車と待機の正解が「乖離の符号」と「後続の接近」で入れ替わる帯を作る。
    # 0秒＝標準票の基準（乖離ほぼ0）／120秒＝1本分／360秒＝大幅遅延（乖離が負に数百秒）。
    for bd in (0.0, 120.0, 360.0):
        for b, c in ((30, 30), (30, 180), (30, 300)):
            for hw in (120.0, 90.0):
                sc.append((f"bw{int(bd)}_b{b}_c{c}_hw{int(hw)}",
                           {"f_train_csv": CFG.f_train_csv(65, b, c), "headway": hw,
                            "backward_delay": bd}))
        # 起点駅の停車から始める（羽前成田に留まるか発車するかの判断が採れる）
        sc.append((f"bw{int(bd)}_sd", {"f_train_csv": CFG.f_train_csv(65, 300, 30),
                                       "headway": 120.0, "backward_delay": bd,
                                       "start_dwell": True}))
        # 指令交信と後続が同時にある局面（留まるべき指令 vs 後続が押してくる）
        for dtype in ("door", "sick"):
            sc.append((f"bw{int(bd)}_disp_{dtype}",
                       {"f_train_csv": CFG.f_train_csv_for_dispatch(65, dtype, 2),
                        "headway": 120.0, "backward_delay": bd,
                        "dispatch": {"type": dtype, "station": 2}}))
    return sc


# 発車時刻のグリッド[秒]。最低停車30秒ちょうどから最大停車420秒まで刻む。
# 「いつ発車したか」で1エピソードにつき1行しか採れない**発車の行**を広く集めるため、
# 同じシナリオを発車時刻だけ変えて回す。
HOLD_GRID = [30, 35, 40, 50, 60, 75, 90, 110, 130, 160, 190, 220, 260, 300, 340, 380, 420]


def dwell_action(env, hold_s):
    """停車中の行動: hold_s 秒まで待機し、以後は発車。"""
    e = env.dwell_elapsed + CFG.DWELL_TIME_STEP
    if e < CFG.DWELL_MIN:
        return BRK
    return ACC if e >= hold_s else BRK


# =============================================================================
# 走行方策（停車判断が主役なので、走行は標準運転曲線の再現1本でよい）
# =============================================================================
_META_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          CFG.STANDARD_CURVE_DIR, "meta.json")


def _load_std():
    import json
    m = json.load(open(_META_PATH, encoding="utf-8"))
    return ([s["v_hold"] for s in m["sections"]], [s["coast_position"] for s in m["sections"]])


V_HOLD, X_COAST = _load_std()


def p_standard(env):
    """標準運転曲線の再現（力行→定速保持→惰行→制動）。"""
    raw = getattr(env, "last_raw_state", None)
    if raw is not None and float(raw["delta_stop"]) <= 0.0:
        return int(Actions.deceleration)
    sec = env.section
    if env.position >= X_COAST[sec]:
        return int(Actions.coasting)
    lim = min(env.current_speed_limit, env.cbtc_signal_speed, V_HOLD[sec])
    return int(Actions.acceleration) if env.speed < lim - 0.3 else int(Actions.coasting)


# =============================================================================
# エピソードの実行
# =============================================================================
def run_episode(env, hold_s, reset_kw, tail_s=25.0, max_dwells=2, max_steps=4000):
    """1エピソードを走らせ、生状態辞書の列を返す。

    停車を `max_dwells` 回終えたら、そこから `tail_s` 秒だけ走って打ち切る
    （発車直後の加速フェーズを添えるため。次駅まで走り切る必要はない）。
    """
    env.reset(**reset_kw)
    rows, n, done = [], 0, False
    n_dwell_done, tail_until = 0, None
    was_dwelling = env.is_dwelling
    while not done and n < max_steps:
        a = dwell_action(env, hold_s) if env.is_dwelling else p_standard(env)
        forb = env.forbidden_action
        if forb[a]:
            allowed = [i for i, f in enumerate(forb) if not f]
            a = BRK if (env.is_dwelling and BRK in allowed) else allowed[0]
        _s, _r, done = env.step(a)
        rows.append(dict(env.last_raw_state))
        if was_dwelling and not env.is_dwelling:      # 発車した
            n_dwell_done += 1
            if n_dwell_done >= max_dwells:
                tail_until = env.t + tail_s
        was_dwelling = env.is_dwelling
        if tail_until is not None and env.t >= tail_until:
            break
        n += 1
    return rows


# =============================================================================
# 層化抽出
# =============================================================================
def pick_stratified(episodes, cap, running_per_episode):
    """セルごとに最大 cap 行まで等間隔で拾う。走行行は発車直後を少量だけ添える。"""
    by_cell = defaultdict(list)
    running = []
    for rows in episodes:
        dwell = [r for r in rows if float(r["is_dwelling"]) >= 0.5]
        run = [r for r in rows if float(r["is_dwelling"]) < 0.5]
        for r in dwell:
            by_cell[strata_key(r)].append(r)
        # 走行行は「最後の発車の直後」を優先して拾う（発車判断の帰結を見る行）
        if run and running_per_episode > 0:
            depart_idx = [i for i, r in enumerate(run)
                          if r["phase"] == "駅出発直後の加速フェーズ（20秒以内）"]
            pool = [run[i] for i in depart_idx] or run
            step = max(1, len(pool) // running_per_episode)
            running.extend(pool[::step][:running_per_episode])

    out, cell_counts = [], {}
    for cell, rs in by_cell.items():
        rs.sort(key=lambda r: float(r["time"]))
        step = max(1, len(rs) // cap)
        picked = rs[::step][:cap]
        out.extend(picked)
        cell_counts[cell] = (len(rs), len(picked))
    return out, running, cell_counts


# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="駅停車中の発車判断を網羅的に評価させるLLM評価用CSVを生成する")
    ap.add_argument("--out-dir", default=OUT_DIR_DEFAULT)
    ap.add_argument("--cap", type=int, default=12, help="1セルあたりの上限行数（既定12）")
    ap.add_argument("--running", type=int, default=4,
                    help="1エピソードあたりに添える走行行（発車直後）の数（既定4・0で無し）")
    ap.add_argument("--hold-grid", nargs="*", type=int, default=None,
                    help="発車時刻[秒]のグリッド（既定は30〜420の17点）")
    ap.add_argument("--tail", type=float, default=25.0, help="最後の発車後に走らせる秒数")
    ap.add_argument("--plan", action="store_true", help="シナリオ数と見積りだけ表示して終了")
    a = ap.parse_args(argv)

    scenarios = build_scenarios()
    grid = a.hold_grid or HOLD_GRID
    jobs = [(sn, kw, h) for sn, kw in scenarios for h in grid]
    print("=== 駅停車中の発車判断・網羅CSVの生成 ===")
    print(f"  シナリオ {len(scenarios)} 種 × 発車時刻 {len(grid)} 点 = {len(jobs)} エピソード")
    print(f"  層 = (停車駅 × 行動 × 状況の余裕帯 × 超過帯 × 指令種別) / 1セル上限 {a.cap} 行")
    if a.plan:
        for sn, _ in scenarios:
            print(f"    {sn}")
        print(f"  発車時刻グリッド: {grid}")
        return 0

    env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule")
    episodes = []
    for i, (sname, kw, hold) in enumerate(jobs, 1):
        try:
            rows = run_episode(env, float(hold), kw, tail_s=a.tail)
        except Exception as ex:
            print(f"  [skip] {sname} hold={hold}: {type(ex).__name__}: {ex}")
            continue
        rid = f"dwell__{sname}__hold{hold}"
        for r in rows:
            r["run_id"] = rid
        episodes.append(rows)
        if i % 100 == 0 or i == len(jobs):
            print(f"  {i}/{len(jobs)} エピソード")

    dwell_rows, run_rows, cells = pick_stratified(episodes, a.cap, a.running)
    all_rows = sorted(dwell_rows + run_rows, key=lambda r: (r["run_id"], float(r["time"])))

    # ---- 書き出し（指令種別ごとに1ファイル）----
    os.makedirs(a.out_dir, exist_ok=True)
    by_file = defaultdict(list)
    for r in all_rows:
        by_file[r["dispatch_type"] or "none"].append(r)
    for key, rows in sorted(by_file.items()):
        path = os.path.join(a.out_dir, f"ymulti_dwell_{key}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=rf.RAW_COLS, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                out = {k: r.get(k, "") for k in rf.RAW_COLS}
                for k in rf.LLM_OUTPUT_COLS:
                    out[k] = ""
                for k, v in out.items():
                    if isinstance(v, float):
                        out[k] = f"{v:.4f}"
                w.writerow(out)
        print(f"  → {path}  {len(rows)} 行")

    # ---- 網羅状況の表示 ----
    print(f"\n合計 {len(all_rows)} 行"
          f"（停車 {len(dwell_rows)} 行 / 走行 {len(run_rows)} 行）"
          f"  到達したセル {len(cells)} 個")
    print("\n=== 状況の余裕帯 × 行動 の行数（停車経過が最低停車30秒以上の行）===")
    tbl = Counter()
    for cell, (_tot, kept) in cells.items():
        _st, act, mb, ob, _d = cell
        if mb == "最低停車未満":
            continue
        tbl[(mb, act)] += kept
    order = MARGIN_LABELS
    print(f"  {'余裕帯':<14s}{'待機':>8s}{'発車':>8s}")
    for mb in order:
        print(f"  {mb:<14s}{tbl[(mb,'待機')]:>8d}{tbl[(mb,'発車')]:>8d}")
    print(f"  {'最低停車未満':<14s}"
          f"{sum(k for c,(_t,k) in cells.items() if c[2]=='最低停車未満' and c[1]=='待機'):>8d}"
          f"{sum(k for c,(_t,k) in cells.items() if c[2]=='最低停車未満' and c[1]=='発車'):>8d}")
    print("\n=== 停車駅別 / 指令種別 ===")
    st_c, dp_c = Counter(), Counter()
    for cell, (_t, kept) in cells.items():
        st_c[cell[0]] += kept
        dp_c[cell[4]] += kept
    print("  駅: " + " / ".join(f"{k}={v}" for k, v in st_c.items()))
    print("  指令: " + " / ".join(f"{k}={v}" for k, v in sorted(dp_c.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
