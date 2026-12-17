# -*- coding: utf-8 -*-
"""
知識を与えたプロンプトの変種（K0〜K3・prompt_knowledge_ymulti.py）を比べる試験の状態を選び、LLM評価用CSVにする（2026-10-16）。

評価済みの「同じ状態の全ノッチの組」（走行中は惰行・力行・制動の3つ、駅停車中は発車・待機の2つ）から、局面ごとに状態を選ぶ。
同じ状態の全ノッチを評価するので、変種ごとに「どのノッチが最も良いか」「どのモードを重んじたか」「ノッチの間でモードがそろうか」を比べられる。

局面（既定100状態。判断の余地がある局面を厚く、規則が値を決める局面は対照として少し）
    A 運転モードの重複（駅間停車防止＋遅延回復〔先行まもなく発車／まだ先〕・間隔調整＋遅延回復・駅間停車防止＋間隔調整）
    B 遅延回復（朝ラッシュ＝前後に列車がいる〔先行が近い／遠い〕・日中・維持帯の勾配）
    C 間隔調整だけ（前詰まり／後詰まり）
    D 駅停車中（状況①で乖離が大きい・状況②③）・指令あり
    E 対照（日中の通常運転の巡航・次駅への減速・出発直後と加速区間）

選び方
    ・ノコギリ運転の上限で0点になる状態（直前のノッチが5秒未満）、先行待ちで0.5に決まる状態、停車完了は外す
    ・「駅間停車防止＋遅延回復・先行まもなく発車（クリア残30秒以下）」は評価済みの組に1状態しか無いので、DQN のテスト走行
      （--synth-run）を記録どおり再生し、その局面に当たった歩の直前の状態から3ノッチを1歩ずつ試して作る（元のラベルは無い）
    ・局面の中は v7 で評価した組を優先し、特徴（区間・駅までの距離・速度・遅れ・乖離・先行クリア残・停車経過）が互いに離れた順に選ぶ
    ・行は局面を順に回して並べる（途中で止めても、どの局面も同じくらい評価済みになる）

出力（評価ランナーは --in-dir の直下の *.csv だけを読む）
    評価用csv_Yamagata_knowledge/01_知識の試験.csv     … 評価する行（mode・reward・reason は空。kx_* の列は比べるための控え）
    評価用csv_Yamagata_knowledge/参考/状態の一覧.csv    … 選んだ状態と局面
    評価用csv_Yamagata_knowledge/参考/元のラベル.csv    … 元の評価（同じ v7 のプロンプトで評価し直したときのばらつきを見る）

使い方:
    uv run python generate_eval_csv_knowledge_ymulti.py --plan      # 局面ごとの候補数だけ
    uv run python generate_eval_csv_knowledge_ymulti.py             # 書き出す（既定100状態）
    uv run python run_knowledge_experiment_ymulti.py                # K0〜K3 を評価する（評価が終わったら比べる）
"""
import io
import os
import re
import glob
import random
import argparse
import contextlib

import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as RF
import rule_reward_ymulti as RR
import prompt_knowledge_ymulti as PK
import refresh_train_data_ymulti as RT

OUT_DIR = "評価用csv_Yamagata_knowledge"
SYNTH_RUN = "data_ymulti/20261014093329_split"     # 足りない局面を作るのに再生する DQN のテスト走行（精密停止の学習）
SYNTH_CYCLES = 8                                    # その最後の何回分のテストを使うか
OUT_FILE = "01_知識の試験.csv"
# 全ノッチの組を持つ評価済みの出力先（run_id の末尾が __C / __P / __B）
SOURCES = [("評価済ログ_Yamagata_v7_gap", "v7"), ("評価済ログ_Yamagata_v7_new", "v7"), ("評価済ログ_Yamagata_v7_reeval", "v7"),
           ("評価済ログ_Yamagata_v6_gap", "v6"), ("評価済ログ_Yamagata_reeval_hold", "v5")]
NOTCH_OF = {"C": "惰行中", "P": "力行（加速）中", "B": "ブレーキ（減速）中"}

# (キー, 名前, 状態の数)。割り当ては下の順に最初に当てはまった局面（指令あり → 停車中 → 重複 → …）
STRATA = [
    ("D3", "指令あり", 6),
    ("D1", "停車中_状況1_間隔の判断", 8),
    ("D2", "停車中_状況2と3", 6),
    ("A1", "重複_駅間停車防止と遅延回復_先行まもなく発車", 6),
    ("A2", "重複_駅間停車防止と遅延回復_先行の発車はまだ先", 6),
    ("A3", "重複_間隔調整と遅延回復", 8),
    ("A4", "重複_駅間停車防止と間隔調整", 6),
    ("B4", "遅延回復_維持帯の勾配", 6),
    ("B1", "朝ラッシュ_遅延回復だけ_先行が近い", 8),
    ("B2", "朝ラッシュ_遅延回復だけ_先行が遠いか後続だけ", 8),
    ("B3", "日中_遅延回復", 8),
    ("C1", "間隔調整だけ_前詰まり", 5),
    ("C2", "間隔調整だけ_後詰まり", 5),
    ("E2", "対照_次駅への減速", 5),
    ("E3", "対照_出発直後と加速区間", 4),
    ("E1", "対照_日中_通常運転の巡航", 5),
]


def num(r, k, default=0.0):
    try:
        v = float(r.get(k))
        return default if v != v else v
    except (TypeError, ValueError):
        return default


def stratum_of(r):
    """代表の行（走行中は惰行、停車中は待機）から局面を決める。当てはまらなければ None。"""
    dwelling = num(r, "is_dwelling") >= 0.5
    phase = str(r.get("phase", ""))
    if phase.startswith("駅停車完了") or RR.waiting_at_limit(r):
        return None
    modes = [m[0] for m in RF.active_modes(r)]
    fwd, bwd = PK.trains_present(r)
    clear, dev = num(r, "forward_clear_remaining_time"), num(r, "headway_deviation")
    if str(r.get("dispatch_type") or "none") not in ("none", ""):
        return "D3"
    if dwelling:
        if num(r, "dwell_elapsed") < num(r, "dwell_min", CFG.DWELL_MIN):
            return None
        reach = num(r, "time_to_stop_limit")
        if clear <= reach - 30.0:
            return "D1" if (bwd and abs(dev) >= CFG.SPACING_HOLD_DEVIATION_S) else None
        return "D2"
    ms = set(modes)
    if ms == {"anti_mid_stop", "delay_recovery"}:
        return "A1" if 0.0 < clear <= CFG.ANTI_MID_STOP_OVERRIDE_CLEAR_S else "A2"
    if ms == {"spacing", "delay_recovery"}:
        return "A3"
    if ms == {"anti_mid_stop", "spacing"}:
        return "A4"
    if modes == ["delay_recovery"]:
        if "維持帯の中" in RR.delay_recovery_case(r)[0]:
            return "B4"
        if fwd or bwd:
            fd = RF.extract_forward_info(str(r.get("forward_info", "")))[1]
            return "B1" if (fwd and fd < 1000.0) else "B2"
        return "B3"
    if modes == ["spacing"]:
        return "C1" if dev < 0 else "C2"
    if modes == ["normal"] and not (fwd or bwd):
        if phase.startswith("次駅への減速"):
            return "E2"
        if phase.startswith("駅出発直後") or RF.in_std_accel(r):
            return "E3"
        if phase.startswith("巡航"):
            return "E1"
    return None


def load_groups():
    """全ノッチがそろった組を読む。戻り値は (組のキー → 行のリスト, 組のキー → (出力先, 世代))。"""
    groups, src_of = {}, {}
    for src, gen in SOURCES:
        d = RT.load_source(src)
        if d is None:
            print(f"  {src}: 見つかりません")
            continue
        d = d[pd.to_numeric(d["reward"], errors="coerce").between(0.0, 1.0)]
        n = 0
        for r in d.to_dict("records"):
            m = re.match(r"^(.*)__([CPB])$", str(r.get("run_id", "")))
            if not m or NOTCH_OF[m.group(2)] != str(r.get("current_notch")):
                continue
            key = f"{src}|{m.group(1)}"
            if key in src_of and src_of[key][0] != src:
                continue
            groups.setdefault(key, {})[m.group(2)] = r
            src_of[key] = (src, gen)
            n += 1
        print(f"  {src}（{gen}）: 組の行 {n:,}")
    out = {}
    for key, rows in groups.items():
        first = next(iter(rows.values()))
        dwelling = num(first, "is_dwelling") >= 0.5
        need = {"P", "B"} if dwelling else {"C", "P", "B"}
        if set(rows) != need:
            continue
        out[key] = [rows[k] for k in ("C", "P", "B") if k in rows]
    return out, src_of


# 候補が少ない局面だけ、直前のノッチの継続時間の条件をゆるめる（2秒以上）。足りない分は FALLBACK の局面に回す
RELAX = {"A1": 2.0, "A2": 2.0, "D2": 2.0, "E2": 2.0}
FALLBACK = ["D3", "C1", "A3", "B1", "B3", "A4"]


def steady(rows, min_prev=5.0):
    """直前のノッチを min_prev 秒以上続けていた状態か（切り替えた行の直前の継続時間で見る）。ノコギリ運転の上限で0点になる状態を外す。"""
    if num(rows[0], "is_dwelling") >= 0.5:
        return True
    sw = [r for r in rows if str(r.get("current_notch", ""))[:2] != str(r.get("prev_notch", ""))[:2]]
    return all(num(r, "prev_notch_duration") >= min_prev for r in sw) if sw else True


def feat(r):
    return np.array([num(r, "section"), num(r, "dist_to_next_station") / 1400.0, num(r, "current_speed") / 70.0,
                     num(r, "total_delay") / 120.0, num(r, "headway_deviation") / 120.0,
                     num(r, "forward_clear_remaining_time") / 120.0, num(r, "dwell_elapsed") / 120.0])


def farthest_first(keys, rep, k, rng):
    """互いに離れた順に k 個選ぶ（最初の1つは乱数）。"""
    if len(keys) <= k:
        return list(keys)
    X = np.stack([feat(rep[key]) for key in keys])
    chosen = [int(rng.integers(len(keys)))]
    dmin = np.linalg.norm(X - X[chosen[0]], axis=1)
    while len(chosen) < k:
        i = int(np.argmax(dmin))
        chosen.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[i], axis=1))
    return [keys[i] for i in chosen]


def synth_a1(n, run_dir, n_cycles, seed):
    """「駅間停車防止＋遅延回復・先行まもなく発車」の状態を、DQN のテスト走行の再生から作る（全ノッチの組のリスト）。"""
    import generate_eval_csv_v7new_ymulti as V7
    from environment_ymulti import EnvironmentYMulti
    if n <= 0 or not os.path.isdir(run_dir):
        return []
    cycles = sorted({int(os.path.basename(p).split("_")[0]) for p in glob.glob(os.path.join(run_dir, "*_0_meta.json"))})[-n_cycles:]
    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule")     # 精密停止の学習の記録なので precise
        cands = [c for c in V7.border_candidates(env, run_dir, set(cycles))
                 if 0.0 < c["clear"] <= CFG.ANTI_MID_STOP_OVERRIDE_CLEAR_S]
        picked = V7._spread(cands, key=lambda c: int(c["clear"] // 10), n=min(len(cands), 6 * n), rng=random.Random(seed))
        rows = V7.border_rows(env, run_dir, picked)
    groups = {}
    for r in rows:
        m = re.match(r"^(.*)__([CPB])$", str(r["run_id"]))
        groups.setdefault(m.group(1), []).append(r)
    out = []
    for key, g in groups.items():
        g = sorted(g, key=lambda r: "CPB".index(str(r["run_id"])[-1]))
        if len(g) < 2 or not steady(g, 2.0):
            continue
        r0 = next((r for r in g if r["current_notch"] == "惰行中"), g[0])
        # 局面の割り当て（stratum_of）では指令ありが先に来るが、ここでは重複の条件を直接見る
        # （DQN のテストでこの重複が起きるのはほとんど指令ありのシナリオ。指令の情報は状況欄に出る）
        clear = num(r0, "forward_clear_remaining_time")
        if ({m[0] for m in RF.active_modes(r0)} == {"anti_mid_stop", "delay_recovery"}
                and 0.0 < clear <= CFG.ANTI_MID_STOP_OVERRIDE_CLEAR_S and not RR.waiting_at_limit(r0)):
            out.append((key, g))
    print(f"  DQN のテスト走行（{os.path.basename(run_dir)}・最後の{len(cycles)}回）から: 候補の歩 {len(cands)}・作った組 {len(out)}")
    return out[:n]


def main():
    ap = argparse.ArgumentParser(description="知識を与えたプロンプトの変種を比べる試験の状態を選ぶ")
    ap.add_argument("--plan", action="store_true", help="局面ごとの候補数だけ表示する")
    ap.add_argument("--seed", type=int, default=20261016)
    ap.add_argument("--scale", type=float, default=1.0, help="各局面の状態の数を何倍にするか（既定1.0＝100状態）")
    ap.add_argument("--synth-run", default=SYNTH_RUN, help="足りない局面を作るのに再生する DQN の run")
    ap.add_argument("--synth-cycles", type=int, default=SYNTH_CYCLES)
    a = ap.parse_args()

    groups, src_of = load_groups()
    rep = {}
    cand = {k: [] for k, _, _ in STRATA}
    for key, rows in groups.items():
        r0 = rows[0] if num(rows[0], "is_dwelling") < 0.5 else rows[-1]     # 走行中は惰行、停車中は待機の行
        s = stratum_of(r0)
        if s is None or not steady(rows, RELAX.get(s, 5.0)):
            continue
        rep[key] = r0
        cand[s].append(key)

    # 「先行まもなく発車」の重複が足りなければ、DQN のテスト走行から作って足す
    want_a1 = max(1, int(round(dict((k, n) for k, _, n in STRATA)["A1"] * a.scale)))
    for key, g in synth_a1(want_a1 - len(cand["A1"]), a.synth_run, a.synth_cycles, a.seed):
        gk = f"環境で作成|{key}"
        groups[gk] = g
        src_of[gk] = (f"環境で作成（{os.path.basename(a.synth_run)}）", "なし")
        rep[gk] = next((r for r in g if r["current_notch"] == "惰行中"), g[0])
        cand["A1"].append(gk)

    rng = np.random.default_rng(a.seed)
    want = {k: max(1, int(round(n * a.scale))) for k, _, n in STRATA}
    # 候補が足りない局面の不足分を、候補の多い局面へ回す
    short = sum(max(0, want[k] - len(cand[k])) for k in want)
    for k in want:
        want[k] = min(want[k], len(cand[k]))
    for k in FALLBACK:
        while short > 0 and want[k] < len(cand[k]):
            want[k] += 1
            short -= 1
    chosen = {}
    print(f"\n{'局面':<4}{'名前':<34}{'候補':>6}{'v7':>6}{'選ぶ':>6}")
    for k, name, _n in STRATA:
        n = want[k]
        keys = sorted(cand[k])
        v7 = [x for x in keys if src_of[x][1] in ("v7", "なし")]
        rest = [x for x in keys if src_of[x][1] not in ("v7", "なし")]
        pick = farthest_first(v7, rep, n, rng) if n else []
        if len(pick) < n:
            pick += farthest_first(rest, rep, n - len(pick), rng)
        chosen[k] = pick
        print(f"{k:<4}{name:<34}{len(keys):>6}{len(v7):>6}{len(pick):>6}")
    total = sum(len(v) for v in chosen.values())
    print(f"合計 {total} 状態（候補が足りず回せなかった分 {short}）")
    if a.plan:
        return

    # 局面を順に回して並べる（途中で止めても局面が偏らない）
    order, i = [], 0
    while any(i < len(v) for v in chosen.values()):
        for k, _, _ in STRATA:
            if i < len(chosen[k]):
                order.append((k, chosen[k][i]))
        i += 1
    name_of = {k: nm for k, nm, _ in STRATA}
    rows_out, states, old = [], [], []
    for gi, (k, key) in enumerate(order, 1):
        src, gen = src_of[key]
        gid = f"G{gi:03d}"
        for r in groups[key]:
            row = {c: r.get(c, "") for c in RF.RAW_COLS}
            row.update({"mode": "", "reward": "", "reason": "",
                        "kx_group": gid, "kx_stratum": f"{k}_{name_of[k]}", "kx_old_reward": r.get("reward"),
                        "kx_old_llm_mode": r.get("llm_mode", ""), "kx_old_source": f"{src}（{gen}）"})
            rows_out.append(row)
            old.append({"kx_group": gid, "run_id": r.get("run_id"), "time": r.get("time"), "current_notch": r.get("current_notch"),
                        "old_reward": r.get("reward"), "old_mode": r.get("mode"), "old_llm_mode": r.get("llm_mode", ""),
                        "old_reason": r.get("reason"), "old_source": src, "old_generation": gen})
        r0 = rep[key]
        states.append({"kx_group": gid, "局面": f"{k}_{name_of[k]}", "取り込み元": f"{src}（{gen}）",
                       "ノッチの数": len(groups[key]), "区間": int(num(r0, "section")), "フェーズ": r0.get("phase"),
                       "速度": round(num(r0, "current_speed"), 1), "駅まで[m]": round(num(r0, "dist_to_next_station")),
                       "通算遅延[s]": round(num(r0, "total_delay")), "乖離[s]": round(num(r0, "headway_deviation")),
                       "先行クリア残[s]": round(num(r0, "forward_clear_remaining_time")),
                       "成立モード": "・".join(m[0] for m in RF.active_modes(r0)), "前後の列車": PK.trains_context(r0),
                       "指令": r0.get("dispatch_info", "")})
    os.makedirs(os.path.join(OUT_DIR, "参考"), exist_ok=True)
    cols = list(RF.RAW_COLS) + ["kx_group", "kx_stratum", "kx_old_reward", "kx_old_llm_mode", "kx_old_source"]
    pd.DataFrame(rows_out)[cols].to_csv(os.path.join(OUT_DIR, OUT_FILE), index=False, encoding="utf-8-sig")
    pd.DataFrame(states).to_csv(os.path.join(OUT_DIR, "参考", "状態の一覧.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(old).to_csv(os.path.join(OUT_DIR, "参考", "元のラベル.csv"), index=False, encoding="utf-8-sig")
    n_dw = sum(1 for r in rows_out if num(r, "is_dwelling") >= 0.5)
    print(f"\n→ {os.path.join(OUT_DIR, OUT_FILE)}: {len(rows_out)} 行（走行中 {len(rows_out) - n_dw}・駅停車中 {n_dw}）/ {total} 状態")
    print(f"→ {os.path.join(OUT_DIR, '参考')}/状態の一覧.csv・元のラベル.csv")


if __name__ == "__main__":
    main()
