# -*- coding: utf-8 -*-
"""
報酬の健全性チェックで、報酬NNが走り方の順位を取り違えている区間の状態を選び、LLM評価用CSVにする（2026-10-16）。

DQN は報酬NNの穴を突く（例: 出発1秒惰行・v_std を少し上回る走り）。健全性チェック（check_reward_sanity_ymulti.py）で
「基準の走り方より得になってしまった走り方」がある区間を、今の報酬NNで自動で見つけ、その区間で基準の走り方と得になった走り方が
通る各状態で、許される各ノッチを1歩ずつ試す。報酬NNの評価とルール報酬（プロンプトの規則の実行できる下書き）の食い違いが
大きい状態・ノッチの順位が逆になる状態を、区間ごとに選ぶ（ラベルは LLM が付ける。ルール報酬は選ぶ目安にだけ使う）。

選び方
    点数 ＝ ノッチごとの |報酬NN − ルール報酬| の最大 ＋ 0.3 ×（最も高いノッチが報酬NNとルール報酬で違う）
    区間の中では点数の高い順に、同じ走り方の中で駅からの距離が --spacing m（既定25m）以上離れた状態を選ぶ。
    停車完了・先行待ち（0.5で決まる）は選ばない。行は走行中の状態の全ノッチ（禁止された行動は除く）。

出力: <out-dir>/00_健全性チェックの取り違え.csv（評価ランナーはファイル名の順に処理するので最初に評価される）

使い方:
    uv run python generate_eval_csv_sanity_gap_ymulti.py --plan                   # 不合格の区間と候補数だけ
    uv run python generate_eval_csv_sanity_gap_ymulti.py --out-dir 評価用csv_Yamagata_coverage2 --rows 300
"""
import os
import io
import csv
import argparse
import contextlib

import numpy as np

import config_ymulti as CFG
import reward_features_ymulti as RF
import rule_reward_ymulti as RR
import check_reward_sanity_ymulti as CK
from actions import Actions
from environment_ymulti import EnvironmentYMulti

TAG = {int(Actions.coasting): "C", int(Actions.acceleration): "P", int(Actions.deceleration): "B"}
OUT_FILE = "00_健全性チェックの取り違え.csv"


def failing_cells(env):
    """今の報酬NNで不合格になる区間（シナリオ・区間・基準の走り方・得になった走り方・区間の出発の保存）。"""
    pol = dict(CK.POLICIES)
    cells = []
    for sname, kw, kind in CK.SCENARIOS:
        starts = CK.section_starts(env, kw)
        res = {name: {k: CK.run_section(env, snap, p) for k, snap in starts.items()} for name, p in CK.POLICIES}
        for k, snap in starts.items():
            ref = max(CK.REFERENCE[kind], key=lambda n: res[n][k])
            bad = [c for c in ["這う100m", "這う300m"] + CK.CHECKS[kind] if res[c][k] > res[ref][k] + 1e-6]
            if bad:
                cells.append({"scenario": sname, "section": k, "ref": ref, "bad": bad, "snap": snap,
                              "gain": {c: res[c][k] - res[ref][k] for c in bad}})
    return cells, pol


def probe(env, snap, policy, max_steps=4000):
    """走り方に沿って進み、各状態で許される各ノッチを1歩試した（歩, ノッチ, 生の状態, 報酬NN, ルール報酬）を返す。"""
    env.restore(snap)
    st, sec0, out = {"braking": False}, env.section, []
    for k in range(max_steps):
        if env.is_dwelling or env.section != sec0:
            break
        s0 = env.snapshot()
        trial = []
        for b in range(3):
            env.restore(s0)
            if env.forbidden_action[b]:
                continue
            env.step(b)
            raw = dict(env.last_raw_state)
            trial.append((b, raw, float(env.last_llm_reward), float(RR.evaluate(raw))))
        env.restore(s0)
        a = CK.apply_forbid(env, st, policy(env, st))
        _, _, done = env.step(a)
        out.append((k, trial))
        if done:
            break
    return out


def score(trial):
    nn = np.array([t[2] for t in trial])
    ru = np.array([t[3] for t in trial])
    gap = float(np.max(np.abs(nn - ru)))
    flip = float(set(np.flatnonzero(nn >= nn.max() - 1e-9)).isdisjoint(np.flatnonzero(ru >= ru.max() - 1e-9)))
    return gap + 0.3 * flip, gap, flip


def main():
    ap = argparse.ArgumentParser(description="健全性チェックで報酬NNが順位を取り違えた区間の状態をLLM評価用CSVにする")
    ap.add_argument("--rows", type=int, default=300, help="書き出す行数の上限（1状態あたり最大3行）")
    ap.add_argument("--spacing", type=float, default=25.0, help="同じ走り方の中で選ぶ状態どうしの駅からの距離の間隔[m]")
    ap.add_argument("--stop-mode", choices=list(CFG.STOP_MODES), default="precise")
    ap.add_argument("--out-dir", default="評価用csv_Yamagata_coverage2")
    ap.add_argument("--plan", action="store_true", help="不合格の区間と候補数だけ表示する")
    a = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        env = EnvironmentYMulti(load_reward_predictor=True, reward_mode="auto", stop_mode=a.stop_mode)
    print(f"報酬: {'報酬NN' if env.reward_predictor is not None else 'ルール報酬（報酬NNが読めない）'}・停止: {a.stop_mode}")
    cells, pol = failing_cells(env)
    if not cells:
        print("健全性チェックはすべて合格。選ぶ区間がありません。")
        return
    n_states = max(1, a.rows // 3)
    per = max(1, n_states // len(cells))
    rows, summary = [], []
    for c in cells:
        names = [c["ref"]] + c["bad"]
        cand = []
        for name in names:
            for k, trial in probe(env, c["snap"], pol[name]):
                if not trial:
                    continue
                r0 = trial[0][1]
                if str(r0.get("phase", "")).startswith("駅停車完了") or RR.waiting_at_limit(r0):
                    continue
                s, gap, flip = score(trial)
                cand.append((s, gap, flip, name, k, float(r0.get("dist_to_next_station") or 0.0), trial))
        cand.sort(key=lambda x: -x[0])
        picked, taken = [], {}
        for x in cand:
            if len(picked) >= per:
                break
            d = taken.setdefault(x[3], [])
            if any(abs(x[5] - dd) < a.spacing for dd in d):
                continue
            d.append(x[5])
            picked.append(x)
        label = f"{c['scenario']}_区間{c['section']}"
        summary.append((label, c["ref"], ", ".join(f"{b}{c['gain'][b]:+.2f}" for b in c["bad"]), len(cand),
                        np.mean([x[1] for x in cand]) if cand else float("nan"), sum(x[2] for x in cand), len(picked)))
        for s, gap, flip, name, k, dist, trial in picked:
            for b, raw, nn, ru in trial:
                raw = dict(raw)
                raw["run_id"] = f"sg__{label}__{name}__k{k}__{TAG[b]}"
                raw.update({"mode": "", "reward": "", "reason": "", "sg_cell": label, "sg_policy": name,
                            "sg_nn": f"{nn:.3f}", "sg_rule": f"{ru:.3f}"})
                rows.append(raw)
    print(f"\n{'区間':<26}{'基準':<10}{'得になった走り方（基準との収益の差）':<44}{'候補':>6}{'差の平均':>8}{'順位が逆':>8}{'選ぶ':>6}")
    for lab, ref, bad, n, g, fl, p in summary:
        print(f"{lab:<26}{ref:<10}{bad:<44}{n:>6}{g:>8.2f}{int(fl):>8}{p:>6}")
    n_st = len({r["run_id"].rsplit("__", 1)[0] for r in rows})
    print(f"合計 {n_st} 状態・{len(rows)} 行")
    if a.plan:
        return
    os.makedirs(a.out_dir, exist_ok=True)
    cols = list(RF.RAW_COLS) + ["sg_cell", "sg_policy", "sg_nn", "sg_rule"]
    path = os.path.join(a.out_dir, OUT_FILE)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            o = {k: ("" if r.get(k) is None else r.get(k, "")) for k in cols}
            for k, v in o.items():
                if isinstance(v, float):
                    o[k] = f"{v:.4f}"
            wr.writerow(o)
    print(f"→ {path}")


if __name__ == "__main__":
    main()
