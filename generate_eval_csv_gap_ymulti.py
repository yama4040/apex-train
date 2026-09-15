# -*- coding: utf-8 -*-
"""
報酬NN(ymulti)の**弱い領域を狙って**LLM評価用の走行ログCSVを追加生成する。

既に評価済みの `評価用csv_Yamagata/` はそのまま残し、追加分は
`評価用csv_Yamagata_gap/` へ出力する（LLM評価は `--in-dir` で切り替えて回す）。

【なぜ「弱い領域を狙う」必要があるか】
学習済みNNを学習データ上で評価すると、誤差が一様ではない（2026-09-02 実測・46,048行）。

    フェーズ別 MAE   駅出発直後の加速 0.133（1,408行）／巡航 0.118（14,151行）
                     次駅への減速 0.082（25,569行）／駅停車中 0.016（2,627行）
    モード別 MAE     delay_recovery 0.107 ／ anti_mid_stop 0.085 ／ normal 0.083
    真値ビン別       0.6 → 870行・0.7 → 423行しかなく、予測が中央へ寄る
                     （真値1.0 を 0.886、真値0.9 を 0.784 と過小評価／真値0.3 を 0.404 と過大評価）

つまり **「件数が少なく、かつ誤差が大きいセル」** を埋めるのが最も効く。
逆に駅停車中の発車判断（MAE 0.016）と指令交信（MAE 0.038〜0.057）は既に十分学習できており、
これ以上増やしても伸びしろが小さい。

【どう狙うか】
1. 学習データを実際にNNへ通し、**(走行フェーズ × 真値ビン) ごとの件数とMAE**を測る。
2. 候補となる走行ログを大量に生成する（間引かず全ステップを保持）。
3. 候補1行ごとに次の3つを計算する。
     ・**ルール報酬**（`rule_reward_ymulti`）… LLMラベルの代理。層化の目安にだけ使う
     ・**NNの予測**と**不確かさ**（HL-Gaussian出力のエントロピー）
     ・NNとルールの食い違い |予測 − ルール|
4. セルごとの割当数を **MAE ÷ √件数** に比例させ、
   セル内では**不確かさ＋食い違いが大きい行から**選ぶ（能動学習）。

ルール報酬はあくまで**層化の目安**であり、ラベルそのものはLLMが付ける。

使い方:
    uv run python generate_eval_csv_gap_ymulti.py --plan          # 何を狙うかだけ表示
    uv run python generate_eval_csv_gap_ymulti.py --rows 2500
    uv run python generate_eval_csv_gap_ymulti.py --rows 2500 --jobs 8
"""
import os
import csv
import glob
import json
import random
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

import config_ymulti as CFG
import reward_features_ymulti as rf
import rule_reward_ymulti as RR
import generate_eval_csv_ymulti as G      # 方策・シナリオ・エピソード実行を再利用する

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "評価用csv_Yamagata_gap")

# 真値ビン（0.0〜1.0 の0.1刻み）
NBINS = 11
# 駅停車中は既に十分学習できている（MAE 0.016）ので、追加は控えめにする
DWELL_SHARE = 0.12


# =============================================================================
# 1. 学習済みNNで「どのセルが弱いか」を測る
# =============================================================================
def load_predictor():
    """学習済みの報酬NNを読み込み、バッチ推論する関数を返す。"""
    import tensorflow as tf
    import joblib
    import histogram_loss as hl

    man = json.load(open(CFG.REWARD_MANIFEST_PATH, encoding="utf-8"))
    head = man["regressor_head"]
    if head["head"] != "hl_gauss":
        raise RuntimeError(f"HL-Gaussianヘッドを想定していますが head={head['head']} です。")
    centers = np.asarray(head["centers"], dtype=np.float32)
    model = tf.keras.models.load_model(CFG.REWARD_MODEL_PATH, compile=False)
    gate = tf.keras.models.load_model(CFG.REWARD_GATE_PATH, compile=False)
    scaler = joblib.load(CFG.REWARD_SCALER_PATH)

    def predict(df):
        """DataFrame → (予測報酬, 不確かさ0〜1)。不確かさはビン分布の正規化エントロピー。"""
        X, _ = rf.build_state_matrix(df)
        mo = np.stack([rf.mode_to_onehot(m) for m in df["mode"].fillna("normal")]).astype(np.float32)
        Z = np.hstack([scaler.transform(X), mo]).astype(np.float32)
        p_reg = model.predict(Z, batch_size=4096, verbose=0)
        p_gate = gate.predict(Z, batch_size=4096, verbose=0).flatten()
        pred = (1.0 - p_gate) * hl.expectation(p_reg, centers)
        ent = -(p_reg * np.log(p_reg + 1e-9)).sum(axis=1) / np.log(len(centers))
        # ゲートが0.5付近＝「0点か否か」も迷っている
        gate_unc = 1.0 - 2.0 * np.abs(p_gate - 0.5)
        return pred, np.clip(0.7 * ent + 0.3 * gate_unc, 0.0, 1.0)

    return predict


def measure_gaps(predict):
    """学習データを (フェーズ × 真値ビン) に切って件数とMAEを出す。"""
    dfs = []
    for p in sorted(glob.glob(os.path.join(CFG.TRAIN_CSV_DIR, "*.csv"))):
        dfs.append(pd.read_csv(p, encoding="utf-8-sig"))
    if not dfs:
        raise FileNotFoundError(f"'{CFG.TRAIN_CSV_DIR}' に学習データがありません。")
    df = pd.concat(dfs, ignore_index=True)
    df = df[pd.to_numeric(df["reward"], errors="coerce").notna()].reset_index(drop=True)
    pred, _unc = predict(df)
    y = df["reward"].astype(float).values
    df["_err"] = np.abs(pred - y)
    df["_bin"] = np.clip(np.round(y * 10).astype(int), 0, NBINS - 1)
    df["_phase"] = df["phase"].fillna("")

    cells = {}
    for (ph, b), sub in df.groupby(["_phase", "_bin"]):
        cells[(ph, int(b))] = {"n": len(sub), "mae": float(sub["_err"].mean())}
    return cells, len(df)


def cell_weights(cells):
    """セルごとの割当重み = MAE ÷ √件数。件数が少なく誤差が大きいセルほど大きい。"""
    w = {}
    for k, v in cells.items():
        w[k] = v["mae"] / max(1.0, np.sqrt(v["n"]))
    # 学習データに存在しないセル（未知の組合せ）は、既知の最大重みで扱う
    return w, (max(w.values()) if w else 1.0)


# =============================================================================
# 2. 候補プールを作る（間引かず全ステップを保持）
# =============================================================================
def build_gap_scenarios(rng):
    """既存の評価データと**別の状態**を作るためのシナリオ。

    診断で弱かった「駅出発直後の加速フェーズ」「巡航フェーズ」「delay_recovery」を
    厚くするため、自列車の出発遅延を細かく振り、先行の惰行ポイントも既存と別の値にする。
    """
    sc = []
    # 遅延を細かく振る（delay_recovery を厚くする）
    for d in (0.0, 5.0, 10.0, 25.0, 35.0, 45.0, 70.0, 90.0):
        sc.append((f"gap_solo_d{int(d)}", {"delay": d}))
    # 先行あり。既存は惰行65/50だけだったので、その間の値を使う
    for coast in (58, 45, 62):
        for hw in (110.0, 75.0, 55.0):
            for b, c in ((30, 30), (30, 120), (45, 45)):
                sc.append((f"gap_hw{int(hw)}_v{coast}_b{b}_c{c}",
                           {"f_train_csv": CFG.f_train_csv(coast, b, c), "headway": hw,
                            "delay": rng.choice([0.0, 15.0, 40.0])}))
    # 指令交信は既に十分学習できているので少数だけ（分布の連続性を保つ目的）
    for dtype in ("sick", "door"):
        for station in (2, 1):
            kw = {"f_train_csv": CFG.f_train_csv_for_dispatch(58, dtype, station),
                  "headway": 110.0, "dispatch": {"type": dtype, "station": station}}
            if station == 1:
                kw["start_dwell"] = True
                kw["headway"] = 110.0
            sc.append((f"gap_disp_{dtype}_st{station}", kw))
    return sc


def build_pool(env, scenarios, rng, max_episodes):
    """候補プールを作る。間引かず全ステップを残す（層化は後段で行う）。"""
    # 停車中の弱いセル（真値0.1/0.2/0.7/0.8 が4〜16行しかない）は
    # 「際どい局面での待機」から出るので、待機の長さを振ったパターンも混ぜる。
    dwell_kinds = ["on_time", "on_time", "wait_for_forward", "hold_60", "hold_120"]
    jobs = []
    for pname, (fn, _d) in G.RUNNING_POLICIES.items():
        prm = {}
        if pname == "coast_early":
            prm = {"coast_shift": -0.22}
        elif pname == "coast_late":
            prm = {"coast_shift": +0.18}
        for sname, kw in scenarios:
            jobs.append((pname, fn, prm, rng.choice(dwell_kinds), sname, kw))
    rng.shuffle(jobs)
    jobs = jobs[:max_episodes]

    rows = []
    for i, (pname, fn, prm, kind, sname, kw) in enumerate(jobs, 1):
        try:
            ep, _info = G.run_episode(env, fn, prm, kind, kw)
        except Exception as e:
            print(f"    [skip] {pname}/{sname}: {type(e).__name__}: {e}")
            continue
        rid = f"gap_{pname}__{kind}__{sname}"
        for r in ep:
            r["run_id"] = rid
        rows.extend(ep)
        if i % 25 == 0 or i == len(jobs):
            print(f"  候補プール {i}/{len(jobs)} エピソード  累計 {len(rows)} 行", flush=True)
    return rows


# =============================================================================
# 3. 弱いセルを狙って抽出する
# =============================================================================
def select(pool_df, weights, wmax, n_target, dwell_share,
           focus_section=None, focus_boost=1.0):
    """セル割当（MAE÷√件数に比例）＋セル内は不確かさ順で抽出する。"""
    pool_df = pool_df.copy()
    pool_df["_bin"] = np.clip(np.round(pool_df["_rule"] * 10).astype(int), 0, NBINS - 1)
    pool_df["_phase"] = pool_df["phase"].fillna("")
    is_dwell = pool_df["is_dwelling"].astype(float) >= 0.5

    picked = []
    for part, quota in (("dwell", int(n_target * dwell_share)),
                        ("run", n_target - int(n_target * dwell_share))):
        sub = pool_df[is_dwell] if part == "dwell" else pool_df[~is_dwell]
        if len(sub) == 0 or quota <= 0:
            continue
        groups = {k: g for k, g in sub.groupby(["_phase", "_bin"])}
        w = {k: weights.get((k[0], int(k[1])), wmax) for k in groups}
        if focus_section is not None:
            # 対象区間の行が多いセルほど重みを上げる（セル単位でしか配分できないため）
            for k, g in groups.items():
                frac = float((g["section"].astype(float) == focus_section).mean())
                w[k] = w[k] * (1.0 + (focus_boost - 1.0) * frac)
        tot = sum(w.values()) or 1.0
        # 割当。候補が足りないセルの余りは後段で埋める
        alloc = {k: min(len(groups[k]), int(round(quota * w[k] / tot))) for k in groups}
        for k, n in alloc.items():
            if n <= 0:
                continue
            g = groups[k]
            if focus_section is not None:
                # セル内でも対象区間の行を優先する（同点なら不確かさの大きい順）
                g = g.assign(_pri=(g["section"].astype(float) == focus_section).astype(float)
                                  * 1.0 + g["_score"])
                picked.append(g.nlargest(n, "_pri").drop(columns=["_pri"]))
            else:
                picked.append(g.nlargest(n, "_score"))
        got = sum(alloc.values())
        if got < quota:   # 余りは不確かさが大きい順に埋める
            used = pd.concat(picked).index if picked else pd.Index([])
            rest = sub.drop(index=used, errors="ignore")
            picked.append(rest.nlargest(quota - got, "_score"))
    out = pd.concat(picked).drop_duplicates(subset=["run_id", "time"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="報酬NNの弱い領域を狙って追加の評価用CSVを作る")
    ap.add_argument("--rows", type=int, default=2500, help="出力する目標行数")
    ap.add_argument("--episodes", type=int, default=260, help="候補プールを作るエピソード数")
    ap.add_argument("--seed", type=int, default=20260902)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--plan", action="store_true", help="狙う領域だけ表示して終了する")
    ap.add_argument("--focus-section", type=int, default=None, metavar="N",
                    help="この区間の行を優先的に抽出する（0=羽前成田→白兎 / 1=白兎→蚕桑）。"
                         "区間1は学習データの5.4%%しかなく、+11.4‰が1km続く物理条件が"
                         "区間0とまったく違うため、狙って厚くする必要がある")
    ap.add_argument("--focus-boost", type=float, default=4.0,
                    help="--focus-section の行に掛ける重み（既定4.0）")
    ap.add_argument("--out-name-prefix", default="gap",
                    help="出力ファイル名の接頭辞（バッチを分けるときに変える）")
    a = ap.parse_args(argv)

    print("=== 報酬NNの弱点を測定中 ===")
    predict = load_predictor()
    cells, n_train = measure_gaps(predict)
    weights, wmax = cell_weights(cells)

    print(f"  学習データ {n_train} 行 / セル {len(cells)} 個")
    print(f"\n  {'走行フェーズ':<32}{'真値':>5}{'件数':>7}{'MAE':>8}{'割当重み':>10}")
    for k in sorted(weights, key=lambda k: -weights[k])[:14]:
        ph, b = k
        print(f"  {ph[:30]:<32}{b/10:>5.1f}{cells[k]['n']:>7}{cells[k]['mae']:>8.3f}"
              f"{weights[k]:>10.5f}")
    print("  （↑ 件数が少なく誤差が大きいセルほど上に来る。ここを厚く取る）")
    if a.plan:
        return 0

    rng = random.Random(a.seed)
    from environment_ymulti import EnvironmentYMulti
    env = EnvironmentYMulti(load_reward_predictor=False, reward_mode="rule")
    scenarios = build_gap_scenarios(rng)
    print(f"\n=== 候補プールの生成（シナリオ {len(scenarios)} 種 × 方策 "
          f"{len(G.RUNNING_POLICIES)} 種 → 最大 {a.episodes} エピソード）===")
    pool = build_pool(env, scenarios, rng, a.episodes)
    if not pool:
        print("  候補が作れませんでした。"); return 1

    df = pd.DataFrame(pool)
    print(f"\n  候補 {len(df)} 行 → ルール報酬とNN不確かさを計算中...")
    df["_rule"] = [RR.evaluate(dict(r)) for r in pool]
    pred, unc = predict(df)
    df["_pred"] = pred
    # 能動学習のスコア: NNが迷っている行と、ルールと食い違う行を優先する
    df["_score"] = 0.6 * unc + 0.4 * np.clip(np.abs(pred - df["_rule"]) / 0.5, 0, 1)

    sel = select(df, weights, wmax, a.rows, DWELL_SHARE,
                 focus_section=a.focus_section, focus_boost=a.focus_boost)
    print(f"\n=== 抽出 {len(sel)} 行 ===")
    b = np.clip(np.round(sel["_rule"] * 10).astype(int), 0, 10)
    print("  ルール報酬（＝期待されるラベル）の分布:")
    for k in range(11):
        n = int((b == k).sum())
        if n:
            print(f"    {k/10:.1f}: {n:>5} 行  {'█'*max(1,n//20)}")
    print("\n  走行フェーズの分布:")
    for k, n in sel["phase"].value_counts().items():
        print(f"    {str(k)[:34]:<36} {n:>5} 行")
    print(f"\n  平均の不確かさスコア {sel['_score'].mean():.3f}"
          f"（候補全体 {df['_score'].mean():.3f}）")

    os.makedirs(a.out_dir, exist_ok=True)
    print("\n  区間の分布:")
    for k in (0, 1):
        n = int((sel["section"].astype(float) == k).sum())
        print(f"    区間{k}: {n:>5} 行")
    print(f"    停車中: {int((sel['is_dwelling'].astype(float) >= 0.5).sum()):>4} 行")

    by = defaultdict(list)
    for r in sel.to_dict("records"):
        key = str(r["run_id"]).split("__")[0].replace("gap_", a.out_name_prefix + "_", 1)
        by[key].append(r)
    total = 0
    for name, rows in sorted(by.items()):
        path = os.path.join(a.out_dir, f"{name}.csv")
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
        total += len(rows)
        print(f"  → {path}  {len(rows)} 行")
    print(f"\n合計 {total} 行を {a.out_dir}/ に出力しました。")
    print(f"\n次の手順:")
    print(f"  uv run python evaluate_csv_with_llm_ymulti.py \\\\\n"
          f"      --in-dir {os.path.basename(a.out_dir)} \\\\\n"
          f"      --out-dir 評価済ログ_Yamagata_gap --resume --workers 4 --verbose")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
