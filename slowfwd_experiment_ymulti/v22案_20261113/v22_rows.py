"""学習データ置き場の行で、v22 の案の変種にすると規則（ルール報酬）の値が 0.15 以上動く行・モードが変わる行を数える（見積もり・本体は変えない）。
LLM で評価し直す行数の目安（今までの世代と同じ数え方）。帯の列は、T では上端を 40 で抑え、N では帯でなかった行だけ消してその行の見込みで決める。
uv run python v22_rows.py"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v22_sim as V
import numpy as np, pandas as pd
from multiprocessing import Pool
RR, SF, RF, CFG = V.RR, V.SF, V.RF, V.CFG
VARIANTS = ["K", "KA"]


def prep(raw, v):
    raw = dict(raw)
    if "N" in v or "K" in v:
        raw["fc_ver"] = 0.0                       # 見込みを計算し直す（N の見込み）
        on = raw.get("fc_band_on")
        try:
            on = float(on)
        except (TypeError, ValueError):
            on = None
        if not (on is not None and on == on and on >= 0.5):
            for k in SF.BAND_KEYS:
                raw[k] = None
            raw["fc_band_ver"] = None
        else:
            raw["fc_band_ver"] = float(SF.FC_VER)
    if "T" in v:
        try:
            on = float(raw.get("fc_band_on"))
        except (TypeError, ValueError):
            on = None
        if on is not None and on == on and on >= 0.5:
            top = min(float(raw.get("fc_band_top") or 50.0), 40.0)
            raw["fc_band_top"], raw["fc_band_low"] = top, SF._band_low(top)
    return raw


def job(rows):
    out = []
    for raw in rows:
        V.apply_variant("v20")
        base = dict(raw)
        try:
            b = float(RR.evaluate(dict(base)))
            bm = RF.decide_mode(dict(base))
        except Exception:
            continue
        rec = {"_i": raw["_i"], "v20": b, "mode_v20": bm}
        for v in VARIANTS:
            V.apply_variant(v)
            try:
                r = prep(raw, v)
                rec[v] = float(RR.evaluate(dict(r)))
                rec["mode_" + v] = RF.decide_mode(dict(prep(raw, v)))
            except Exception:
                rec[v] = np.nan
                rec["mode_" + v] = ""
        out.append(rec)
    V.apply_variant("v20")
    return out


def main():
    files = [p for p in glob.glob("train_reward_csv_direct_Yamagata/*.csv")]
    dfs = []
    for p in files:
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        d["_file"] = os.path.basename(p)
        dfs.append(d)
    d = pd.concat(dfs, ignore_index=True)
    d["_i"] = np.arange(len(d))
    run = d[(pd.to_numeric(d.is_dwelling, errors="coerce").fillna(0) < 0.5)]
    run = run[run.forward_info.astype(str).str.contains("前方")]
    print("学習データ", len(d), "行・うち走行中で先行がいる行", len(run))
    recs = run.to_dict("records")
    for r in recs:
        for k, v in list(r.items()):
            if isinstance(v, float) and v != v:
                r[k] = None
    chunks = [recs[i:i + 200] for i in range(0, len(recs), 200)]
    with Pool(14) as pool:
        res = [x for part in pool.map(job, chunks, chunksize=1) for x in part]
    t = pd.DataFrame(res)
    t = t.merge(d[["_i", "_file", "phase", "mode", "current_speed", "reward", "current_notch"]], on="_i", how="left")
    t.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "学習データの行_v22案_" + "_".join(VARIANTS) + ".csv"), index=False, encoding="utf-8-sig")
    for v in VARIANTS:
        dv = (t[v] - t["v20"]).abs()
        ch = (dv >= 0.15) | (t["mode_" + v] != t["mode_v20"])
        print(f"{v:4s}: 値が0.15以上動く {int((dv >= 0.15).sum()):5d} 行・モードが変わる {int((t['mode_' + v] != t['mode_v20']).sum()):5d} 行・どちらか {int(ch.sum()):5d} 行")


if __name__ == "__main__":
    main()
