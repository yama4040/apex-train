"""v22_traj.py の記録 → 変種ごとの運転曲線（区間1・区間2を横に並べ、ケースを縦に）。
uv run python v22_plot.py <traj の名前> <ケース,...> <変種,...>"""
import os, sys, json, pickle
sys.path.insert(0, "/home/haru1/apex-train")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import runcurve_plot_ymulti as RCP
RCP.setup_japanese_font()
HERE = os.path.dirname(os.path.abspath(__file__))
name, cases, variants = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3].split(",")
res = pickle.load(open(os.path.join(HERE, f"traj_{name}.pkl"), "rb"))
import apex_ymulti as AX
import runcurve_plot_ymulti as R2
COL = {"v20": "#888888", "R": "#d62728", "M": "#1f77b4", "RM": "#9467bd", "RL": "#2ca02c", "R2": "#ff7f0e", "R2M": "#8c564b", "R2M2": "#e377c2",
       "M2": "#17becf", "Q": "#bcbd22", "QM2": "#e377c2", "T": "#d62728", "NA": "#1f77b4", "TNA": "#9467bd", "N": "#17becf", "A": "#2ca02c", "V": "#ff7f0e", "VKA": "#1f77b4"}
fig, axes = plt.subplots(len(cases), 2, figsize=(15, 4.6 * len(cases)), squeeze=False)
for i, ci in enumerate(cases):
    for j, sec in enumerate((0, 1)):
        ax = axes[i][j]
        for v in variants:
            rows = res.get((ci, v))
            if not rows:
                continue
            r = [x for x in rows if x["sec"] == sec and not x["dw"]]
            arr = [x for x in rows if not x["dw"]]
            lbl = v
            # 着の遅れ（区間の最後の行の時刻 − 標準）
            if r:
                t_end = r[-1]["t"]
                lbl += f"（{'白兎' if sec == 0 else '蚕桑'}着 {t_end - (180 if sec == 0 else 340):+.0f}s）"
            ax.plot([x["x"] for x in r], [x["v"] for x in r], color=COL.get(v, "k"), lw=1.8 if v != "v20" else 2.4, label=lbl,
                    ls="-" if v != "v20" else "--")
        ax.set_ylim(0, 72); ax.grid(alpha=0.3)
        ax.axhline(40, color="#d62728", lw=0.5, alpha=0.4); ax.axhline(30, color="#2ca02c", lw=0.5, alpha=0.4); ax.axhline(50, color="#999", lw=0.5, alpha=0.4)
        ax.set_title(f"test{ci} 区間{sec + 1}: {AX.TEST_CASES[ci]['desc']}", fontsize=10)
        ax.set_xlabel("位置 [km]"); ax.set_ylabel("速度 [km/h]")
        ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
out = os.path.join(HERE, f"運転曲線_{name}.png")
fig.savefig(out, dpi=95)
print(out)
