import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
data = json.loads((root/"results/h200-capacity.json").read_text())
points = data["points"]
assert data["stage"]=="COMPLETED"
assert len({(p["budget"],p["rate"],p["phase"],p["seed"]) for p in points})==len(points)

fig, axes = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
for budget,color in [(512,"#206497"),(2048,"#af4228")]:
    runs=[p for p in points if p["budget"]==budget]
    sweep=sorted((p for p in runs if p["phase"]!="confirm"),key=lambda p:p["rate"])
    label=f"{budget:,} tokens"
    for ax,key in zip(axes,("goodput","lag99")):
        ax.plot([p["rate"] for p in sweep],[p[key]*(1000 if key=="lag99" else 1) for p in sweep],label=label,color=color,marker="o")
    repeats=[p for p in runs if p["phase"]=="confirm"]
    for ax,key in zip(axes,("goodput","lag99")):
        ax.scatter([p["rate"] for p in repeats],[p[key]*(1000 if key=="lag99" else 1) for p in repeats],marker="x",c=color,s=22,alpha=.72)
    for rate in sorted({p["rate"] for p in repeats}):
        matched=[p for p in repeats if p["rate"]==rate]
        assert len(matched)==5
        print(budget,rate,"passing",sum(p["good"]>=.95*p["n"] and p["lag99"]<.05 for p in matched),
              "slo_pct",round(100*median(p["good"]/p["n"] for p in matched),1),
              "lag99_ms",round(1000*median(p["lag99"] for p in matched),1),
              "ttft95_ms",round(1000*median(p["ttft95"] for p in matched),1),
              "tokens/s",round(median(p["tokens_s"] for p in matched),1))
for ax in axes:
    ax.set_xlabel("Offered requests per second")
    ax.grid(alpha=.22)
    ax.spines[["right","top"]].set_visible(False)
axes[0].set_ylabel("Requests per second meeting both objectives")
axes[1].set_ylabel("Client dispatch delay, p99 (ms)")
axes[1].axhline(50,color="gray",ls="--",lw=1,label="Driver validity limit")
axes[0].legend(frameon=False)
axes[1].legend(frameon=False)
fig.suptitle("H200 serving capacity · sweep and confirmation runs",fontsize=15)
fig.savefig(root/"results/h200-capacity.png",dpi=145)
