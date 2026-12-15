import json
import numpy as np
import matplotlib.pyplot as plt

r = json.load(open("results/test_multiscene_unseen.json"))
m = "rel_acc@0.1"

def get(method):
    return [
        r[f"{method} (N=4)"][m],
        r[f"{method} (N=4) same-time"][m],
        r[f"{method} (N=4) diff-time"][m],
        r[f"{method} (N=4)"][m + "_visible"],
        r[f"{method} (N=4)"][m + "_occluded"],
    ]

labels = ["all", "same time", "different time", "visible", "occluded"]
arrow = get("model_aligned")
static = get("static")

bg, text, muted = "#ffffff", "#191919", "#666666"
blue, yellow = "#257de0", "#f2a600"

fig, aXs = plt.subplots(figsize=(8, 5), dpi=200)
fig.patch.set_facecolor(bg)
aXs.set_facecolor(bg)

x = np.arange(len(labels))
w = 0.36
b1 = aXs.bar(x - w / 2 - 0.01, arrow, w, color=blue, label="ARROW (ours)")
b2 = aXs.bar(x + w / 2 + 0.01, static, w, color=bg, edgecolor=yellow, hatch="///", linewidth=1.2, label="static (oracle: given true start point)")

for rect, v in zip(b1, arrow):
    aXs.text(rect.get_x() + rect.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", color=text, fontsize=9)

aXs.set_xticks(x)
aXs.set_xticklabels(labels, color=text, fontsize=10)
aXs.set_ylim(0, 1.05)
aXs.set_ylabel("fraction within 10% relative error", color=muted, fontsize=9)
aXs.tick_params(axis="y", colors=muted, labelsize=8)
aXs.tick_params(axis="x", length=0)
aXs.grid(axis="y", color="#e5e5e5", linewidth=0.6)
aXs.set_axisbelow(True)
for s in aXs.spines.values():
    s.set_visible(False)

aXs.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, labelcolor=text, fontsize=9)
aXs.set_title("ARROW relative accuracy within @ 0.1 by different query type (num frames = 4, higher is better)", color=text, fontsize=11, loc="left")
fig.text(0.01, 0.01, "Trained on all scenes; tested on last 10% of 2 other scenes; 6,400 queries per; used median scale alignment.", color=muted, fontsize=7)

plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig("results/arrow_vs_static.png", facecolor=bg)
print("saved results/arrow_vs_static.png")
