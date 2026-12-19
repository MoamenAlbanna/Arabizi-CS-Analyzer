"""Figure for the robustness study (results/robustness.json -> results/figures/robustness_switch_rate.png)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
from src import plotstyle as PS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(os.path.join(ROOT, "results", "robustness.json")))
ORDER = ["Model 1 (scratch)", "Model 2 (XLM-R)", "Model 3 (XLM-R multitask)", "CRF baseline"]
COLOR = dict(zip(ORDER, PS.SERIES[:4]))
PS.apply()
fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True)
axes[0, 0].sharey(axes[1, 0]); axes[0, 1].sharey(axes[1, 1])
panels = [("arabizi", "acc", "Arabizi switches: all tokens"),
          ("arabizi", "acc_swapped", "Arabizi switches: only the switched words"),
          ("arabic", "acc", "Arabic-script switches: all tokens"),
          ("arabic", "acc_swapped", "Arabic-script switches: only the switched words")]
for ax, (script, key, title) in zip(axes.flat, panels):
    xs = [100 * R["achieved"][f"{script}|{r}"]["share_of_all_tokens"] for r in R["rates"]]
    for name in ORDER:
        m = R["models"][name]
        ys = [m[f"{script}|{r}"][key] for r in R["rates"]]
        pts = [(x, 100 * y) for x, y in zip(xs, ys) if y is not None]
        ax.plot(*zip(*pts), marker="o", ms=5, lw=2, color=COLOR[name], label=name)
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_ylabel("token accuracy (%)")
for ax in axes[1]:
    ax.set_xlabel("switched words, % of all tokens")
axes[0, 0].legend(loc="lower left", fontsize=9)
fig.tight_layout()
out = os.path.join(ROOT, "results", "figures", "robustness_switch_rate.png")
fig.savefig(out, bbox_inches="tight")
print(out)

# a two-panel version for the slide deck (fills the left 2/3 of a 16:9 slide)
plt.rcParams.update({"xtick.labelsize": 13, "ytick.labelsize": 13})
fig, axes = plt.subplots(1, 2, figsize=(11, 6.4))
for ax, (script, key, title) in zip(axes, [panels[0], panels[3]]):
    xs = [100 * R["achieved"][f"{script}|{r}"]["share_of_all_tokens"] for r in R["rates"]]
    for name in ORDER:
        ys = [R["models"][name][f"{script}|{r}"][key] for r in R["rates"]]
        pts = [(x, 100 * y) for x, y in zip(xs, ys) if y is not None]
        ax.plot(*zip(*pts), marker="o", ms=6, lw=2.6, color=COLOR[name], label=name)
    ax.set_title(title.replace(": ", ":\n"), fontsize=16, loc="left")
    ax.set_xlabel("switched words, % of all tokens", fontsize=13)
axes[0].set_ylabel("accuracy (%)", fontsize=13)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=13, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(os.path.join(ROOT, "results", "figures", "robustness_slide.png"), bbox_inches="tight", dpi=150)
