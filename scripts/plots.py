"""Evidence figures. Every number is read from aggregates.json."""
import json, sys
import numpy as np
from scipy.stats import chi2
from style import *
H = Path(__file__).resolve().parent; data = lambda n: H / n if (H / n).exists() else H.parent / "results" / n; D = json.loads(data("aggregates.json").read_text())
main_out = [sys.argv[1]] if len(sys.argv) > 1 else [str(H)]; supp_out = [sys.argv[2]] if len(sys.argv) > 2 else main_out; SVG = H / "svg"
RH = ["0", "2", "3", "4", "6", "8"]; sg = np.array([float(r) for r in RH]) * .1; XL = "Noise standard deviation σ (m)"; M = "\u2212"
fmt = lambda v, n=0: (M if v < 0 else "") + f"{abs(v):.{n}f}"
def ticks(ax, x=None, y=None, nx=0, ny=0):
    if x is not None: ax.set_xticks(x); ax.set_xticklabels([fmt(v, nx) for v in x])
    if y is not None: ax.set_yticks(y); ax.set_yticklabels([fmt(v, ny) for v in y])

def fig_gate():
    f = figure(DOUBLE, 176); y0, hh = 47, 98
    a = axes(f, 38, y0, 122, hh); tau = 0.08045527516891167; s = np.linspace(.08, .82, 300)
    for d, ls, c in ((4, (0, (1, 1.2)), "grey"), (16, (0, (4, 1.5)), "grey"), (64, "-", "black")): a.plot(s, chi2.sf(d * tau / s**2, d), ls=ls, c=C[c], lw=1.1, label=f"Bound, D = {d}")
    a.plot(sg, [D["trigger"][r] for r in RH], "o", mfc="white", mec=C["red"], mew=1.2, label="Recorded", zorder=5, clip_on=False)
    a.axvline(tau**.5, c=C["blue"], lw=.8, ls=(0, (5, 2))); a.text(tau**.5 - .015, 1.0, "0.284 m", ha="right", va="top", color=C["blue"])
    a.set(xlim=(-.02, .84), ylim=(0, 1.02), xlabel=XL, ylabel="Gate-open fraction"); ticks(a, [0, .2, .4, .6, .8], [0, .25, .5, .75, 1], 1, 2); legend(a, ncol=2); panel(a, "(a)", -27)
    N = D["noise"]; b = axes(f, 208, y0, 122, hh); c = axes(f, 384, y0, 122, hh); h = []
    h += b.plot(sg, [N[r]["gate_disabled"]["minFDE1"] for r in RH], "s", ls=(0, (4, 1.5)), c=C["red"], mfc="white", mew=1, label="Gate disabled", clip_on=False)
    h += b.plot(sg, [N[r]["gated_backbone"]["minFDE1"] for r in RH], "o-", c=C["blue"], mfc="white", mew=1, label="Gated backbone (control)", clip_on=False)
    b.set(xlabel=XL, ylabel="minFDE1 (m)", xlim=(-.02, .84), ylim=(6, 9.5)); ticks(b, [0, .2, .4, .6, .8], [6, 7, 8, 9], 1); panel(b, "(b)", -27)
    c.axhline(0, c=C["blue"], lw=1.0)
    diff = lambda k, ref: [100 * (N[r][k]["minADE5"] - N[r][ref]["minADE5"]) for r in RH]
    h += c.plot(sg, diff("full", "gated_backbone"), "^", ls=(0, (6, 1.5)), c=C["green"], mfc="white", mew=1, label="Full system", clip_on=False)
    h += c.plot(sg, diff("full_zero_thresholds", "gated_backbone_main_run"), "D", ls=(0, (1, 1.2)), c=C["purple"], mfc="white", mew=1, ms=3.8, label="Full, thresholds zeroed", clip_on=False)
    c.set(xlabel=XL, ylabel="minADE5 difference (cm)", xlim=(-.02, .84), ylim=(-6, 4)); ticks(c, [0, .2, .4, .6, .8], [-6, -4, -2, 0, 2, 4], 1); panel(c, "(c)", -27)
    f.legend(handles=[h[0], h[2], h[1], h[3]], loc="lower center", bbox_to_anchor=(357 / DOUBLE, (y0 + hh + 1) / 176), ncol=2, frameon=False, handlelength=2.4, columnspacing=1.6, handletextpad=.5, borderaxespad=.15, labelspacing=.25)
    save(f, "fig3_gate", main_out, SVG)

def fig_attr():
    f = figure(DOUBLE, 172); y0, hh = 47, 94; ms = ("minADE5", "minADE1", "minFDE1"); P = D["paired"]
    for L, w, key, sc, lab, xl, tk, col, mk, pn in ((46, 92, "rho6_gated_backbone_vs_gate_disabled", 1, "Gated " + M + " disabled (m)", (-1.12, .06), [-1, -.5, 0], "blue", "o", "(a)"), (162, 92, "rho6_full_vs_gated_backbone", 100, "Full " + M + " gated (cm)", (-3, 13), [0, 5, 10], "red", "^", "(b)")):
        a = axes(f, L, y0, w, hh); a.axvline(0, c=C["black"], lw=.7)
        for i, m in enumerate(ms): v = P[key][m]; a.plot(np.array(v["ci"]) * sc, [-i, -i], c=C[col], lw=1.2); a.plot(v["delta"] * sc, -i, mk, c=C[col], mfc="white", mew=1.1, ms=4.6)
        a.set(ylim=(-2.5, .5), xlim=xl, xlabel=lab, yticks=[0, -1, -2]); a.set_yticklabels(ms if pn == "(a)" else ["", "", ""]); a.tick_params(axis="y", length=0); ticks(a, tk, None, 1 if sc == 1 else 0); panel(a, pn, -28)
    R = ["0", "2", "4", "6", "8"]; x = np.arange(5); N = D["nll"]
    b = axes(f, 294, y0, 88, hh); m1 = [N[r]["gated_backbone_constant_nll"] - N[r]["full_constant_nll"] for r in R]; m2 = [N[r]["full_constant_nll"] - N[r]["full_scaled_nll"] for r in R]
    b.bar(x, m1, .62, fc="#b9d3ea", ec=C["blue"], lw=.8, label="Modes, weights"); b.bar(x, m2, .62, bottom=m1, fc="white", ec=C["red"], hatch="////", lw=.8, label="Covariance")
    b.set(ylabel="NLL reduction (nats)", ylim=(0, .3), xlabel="σ (m)"); b.set_xticks(x); b.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"]); ticks(b, None, [0, .1, .2, .3], 0, 1); legend(b, ncol=1); panel(b, "(c)", -28)
    c = axes(f, 420, y0, 88, hh); c.plot(x, [100 * N[r]["gated_backbone_constant_cov90_top1"] for r in R], "o-", c=C["blue"], mfc="white", label="Gated, constant"); c.plot(x, [100 * N[r]["full_scaled_cov90_top1"] for r in R], "^--", c=C["red"], mfc="white", label="Full, scaled")
    c.axhline(90, c=C["black"], lw=.8, ls=(0, (5, 2))); c.text(4.2, 90.6, "Nominal", ha="right", va="bottom"); c.set(xlabel="σ (m)", ylabel="Top-1 coverage (%)", ylim=(70, 95), xlim=(-.25, 4.25))
    c.set_xticks(x); c.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"]); ticks(c, None, [70, 80, 90]); legend(c, ncol=1); panel(c, "(d)", -28); save(f, "fig4_attribution", main_out, SVG)

def fig_ngsim():
    f = figure(SINGLE, 164); t = np.arange(1, 6); sw = {"mixed": [.34, .80, 1.23, 1.98, 2.75], "i80_to_us101": [.36, .92, 1.40, 2.24, 3.21], "us101_to_i80": [.35, .93, 1.37, 2.21, 3.18]}
    a = axes(f, 38, 32, 207, 112); a.axhline(0, c=C["black"], lw=.8)
    for k, (r, lab, c, mk) in enumerate((("mixed", "Mixed", "black", "o"), ("i80_to_us101", "I-80 to US-101", "blue", "s"), ("us101_to_i80", "US-101 to I-80", "red", "^"))):
        v = D["ngsim"][r]; y = np.array(v["rmse"]) - sw[r]; ci = np.array([v["ci"][f"{h}s"] for h in t]) - np.array(sw[r])[:, None]
        a.errorbar(t + (k - 1) * .13, y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt=mk, c=C[c], mfc="white", mew=1.1, ms=4.3, elinewidth=1, capsize=2, label=lab)
    a.set(xlabel="Prediction horizon (s)", ylabel="RMSE difference (m)", xlim=(.6, 5.4), ylim=(-.3, .5)); ticks(a, t, [-.2, 0, .2, .4], 0, 1); legend(a, ncol=3, handletextpad=.15, columnspacing=.8); save(f, "fig6_ngsim", main_out, SVG)

def fig_scene():
    f = figure(SINGLE, 160); a = axes(f, 88, 32, 156, 106); W = D["scene_weighting"]; y = 0; yl = []; h = {}
    for k, nm in (("420_minus_300_clean", f"420 {M} 300"), ("700_minus_500_clean", f"700 {M} 500")):
        for m in ("minADE5", "minADE1", "minFDE1"):
            v = W[k][m]
            for o, mean, ci, c, mk, lab in ((.16, v["window_weighted"], v["window_ci95"], "blue", "o", "Window weights"), (-.16, v["equal_scene"], v["equal_scene_ci95"], "red", "s", "Equal scene weights")):
                a.plot(ci, [y + o] * 2, c=C[c], lw=1.1); h[lab], = a.plot(mean, y + o, mk, c=C[c], mfc="white", mew=1.1, ms=4.2, label=lab)
            yl.append(f"{nm}, {m}"); y -= 1
    a.axvline(0, c=C["black"], lw=.7); a.set(yticks=range(0, -6, -1), ylim=(-5.6, .6), xlabel="Paired difference (m)"); a.set_yticklabels(yl); a.tick_params(axis="y", length=0); ticks(a, [-.2, 0, .2], None, 1); legend(a, handles=list(h.values()), ncol=2, handletextpad=.2, columnspacing=.9, bbox_to_anchor=(.42, 1.0)); save(f, "figS1_scene_weight", supp_out, SVG)
if __name__ == "__main__": fig_gate(); fig_attr(); fig_ngsim(); fig_scene(); print("plots done", FONT)
