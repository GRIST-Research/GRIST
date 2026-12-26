"""Generate every LaTeX table from aggregates.json and published.json, then fill the two templates."""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; data = lambda n: H / n if (H / n).exists() else H.parent / "results" / n
D = json.loads(data("aggregates.json").read_text()); P = json.loads(data("published.json").read_text())
M3 = ("minADE5", "minADE1", "minFDE1"); HD = r"minADE$_5$ & minADE$_1$ & minFDE$_1$"
f3 = lambda v: f"{v:.3f}"; row = lambda *c: " & ".join(c) + r" \\"
def pv(p): return r"$\le$0.00001" if p < 1.01e-5 else (f"{p:.5f}" if p < 1e-3 else f"{p:.3f}")
def ps(p): return r"$\le$0.0001" if p < 1e-4 else (f"{p:.4f}" if p < 1e-3 else f"{p:.3f}")
def sg(v, n=3): return ("$-$" if v < 0 else "$+$") + f"{abs(v):.{n}f}"
def bold(col):
    b = min(float(x) for x in col if x); return [("--" if not x else (rf"\textbf{{{x}}}" if float(x) == b else x)) for x in col]
def tab(cap, lab, spec, body, wide=False, note="", sep=None, size=r"\footnotesize"):
    e = "table*" if wide else "table"
    return "\n".join([rf"\begin{{{e}}}[!t]", r"\centering", rf"\caption{{{cap}}}", rf"\label{{{lab}}}", size] + ([rf"\setlength{{\tabcolsep}}{{{sep}pt}}"] if sep else []) + [rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule"] + body + [r"\bottomrule", r"\end{tabular}"]
        + ([rf"\\[3pt]\parbox{{{r'0.97' + chr(92) + 'textwidth' if wide else r'0.98' + chr(92) + 'columnwidth'}}}{{\footnotesize {note}}}"] if note else []) + [rf"\end{{{e}}}"])
T = {}
# ---------------------------------------------------------------- main
T["protocol"] = tab("Data and Protocol", "tab:protocol", "llllll", [
 row("Setting", "Training data (represented)", "Selection data", "Test data", "Unit of inference", "Runs"), r"\midrule",
 row("nuScenes, 500 scenes", "475 scenes; 37,972 windows", "1,944 held-out windows", "9,041 windows", "138 scenes", "3, shared"),
 row("nuScenes, 700 scenes", "660 scenes; 46,532 windows", "None; fixed 2,500 steps", "9,041 windows", "138 scenes", "3, shared"),
 row("nuScenes, 60\\%", "285 or 396 scenes, scratch", "As above, by protocol", "9,041 windows", "138 scenes", "3"), r"\midrule",
 row("NGSIM, mixed", "5,498,355 windows", "159,790 windows, other vehicles", "1,413,356 windows", "1,925 vehicles", "1"),
 row("NGSIM, I-80 to US-101", "2,951,709 windows, I-80", "75,638 windows, \\emph{US-101}", "698,968 windows", "1,097 vehicles", "1"),
 row("NGSIM, US-101 to I-80", "2,546,646 windows, US-101", "97,593 windows, \\emph{I-80}", "714,388 windows", "828 vehicles", "1")],
 True, "Represented scenes contain at least one valid target. nuScenes training windows include additional time crops. The target-highway selection data in the last two rows are why the transfer results are not zero-shot.", 5)
pm = D["params"]
T["net"] = tab("Network Sizes and Training", "tab:net", "lcccc", [row("", "Backbone", "Scene denoiser", "Adapters", "GRIST-H"), r"\midrule",
 row("Width, heads", "192, 8", "192, 8", "192, 8", "192, 8"), row("Encoder layers", "3", "4", "--", "4"), row("Output structure", "8 branches of 8 proposals", "Histories, obstacles, ego shift", "5 modes, weights", "5 decoders of 8 modes"),
 row("Refinement steps", "2", "--", "Attention at 2.5 and 6 s", "1"), row("Parameters (M)", f"{pm['base_d192']/1e6:.1f}", f"{pm['denoiser']/1e6:.1f}", f"{pm['cone_adapters']/1e6:.1f}", f"{D['ngsim']['mixed']['params']/1e6:.1f}"), r"\midrule",
 row("Training steps (selected)", "8,000 (8,000)", "12,000 (best ego position)", "4,500 (3,500)", "22,000 (16,000)"), row("Batch size", "64", "64", "64", "384"), row("Peak learning rate", r"$4.6\times10^{-4}$", r"$4.5\times10^{-4}$", r"$2.2\times10^{-4}$", r"$8.5\times10^{-4}$"), row("Weight decay", "0.042", "0.03", "0.03", "0.015"), row("Weight averaging", "0.995", "0.996", "0.994", "0.996"), row("Noisy samples", "72\\%", "All$^{a}$", "98\\%$^{a}$", "None")],
 True, "All blocks use pre-normalization and gated feed-forward layers of hidden width 480. GRIST-H refers to the mixed-highway run. $^{a}$Default settings of the training scripts; the logs confirm the learning rates and step counts.", 6)
N = D["noise"]; V = (("Gate disabled", "gate_disabled", "3090"), ("Gated backbone", "gated_backbone", "3090"), ("Full system", "full", "3090"), None, ("Gated backbone", "gated_backbone_main_run", "4090"), ("Full system", "full_main_run", "4090"), ("Full, thresholds zeroed", "full_zero_thresholds", "4090"), ("Denoiser without adapters", "full_denoiser_only", "4090"))
b = [r"\multirow{2}{*}{Variant} & \multirow{2}{*}{Run} & \multicolumn{3}{c}{Clean} & \multicolumn{3}{c}{$\sigma=0.2$ m} & \multicolumn{3}{c}{$\sigma=0.6$ m} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}", " & & " + " & ".join([HD] * 3) + r" \\", r"\midrule"]
for g in ((0, 1, 2), (4, 5, 6, 7)):
    cols = {(r, m): bold([f3(N[r][V[i][1]][m]) for i in g]) for r in "026" for m in M3}
    for j, i in enumerate(g): b.append(row(V[i][0], V[i][2], *[cols[r, m][j] for r in "026" for m in M3]))
    if g[0] == 0: b.append(r"\midrule")
T["noise"] = tab("Effect of Noise on nuScenes Variants That Share One Trained Backbone (m, Lower Is Better)", "tab:noise", "ll" + "c" * 9, b, True, "All 9,041 validation windows, four-view inference, first 500-scene run. ``Run'' gives the GPU (RTX 3090 or 4090) of the evaluation; the two blocks repeat the shared variants and differ by at most 0.003~m. Zeroed thresholds keep the variance offsets $q_0$, $q_{\\mathrm l}$, and $q_3$. Bold marks the lowest value in each block.", 4.2)
C = D["cohorts"]; ms = lambda c, r, m: f"{C[c][r][m]['mean']:.3f} $\\pm$ {C[c][r][m]['sd_ddof1']:.3f}"
R = P["nuscenes"]; 
own_m = [[n] + [f3(C[c]["clean"][m]["mean"]) for m in M3] for n, c in (("GRIST-U, 500", "500_100p"), ("GRIST-U, 700", "700_100p"))]
sd = lambda c: ", ".join(f3(C[c]["clean"][m]["sd_ddof1"]) for m in M3)
B = lambda x, k: x or "--"
T["nus"] = tab("Clean Prediction on nuScenes (m, Lower Is Better)", "tab:nus", "llcccc", [row("Method", "Venue", "Split", *HD.split(" & ")), r"\midrule"] + [row(f"{x[0]}~\\cite{{{x[1]}}}", x[2], x[7], *[B(x[3 + k], k) for k in range(3)]) for x in R] + [r"\midrule"] + [row(r[0], "Measured", "V", *r[1:]) for r in own_m], False,
 "Split: V, the 9,041-window validation split; T, named test split without a stated size; --, not stated. Published values come from the cited papers or, for older methods, from the tables of~\\cite{park2023frm,zhang2024demo,wang2026swift}. Rows differ in training data, inputs, and test-time averaging and are not ranked. Measured rows are means of three runs; standard deviations are " + sd("500_100p") + " (500 scenes) and " + sd("700_100p") + " (700 scenes).", 2.2)
G = D["ngsim"]; b = [row("Method", "1 s", "2 s", "3 s", "4 s", "5 s")]
for k, nm in (("mixed", "Mixed highways"), ("i80_to_us101", "I-80 to US-101"), ("us101_to_i80", "US-101 to I-80")):
    own_ = [f"{v:.2f}" for v in G[k]["rmse"]]; cols = [bold([x[2 + h] for x in P["ngsim"][k]] + [own_[h]]) for h in range(5)]
    b += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{{nm}}} \\"] + [row(f"\\quad {x[0]}~\\cite{{{x[1]}}}", *[cols[h][i] for h in range(5)]) for i, x in enumerate(P["ngsim"][k])] + [row("\\quad GRIST-H", *[cols[h][-1] for h in range(5)])]
    ci = G[k]["ci"]["5s"]; b.append(rf"\multicolumn{{6}}{{r@{{}}}}{{5 s: {G[k]['rmse'][4]:.3f}, 95\% interval {ci[0]:.3f} to {ci[1]:.3f}}} \\")
T["ngsim"] = tab("Prediction on NGSIM: Root Mean Squared Distance (m, Lower Is Better)", "tab:ngsim", "lccccc", b, False, "Published rows are quoted from Tables III, VI, and VII of~\\cite{wang2026swift}. Bold compares values rounded to two decimals and does not indicate significance. Transfer checkpoints of GRIST-H were selected on target-highway vehicles.", 4.6)
I = D["input_removal"]; X = D["ngsim_block"]["rows"]; q = lambda d: (f3(d["minADE5"]), f3(d["minFDE1"]))
T["sens"] = tab("Sensitivity of Trained Networks to Inputs Set to Zero", "tab:sens", "lcccc", [r"\multirow{2}{*}{GRIST-U, full system} & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{$\sigma=0.6$ m} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}", r" & minADE$_5$ & minFDE$_1$ & minADE$_5$ & minFDE$_1$ \\", r"\midrule",
 row("Reference, four views", *q(D["four_view_main_run"]["clean"]), *q(D["four_view_main_run"]["rho6"])), row("Two views", *q(D["two_view"]["clean"]), *q(D["two_view"]["rho6"])), row("No map elements$^{a}$", *q(I["clean_map_input_zeroed"]), *q(I["rho6_map_input_zeroed"])), row("No agents or obstacles", *q(I["clean_agent_input_zeroed"]), *q(I["rho6_agent_input_zeroed"])), r"\midrule",
 r"GRIST-H, 574 vehicles & 1 s & 3 s & 4 s & 5 s \\", r"\midrule"] + [row(n, *[f"{X[k]['rmse'][h]:.3f}" for h in (0, 2, 3, 4)]) for n, k in (("Reference, two views", "full_2v_ref_block"), ("One view", "1view"), ("No seam field", "wo_camera_seam"), ("No lane-speed grid", "wo_eulerian_macro"), ("No neighbors", "wo_platoon_nbrs"), ("No car-following anchor", "no_anchor_from_car_following"), ("No speed-field anchor", "no_anchor_from_speed_field"))],
 False, "Errors in m. Inputs were zeroed at test time without retraining. $^{a}$Crosswalks, stop lines, and boundaries; lane segments are kept.", 4)
L = D["latency"]; Lh = D["ngsim_latency"]; t = lambda d, k: (f"{d[k]['cuda_median_ms']:.0f}", f"{d[k]['cuda_p95_ms']:.0f}", f"{d[k]['per_sample_cuda_ms']:.1f}")
T["time"] = tab("Inference Time on One RTX 3090", "tab:time", "llcccc", [row("System", "Input", "Batch / views", "Median", "95th pct.", "Per scene"), r"\midrule",
 row("GRIST-U", "clean", "1 / 2$^{a}$", *t(L["full_v62_clean"], "B1_v1")), row("", "clean", "1 / 4", *t(L["full_v62_clean"], "B1_v4")), row("", "clean", "32 / 2$^{a}$", *t(L["full_v62_clean"], "B32_v1")), row("", "clean", "32 / 4", *t(L["full_v62_clean"], "B32_v4")), row("", "0.6 m", "1 / 2$^{a}$", *t(L["full_v62_rho6"], "B1_v1")), row("", "0.6 m", "1 / 4", *t(L["full_v62_rho6"], "B1_v4")), row("", "0.6 m", "32 / 4", *t(L["full_v62_rho6"], "B32_v4")), r"\midrule",
 row("GRIST-H", "clean", "1 / 1", *t(Lh, "B1_v1")), row("", "clean", "1 / 2", *t(Lh, "B1_v2")), row("", "clean", "64 / 2", *t(Lh, "B64_v2"))], False, "Milliseconds over 200 passes after 30 warm-up passes, network only. Every pass repeats the first window or batch of the split, so scene variation is not covered. The timer did not record the gate state. GRIST-H was timed without its smoother. $^{a}$The code labels this setting ``one view'' but always adds the mirror image.", 4)
# ---------------------------------------------------------------- supplement
RL = {"0": "0", "2": "0.2", "3": "0.3", "4": "0.4", "6": "0.6", "8": "0.8"}
b = [r"\multirow{2}{*}{$\sigma$ (m)} & \multicolumn{3}{c}{Gate disabled$^{a}$} & \multicolumn{3}{c}{Gated backbone$^{a}$} & \multicolumn{3}{c}{Full system$^{a}$} & \multicolumn{3}{c}{Full, thresholds zeroed$^{b}$} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}", " & " + " & ".join([r"ADE$_5$ & ADE$_1$ & FDE$_1$"] * 4) + r" \\", r"\midrule"]
b += [row(RL[r], *[f3(N[r][k][m]) for k in ("gate_disabled", "gated_backbone", "full", "full_zero_thresholds") for m in M3]) for r in RL]
T["s_noise"] = tab("nuScenes Errors at Every Tested Noise Level (m)", "tab:snoise", "l" + "c" * 12, b, True, "ADE and FDE are the minimum over the number of modes in the subscript. $^{a}$Evaluated on an RTX 3090. $^{b}$Evaluated on an RTX 4090, where the gated backbone gives minADE$_5$ of " + ", ".join(f3(N[r]["gated_backbone_main_run"]["minADE5"]) for r in RL) + "~m from top to bottom.", 3.6)
Q = D["nll"]; A = D["paired"]
T["s_nll"] = tab("Endpoint Likelihood and Coverage on nuScenes", "tab:snll", "lccccccc", [r"\multirow{2}{*}{$\sigma$ (m)} & \multicolumn{3}{c}{Mean NLL (nats)} & \multicolumn{2}{c}{Top-1 coverage (\%)} & \multicolumn{2}{c}{Any-of-five coverage (\%)} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}", r" & Gated, constant & Full, constant & Full, scaled & Gated, constant & Full, scaled & Gated, constant & Full, scaled \\", r"\midrule"]
 + [row(RL[r], *[f3(Q[r][k]) for k in ("gated_backbone_constant_nll", "full_constant_nll", "full_scaled_nll")], *[f"{100 * Q[r][k]:.1f}" for k in ("gated_backbone_constant_cov90_top1", "full_scaled_cov90_top1", "gated_backbone_constant_cov90_best5", "full_scaled_cov90_best5")]) for r in ("0", "2", "4", "6", "8")], True, "Nominal coverage is 90\\%. Any-of-five coverage counts a window as covered if any of the five ellipses contains the endpoint. It is high by construction and is not evidence of calibration.", 5)
b = [row("Cohort and noise", "Run", *HD.split(" & ")), r"\midrule"]
for c, nm in (("500_100p", "500 scenes"), ("700_100p", "700 scenes"), ("500_60p", "300 scenes$^{a}$"), ("700_60p", "420 scenes$^{a}$")):
    for r, rn in (("clean", "clean"), ("rho6", "0.6 m")):
        if not C[c][r]: continue
        for i in range(3): b.append(row(f"{nm}, {rn}" if i == 0 else "", str(i + 1), *[f3(C[c][r][m]["per_seed"][i]) for m in M3]))
        b.append(row("", "Mean", *[ms(c, r, m) for m in M3])); b.append(r"\midrule")
T["s_runs"] = tab("Individual Training Runs on nuScenes (m)", "tab:sruns", "llccc", b[:-1], False, "Run 1 of the 500-scene cohort is the original model. Runs 2 and 3 and all 700-scene runs continue from it. $^{a}$Smaller backbone trained from scratch, without the learned stage; not evaluated under noise.", 2.8)
W = D["scene_weighting"]; b = [r"\multirow{2}{*}{Contrast} & \multirow{2}{*}{Metric} & \multicolumn{2}{c}{Window weights} & \multicolumn{2}{c}{Equal scene weights} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}", r" & & Difference & $p$ & Difference & $p$ \\", r"\midrule"]
for k, nm in (("420_minus_300_clean", "420 $-$ 300, clean"), ("700_minus_500_clean", "700 $-$ 500, clean"), ("700_minus_500_rho6", "700 $-$ 500, 0.6 m")):
    for i, m in enumerate(M3): v = W[k][m]; b.append(row(nm if i == 0 else "", HD.split(" & ")[i], sg(v["window_weighted"], 4), ps(v["window_p"]), sg(v["equal_scene"], 4), ps(v["equal_scene_p"])))
T["s_weight"] = tab("Sensitivity to Scene Weighting (m)", "tab:sweight", "llcccc", b, False, "Run-averaged errors, 138 scenes, 100,000 sign flips. The 420 and 300 cohorts use the smaller backbone.", 3.6)
b = [row("Group", "Windows", "1 s", "2 s", "3 s", "4 s", "5 s"), r"\midrule"]
SN = {"sess0": "I-80, recording 1", "sess1": "I-80, recording 2", "sess2": "I-80, recording 3", "sess3": "US-101, recording 1", "sess4": "US-101, recording 2", "sess5": "US-101, recording 3"}; SP = {"congested_lt8": "Below 8 m/s", "synchronized_8_16": "8 to below 16 m/s", "freeflow_ge16": "At least 16 m/s"}
b += [row(SN[k], f"{v['n']:,}", *map(f3, v["vec_rmse"])) for k, v in G["mixed"]["session"].items()] + [r"\midrule"] + [row(SP[k], f"{v['n']:,}", *map(f3, v["vec_rmse"])) for k, v in G["mixed"]["speed"].items()] + [r"\midrule", row("All, vector distance", f"{G['mixed']['n']:,}", *map(f3, G["mixed"]["rmse"])), row("All, per axis", "", *map(f3, G["mixed"]["axis"])), row("All, mean distance", "", *map(f3, G["mixed"]["euclid"]))]
T["s_session"] = tab("GRIST-H on Mixed Highways by Recording, Speed, and Metric Convention (m)", "tab:ssession", "lcccccc", b, True, "Groups by speed use the ego speed over the last 0.5~s. They are not traffic phases.", 7)
PR = D["ngsim_block"]["paired"]; b = [row("Variant", "1 s", "2 s", "3 s", "4 s", "5 s", "$p$ (5 s)"), r"\midrule"]
for n, k in [("Reference, two views", "full_2v_ref_block"), ("One view", "1view"), ("No car-following anchor", "no_anchor_from_car_following"), ("No speed-field anchor", "no_anchor_from_speed_field"), ("No seam field", "wo_camera_seam"), ("No lane-speed grid", "wo_eulerian_macro"), ("No neighbors", "wo_platoon_nbrs"), ("Smoother enabled, clean", "clean_blind_filter_check"), ("0.3 m noise, no smoother", "noise_rho3_wo_filter"), ("0.3 m noise, gated smoother", "noise_rho3"), ("0.6 m noise, no smoother", "noise_rho6_wo_filter"), ("0.6 m noise, gated smoother", "noise_rho6")]:
    b.append(row(n, *map(f3, X[k]["rmse"]), "--" if k not in PR else ps(PR[k]["5s"]["p_veh_block_perm"])))
T["s_block"] = tab("GRIST-H on 574 Test Vehicles (463,673 Windows, m)", "tab:sblock", "lcccccc", b, True, "The $p$-values compare each row with the reference by flipping the signs of vehicle totals (20,000 draws). Comparisons between a smoothed and an unsmoothed noisy row were not tested.", 7)
MO = D["maneuver"]; T["s_motion"] = tab("Full System by Type of Motion on nuScenes (m)", "tab:smotion", "lccccc", [r"\multirow{2}{*}{Group} & \multirow{2}{*}{Windows} & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{$\sigma=0.6$ m} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}", r" & & minADE$_5$ & minFDE$_1$ & minADE$_5$ & minFDE$_1$ \\", r"\midrule"] + [row(n, f"{MO[k]['n']:,}", f3(MO[k]["clean"]["minADE5"]), f3(MO[k]["clean"]["minFDE1"]), f3(MO[k]["rho6"]["minADE5"]), f3(MO[k]["rho6"]["minFDE1"])) for k, n in (("straight", "Straight"), ("turn", "Turning"), ("low_speed_lt3ms", "Below 3 m/s"), ("high_speed_gt8ms", "At least 8 m/s"), ("dense_nbr_ge8", "At least 8 neighbors"))], False, "Turning means a lateral displacement of at least 2~m after 6~s. Groups overlap.", 2.4)
SY = D["symmetry_blocks"]; WR = D["rotation_whole_predictor"]; e = lambda v: f"{v:.1e}".replace("e-0", r"$\times10^{-").replace("e-", r"$\times10^{-") + "}$"
T["s_sym"] = tab("Largest Discrepancy Under Random Planar Transformations", "tab:ssym", "llc", [row("Quantity", "Transformation", "Discrepancy"), r"\midrule",
 row("Variance estimate (m$^2$)", "Rotation", e(SY["so2_nh_kalman"]["max_s2_hat_diff"])), row("Smoothed histories (m)", "Rotation", e(SY["so2_nh_kalman"]["max_H_nh_equiv_err_m"])), row("Agent velocity (m/s)", "Rotation", e(SY["so2_nh_kalman"]["max_v_ag_equiv_err_ms"])),
 row("Variance estimate (m$^2$)", "Rotation, shift", e(SY["se2_invariants_and_equiv"]["max_s2_hat_diff"])), row("Pairwise features", "Rotation, shift", e(SY["se2_invariants_and_equiv"]["max_rel6_inv_diff"])), row("Agent velocity (m/s)", "Rotation, shift", f3(SY["se2_invariants_and_equiv"]["max_v_ag_equiv_err_ms"])), r"\midrule",
 row("Whole predictor, median (m)", "Rotation", f"{WR['fp32_median_err_m']:.1f}"), row("Whole predictor, maximum (m)", "Rotation", f"{WR['fp32_max_err_m']:.1f}")], False, "Five random draws for each of the same 200 windows. Shifts are up to 50~m per axis. The upper block uses inputs with 0.6~m noise; the lower block uses clean inputs in single precision.", 4)
if __name__ == "__main__" and len(sys.argv) == 2:
    out = Path(sys.argv[1]); out.mkdir(exist_ok=True); [(out / f"{k}.tex").write_text(v + "\n") for k, v in T.items()]; print(len(T), "tables written")
elif __name__ == "__main__":
    for tpl, out in (("main.tpl.tex", sys.argv[1]), ("supplement.tpl.tex", sys.argv[2])):
        s = (H / tpl).read_text()
        for k, v in T.items(): s = s.replace(f"@@TAB:{k}@@", v)
        assert "@@" not in s, [x for x in s.split() if "@@" in x]
        Path(out).write_text(s); print("filled", tpl)
