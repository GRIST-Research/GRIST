"""Concept and architecture diagrams, drawn in print points (1 unit = 1 bp)."""
import sys
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, FancyArrowPatch, Circle
from style import *
main_out = [sys.argv[1]] if len(sys.argv) > 1 else ["."]; SVG = Path(__file__).resolve().parent / "svg"
def canvas(w, h):
    f = figure(w, h); a = f.add_axes([0, 0, 1, 1]); a.set(xlim=(0, w), ylim=(0, h)); a.axis("off"); return f, a
def box(a, x, y, w, h, fc="white", ec=C["black"], ls="-", lw=.8, r=3, z=1): a.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
def arrow(a, p, q, c=C["black"], ls="-", lw=1.0, cs=None, z=3): a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3.6,head_width=1.8", mutation_scale=1, lw=lw, color=c, ls=ls, shrinkA=0, shrinkB=0, connectionstyle=cs or "arc3", zorder=z))
def line(a, P, c=C["black"], lw=1.0, ls="-", z=3): P = np.array(P); a.plot(P[:, 0], P[:, 1], c=c, lw=lw, ls=ls, zorder=z, solid_capstyle="round")
def route(a, P, c=C["black"], ls="-", lw=1.0): line(a, P[:-1], c, lw, ls); arrow(a, P[-2], P[-1], c, ls, lw)
def T(a, x, y, s, c=C["black"], ha="center", va="center", sz=SZ): a.text(x, y, s, color=c, ha=ha, va=va, fontsize=sz, zorder=6, linespacing=1.08)
def car(a, x, y, w=9, h=4.6, th=0, fc=C["blue"], z=5):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); P = np.array([[-w/2, -h/2], [w*.32, -h/2], [w/2, -h*.2], [w/2, h*.2], [w*.32, h/2], [-w/2, h/2]]) @ R.T + [x, y]
    a.add_patch(Polygon(P, closed=True, fc=fc, ec="white", lw=.4, zorder=z))
def gate(a, x, y, opened, c):
    """A barrier across the path to the smoother: raised when the gate is open."""
    if opened: arrow(a, (x - 12, y), (x + 13, y), c, lw=1.3); a.add_patch(Rectangle((x - 1.6, y + 6), 3.2, 14, fc=c, ec="none", zorder=5))
    else: line(a, [(x - 12, y), (x - 3, y)], c, 1.3); a.add_patch(Rectangle((x - 1.6, y - 7), 3.2, 14, fc=c, ec="none", zorder=5))
arc = lambda x0, x1, y, h, n=60: np.c_[np.linspace(x0, x1, n), y + h * (np.linspace(0, 1, n) ** 1.7)]
J = np.array([[0, 3.6], [1.0, -4.2], [-.6, 4.4], [1.2, -3.4], [0, 4.6]]); j = np.array([[0, .5], [0, -.4], [0, .5], [0, -.5], [0, .3]])
def track(a, x0, x1, y, h, jit, c, s=2.0, mk=True):
    P = arc(x0, x1, y, h); line(a, P, C["grey"], .8, (0, (3, 1.6)), 2); Q = P[np.linspace(0, 59, 5).astype(int)] + jit
    if mk: [a.add_patch(Circle(q, s, fc="white", ec=c, lw=1.0, zorder=4)) for q in Q]
    return P, Q

def concept():
    f, a = canvas(SINGLE, 186)
    for x, s in ((38, "Observed history"), (124, "Residual test"), (208, "Forecaster input")): T(a, x, 175, s, va="baseline")
    for k, (y, c, nm) in enumerate(((114, C["blue"], "Small residual"), (50, C["red"], "Large residual"))):
        box(a, 3, y, 70, 56, "#f7f7f7", C["light"]); box(a, 88, y, 72, 56, "#f7f7f7", C["light"]); box(a, 175, y, 73, 56, "#f7f7f7", C["light"])
        T(a, 38, y + 9, nm); P, Q = track(a, 13, 62, y + 23, 18, j if k == 0 else J, c)
        a.plot([95, 116], [y + 36, y + 36], c=C["black"], lw=.8, ls=(0, (3, 1.5)), zorder=5); T(a, 95, y + 48.5, "Threshold", ha="left", sz=8.3)
        a.add_patch(Rectangle((100, y + 20), 10, 7 if k == 0 else 21.5, fc=c, ec="none", zorder=3)); line(a, [(95, y + 20), (115, y + 20)], C["black"], .8)
        gate(a, 141, y + 22, k == 1, c); T(a, 124, y + 9, "Closed: skip" if k == 0 else "Open: smooth")
        arrow(a, (74, y + 28), (87, y + 28)); arrow(a, (161, y + 28), (174, y + 28))
        if k == 0: track(a, 187, 237, y + 23, 18, j, c)
        else:
            R = arc(187, 237, y + 23, 18); line(a, R, c, 1.4); [a.add_patch(Circle(q, 1.9, fc=c, ec=c, zorder=4)) for q in R[np.linspace(0, 59, 5).astype(int)]]
        T(a, 211, y + 9, "As recorded" if k == 0 else "Fitted motion")
    x0, x1 = 14, 238; X = lambda s: x0 + (x1 - x0) * s / .8
    a.add_patch(Rectangle((x0, 24), X(.2836) - x0, 9, fc="#cfe0ef", ec="none")); a.add_patch(Rectangle((X(.2836), 24), x1 - X(.2836), 9, fc="#f3d3c4", ec="none"))
    line(a, [(x0, 24), (x1, 24)], lw=.8); line(a, [(X(.2836), 21), (X(.2836), 36)], C["black"], 1.0)
    T(a, (x0 + X(.2836)) / 2, 40, "Noise mostly missed"); T(a, (X(.2836) + x1) / 2 + 4, 40, "Noise mostly detected")
    for s, l in ((0, "0"), (.2836, "0.28"), (.8, "0.8")): T(a, X(s), 16.5, l)
    T(a, 126, 6, "Position noise σ (m)"); save(f, "fig1_concept", main_out, SVG)

def lanes(a, x, y, w, h, n=3):
    for i in range(n + 1): line(a, [(x, y + i * h / n), (x + w, y + i * h / n)], "#9a9a9a", .7 if i in (0, n) else .6, "-" if i in (0, n) else (0, (4, 2.5)), 2)
def tokens(a, x, y, n=6, s=5.2, seed=3):
    g = np.random.default_rng(seed).random((n, n)); g = (g + g.T) / 2 + .5 * np.eye(n)
    for i in range(n):
        for k in range(n): a.add_patch(Rectangle((x + i * s, y + k * s), s, s, fc=plt.cm.Blues(.12 + .55 * g[i, k]), ec="white", lw=.4, zorder=4))

def dots(a, x, y, rows, cols, on, dx=5.3, dy=5.3):
    """rows x cols proposal grid; the first `on` columns enter the output."""
    for i in range(rows):
        for k in range(cols): a.add_patch(Circle((x + k * dx, y + i * dy), 1.75, fc=C["blue"] if k < on else "white", ec=C["blue"] if k < on else C["grey"], lw=.6, zorder=4))
def tag(a, x, y, s, c): a.text(x, y, s, color=c, ha="center", va="center", fontsize=SZ, zorder=7, bbox=dict(fc="white", ec="none", pad=1.2))
def columns(a, y, h):
    for x, w, fc in ((4, 92, "#f7f7f7"), (110, 88, "#eaf1f8"), (212, 84, "#fbeee8"), (312, 198, "#f7f7f7")): box(a, x, y, w, h, fc, C["black"] if fc != "#f7f7f7" else C["grey"])
    ym = y + h * .55; arrow(a, (96, ym), (110, ym)); arrow(a, (198, ym), (212, ym), C["red"]); arrow(a, (296, ym), (312, ym), C["red"])
    route(a, [(154, y + h), (154, y + h + 7), (326, y + h + 7), (326, y + h)], C["blue"], (0, (4, 1.6))); tag(a, 254, y + h + 7, "gate closed: skip", C["blue"]); T(a, 217, y + h - 8, "gate open", C["red"], ha="left")

def architecture():
    f, a = canvas(DOUBLE, 332)
    for x, s in ((50, "Observation"), (154, "Residual test"), (254, "Smoother"), (411, "Forecaster")): T(a, x, 321, s, va="baseline")
    # ---------- (a) urban
    y = 212; columns(a, y, 92)
    for o, c, lw, ls in ((30, "#9a9a9a", .8, "-"), (40, "#9a9a9a", .6, (0, (4, 2.5))), (20, "#9a9a9a", .8, "-")): line(a, arc(9, 91, y + o + 6, 28), c, lw, ls, 2)
    line(a, [(63, y + 28), (63, y + 88)], "#c9c9c9", .8, z=1); line(a, [(75, y + 28), (75, y + 88)], "#c9c9c9", .8, z=1)
    P = arc(9, 91, y + 31, 28); Q = P[[6, 13, 20, 27]] + J[:4] * .45; [a.add_patch(Circle(q, 1.4, fc="white", ec=C["red"], lw=.9, zorder=5)) for q in Q]; car(a, *P[35], th=.32, fc=C["red"]); car(a, 69, y + 80, th=np.pi / 2); car(a, 24, y + 42)
    T(a, 50, y + 14, "up to 33 agents,\n5 frames; map")
    for i, s in enumerate(("Pooled fit", "Ego fit", "Lateral slip", "Short track")): yy = y + 81 - i * 13; T(a, 115, yy, s, ha="left"); line(a, [(160, yy), (168, yy)], lw=.8)
    a.add_patch(Polygon([(168, y + 36), (174, y + 36), (188, y + 61.5), (174, y + 87), (168, y + 87)], closed=True, fc="white", ec=C["black"], lw=.9, zorder=4)); T(a, 175.5, y + 61.5, "OR"); T(a, 154, y + 14, "open if any check\nexceeds its limit")
    R = arc(222, 286, y + 36, 28); line(a, R, C["red"], 1.4); [a.add_patch(Circle(q, 1.7, fc="white", ec=C["grey"], lw=.9, zorder=5)) for q in R[np.linspace(0, 59, 5).astype(int)] + J * .9]; [arrow(a, q, q + v, C["black"], lw=.8, z=6) for q, v in ((R[14], [11, 3]), (R[44], [10, 7]))]
    T(a, 254, y + 14, "MAP fit of origin,\nspeed, acceleration")
    yy = y + 87
    for n, lab, h, c in ((33, "33 agents", 12, C["red"]), (16, "16 obstacles", 9, C["gold"]), (128, "128 lanes", 22, C["blue"]), (48, "48 map items", 14, C["green"])):
        yy -= h; [a.add_patch(Rectangle((319 + 3.1 * k, yy + .6), 2.5, h - 1.2, fc=c, alpha=.45 + .12 * ((k * 7) % 4), ec="none", zorder=4)) for k in range(4)]; T(a, 334, yy + h / 2, lab, ha="left", sz=8.3)
    T(a, 347, y + 14, "tokens,\nwidth 192"); arrow(a, (383, y + 61), (391, y + 61)); tokens(a, 393, y + 48, n=5); T(a, 406, y + 14, "3 layers,\n8 heads"); arrow(a, (420, y + 61), (428, y + 61))
    dots(a, 432, y + 43, 8, 8, 5); T(a, 451, y + 14, u"8 branches\n\u00d7 8 paths"); arrow(a, (473, y + 61), (480, y + 61))
    for dx, dy, lw in ((22, 20, 1.0), (24, 9, 1.9), (24, 0, 1.0), (21, -9, .8), (17, 27, .8)): t = np.linspace(0, 1, 30); line(a, np.c_[482 + dx * t, y + 58 + dy * t ** 1.6], C["blue"] if lw > 1.5 else "#8fb4d6", lw)
    T(a, 493, y + 14, "5 modes,\nweights")
    box(a, 212, 172, 84, 26, "#eaf5f0", C["green"], (0, (4, 1.8))); T(a, 254, 185, "Scene denoiser,\n4 layers"); box(a, 402, 172, 108, 26, "#eaf5f0", C["green"], (0, (4, 1.8))); T(a, 456, 185, "Adapters: correct modes\nand weights")
    arrow(a, (254, 212), (254, 198), C["green"]); route(a, [(296, 185), (326, 185), (326, 212)], C["green"]); arrow(a, (430, 212), (430, 198), C["green"]); arrow(a, (493, 198), (493, 212), C["green"]); T(a, 362, 185, "learned stage,\ngate open", C["green"])
    T(a, 4, 185, "(a) GRIST-U: 2 Hz, 6 s ahead", ha="left"); line(a, [(4, 163), (510, 163)], C["light"], .8)
    # ---------- (b) highway
    y = 52; columns(a, y, 92)
    lanes(a, 10, y + 34, 80, 42); [car(a, x, y + 41 + 14 * l, 9, 4.6, fc=c) for x, l, c in ((20, 0, C["blue"]), (44, 0, C["blue"]), (78, 0, C["blue"]), (50, 1, C["red"]), (76, 1, C["blue"]), (17, 1, C["blue"]), (33, 2, C["blue"]), (66, 2, C["blue"]))]; [a.add_patch(Circle((42 - 5 * k, y + 55 + (1.4 if k % 2 else -1.4)), 1.1, fc="white", ec=C["red"], lw=.8, zorder=5)) for k in range(3)]
    T(a, 50, y + 14, "up to 49 vehicles,\n31 frames")
    t = np.linspace(0, 1, 15); v = y + 62 + 8 * np.sin(8 * t) * np.exp(-.4 * t) + np.random.default_rng(1).normal(0, 2, 15); line(a, np.c_[120 + 68 * t, v], C["grey"], .8); [a.add_patch(Circle(q, 1.2, fc="white", ec=C["black"], lw=.7, zorder=5)) for q in np.c_[120 + 68 * t, v]]
    T(a, 154, y + 14, "second differences,\nall vehicles")
    R = arc(222, 286, y + 36, 28); line(a, R, C["red"], 1.4); n = np.random.default_rng(4).normal(0, 2.6, 16); [a.add_patch(Circle((q[0], q[1] + e), 1.1, fc="white", ec=C["grey"], lw=.8, zorder=5)) for q, e in zip(R[np.linspace(0, 59, 16).astype(int)], n)]
    T(a, 254, y + 14, "constant-acceleration\nfit over 3 s")
    lanes(a, 318, y + 60, 88, 27); X = lambda k: 326 + 8.2 * k
    [car(a, X(k), y + 73.5, 6.6, 3.8, fc=C["red"] if k == 2 else C["blue"]) for k in range(10)]; [car(a, X(k) + 2, y + r, 6.6, 3.8, fc="#7fa9cf") for r in (64.5, 82.5) for k in (0, 3, 5)]; T(a, 362, y + 53, "17 slots around the ego", sz=8.3)
    g = np.clip(.5 + .45 * np.sin(np.linspace(0, 5, 22))[None] * np.array([[.6], [1], [.8]]) + np.random.default_rng(2).normal(0, .06, (3, 22)), 0, 1); [a.add_patch(Rectangle((318 + 4 * k, y + 27 + 6.4 * i), 3.7, 6, fc=plt.cm.YlOrBr(.08 + .5 * g[i, k]), ec="none", zorder=4)) for i in range(3) for k in range(22)]
    T(a, 362, y + 14, "lane-speed grid,\n7 times, 72 bins, 3 lanes"); arrow(a, (408, y + 61), (414, y + 61)); tokens(a, 416, y + 48, n=5, seed=8); T(a, 429, y + 14, ""); arrow(a, (443, y + 61), (449, y + 61)); dots(a, 453, y + 51, 5, 8, 8, 4.6); T(a, 429, y + 38, "4 layers", sz=8.3); T(a, 469, y + 38, "5 decoders", sz=8.3); T(a, 469, y + 28, u"\u00d7 8 modes", sz=8.3); arrow(a, (489, y + 61), (494, y + 61)); t = np.linspace(0, 1, 20); line(a, np.c_[495 + 12 * t, y + 55 + 13 * t ** 1.5], C["blue"], 1.9); T(a, 498, y + 80, "mean", sz=8.3)
    route(a, [(50, 52), (50, 34), (362, 34), (362, 52)], C["gold"]); T(a, 206, 26, "lane-speed grid and seam field use recorded positions, never filtered"); T(a, 4, 10, "(b) GRIST-H: 10 Hz in, 5 Hz out, 5 s ahead", ha="left"); save(f, "fig2_architecture", main_out, SVG)
if __name__ == "__main__": concept(); architecture(); print("diagrams done")
