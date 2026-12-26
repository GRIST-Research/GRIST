import os, tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path
FONT = "Times New Roman"
for d in ("/System/Library/Fonts/Supplemental", "/Library/Fonts", "/usr/share/fonts/truetype/msttcorefonts", "C:/Windows/Fonts"):
    for f in ("Times New Roman.ttf", "Times_New_Roman.ttf", "times.ttf"):
        if (Path(d) / f).exists(): fm.fontManager.addfont(str(Path(d) / f))
if FONT not in {f.name for f in fm.fontManager.ttflist}:
    raise RuntimeError("Times New Roman (regular) is not installed. Install the TrueType font, e.g. the "
                       "'ttf-mscorefonts-installer' package on Debian/Ubuntu, then rerun. No substitute font is used.")
SZ = 8.6
plt.rcParams.update({"font.family": FONT, "font.size": SZ, "axes.labelsize": SZ, "xtick.labelsize": SZ, "ytick.labelsize": SZ, "legend.fontsize": SZ,
  "text.parse_math": False,
  "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
  "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.direction": "out", "ytick.direction": "out", "axes.grid": False, "legend.frameon": False,
  "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 4.2, "font.weight": "normal", "axes.unicode_minus": True})
SINGLE, DOUBLE = 251, 514
C = dict(black="#1a1a1a", blue="#0b5fa5", red="#c8501e", green="#2a8f6b", grey="#8a8a8a", purple="#7b4f9d", gold="#d19a1a", light="#d9d9d9")
def figure(w, h): return plt.figure(figsize=(w / 72, h / 72))
def axes(fig, l, b, w, h):
    W, H = fig.get_size_inches() * 72
    return fig.add_axes([l / W, b / H, w / W, h / H])
def panel(ax, s, y): ax.annotate(s, (0.5, 0), xycoords="axes fraction", xytext=(0, y), textcoords="offset points", ha="center", va="top", fontsize=SZ)
def legend(ax, **k):
    o = dict(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=2.0, columnspacing=1.0, handletextpad=0.45, borderaxespad=0.15, labelspacing=0.25); o.update(k)
    return ax.legend(**o)
def save(fig, stem, outs, svg_dir=None):
    for o in outs: fig.savefig(Path(o) / f"{stem}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    if svg_dir: Path(svg_dir).mkdir(exist_ok=True); fig.savefig(Path(svg_dir) / f"{stem}.svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)
