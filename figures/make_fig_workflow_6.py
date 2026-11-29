"""Figure 1 of the PCJ paper: overview, with the wording of the main text (v67)."""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
names = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((n for n in ("Liberation Sans", "Nimbus Sans", "Arial", "DejaVu Sans") if n in names), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "pdf.fonttype": 42})

W, H = 1120, 475
fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
GREY = BLUE = "white"   # black and white only

def box(x, y, w, h, title, lines, fill="white", tag=None, ts=21, bs=18.5, lw=1.1, num=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=5", fc=fill, ec="black", lw=lw))
    if num:
        ax.text(x + 14, y + h - 21, str(num), ha="left", va="center", fontsize=21, fontweight="bold", color="black")
    n = len(lines); step = 25
    top = y + h / 2 + (n * step) / 2 + 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=ts, fontweight="bold")
    for i, l in enumerate(lines):
        ax.text(x + w / 2, top - 29 - i * step, l, ha="center", va="center", fontsize=bs)
    if tag:
        ax.text(x + w - 10, y + 9, tag, ha="right", va="bottom", fontsize=14, style="italic", color="black")

def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="black", shrinkA=0, shrinkB=0))

def line(xs, ys): ax.plot(xs, ys, color="black", lw=1.1, solid_capstyle="butt")

# row 1: from evidence to the set of allowed pathways
box(20, 335, 325, 118, "Evidence", ["structures, mass spectrometry,", "binding assays, literature"], num=1)
box(395, 335, 325, 118, "Accepted model", ["interfaces, binding dependencies", "and competitions, each with its source"], bs=17, num=2)
box(770, 335, 330, 118, "Assembly mode", ["nucleated: binding orders", "modular: assembly trees"], num=3)
arrow(345, 394, 395, 394); arrow(720, 394, 770, 394)
ax.text(370, 404, "accept", ha="center", va="bottom", fontsize=13.5, style="italic")
ax.text(745, 404, "choose", ha="center", va="bottom", fontsize=13.5, style="italic")

# row 2: the two calculations
box(20, 160, 525, 125, "Exact calculation (PCJ-Exact)", ["represents the allowed pathways exactly; counts and", "weights them without listing each one"], fill=GREY, tag="classical computation, no training", num=4)
box(575, 160, 525, 125, "Neural GFlowNet (PCJ-GFN)", ["when subcomplexes are too many to visit;", "a graph network, tested on exact answers"], fill=BLUE, tag="AI")
line([935, 935], [335, 310]); line([282, 935], [310, 310]); arrow(282, 310, 282, 285); arrow(838, 310, 838, 285)
arrow(545, 222, 575, 222)

# row 3: what the user obtains
box(20, 18, 640, 100, "Results traced to the evidence", ["which intermediates are possible, obligatory or impossible,", "and why; effect of perturbations"], ts=21, bs=17, num=5)
box(700, 18, 400, 100, "Visual aid and teaching", ["printed pieces show the accepted model;", "activities follow the evidence"], ts=21, bs=17, num=6)
line([282, 282], [160, 140]); line([838, 838], [160, 140]); line([282, 838], [140, 140]); arrow(340, 140, 340, 118)
arrow(660, 68, 700, 68)

out = os.path.join(HERE, "fig_pcj_workflow_6.pdf")
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=110)
print("font:", FONT)
