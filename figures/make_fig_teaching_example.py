"""Figure 2 of the PCJ paper: the VAMP2 model drawn with the pieces of the teaching activity.
Three panels: A evidence, B enumeration, C explanation. Black and white, vector PDF, fonts embedded."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
names = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((n for n in ("Liberation Sans", "Nimbus Sans", "Arial", "DejaVu Sans") if n in names), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "pdf.fonttype": 42})

W, H = 1120, 400
fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
K = "black"; T, S, LW, THIN = 18.5, 14, 1.0, 0.6
DASH = (0, (3, 2))

def txt(x, y, s, fs=S, ha="left", bold=False, it=False):
    ax.text(x, y, s, fontsize=fs, color=K, ha=ha, va="center", fontweight="bold" if bold else "normal", style="italic" if it else "normal")
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=LW, color=K, shrinkA=0, shrinkB=0), zorder=2)
def line(x1, y1, x2, y2, lw=THIN, ls="-", z=1): ax.plot([x1, x2], [y1, y2], color=K, lw=lw, ls=ls, zorder=z, solid_capstyle="round")
def tile(x, y, w, h, label="", fc="white", ls="-", fs=12.5, r=3):
    ax.add_patch(FancyBboxPatch((x + 1, y + 1), w - 2, h - 2, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=K, lw=LW, ls=ls, zorder=3))
    if label: ax.text(x + w / 2, y + h / 2 - 0.5, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=K, zorder=4)
def dot(x, y, ms=7.5): ax.plot([x], [y], "o", ms=ms, mfc="white", mec=K, mew=1.2, zorder=6)
def cross(cx, cy, d=7, lw=2.2):
    line(cx - d, cy - d, cx + d, cy + d, lw, z=7); line(cx - d, cy + d, cx + d, cy - d, lw, z=7)
def tick(cx, cy, d=7, lw=2.2):
    line(cx - d, cy, cx - d / 3, cy - d * 0.8, lw, z=7); line(cx - d / 3, cy - d * 0.8, cx + d, cy + d * 0.8, lw, z=7)

# layout of the printed pieces: name -> (column, row, width); rows: 1 bridges, 0 core, -1 accessories
LAY = {"SNAP25": (0, 0, 1), "Syntaxin-1A": (1, 0, 1), "VAMP2": (2, 0, 1), "Syt-1": (0.42, 1, 1), "Complexin": (1.58, 1, 1),
       "Munc18-1": (1.0, -1, 0.95), "α-Syn": (2.0, -1, 0.55), "Synaptophysin": (2.6, -1, 1.05)}
def mini(x0, y0, u, h, state, pos=None):
    """Small unlabelled board. state: name -> 'on' (white), 'new' (black), 'off' (dashed)."""
    for k, st in state.items():
        c, r, w = (pos or {}).get(k, LAY[k])
        tile(x0 + c * u, y0 + r * h, w * u, h, fc=K if st == "new" else "white", ls=DASH if st == "off" else "-", r=2)
def centre(x0, y0, u, h, k, pos=None):
    c, r, w = (pos or {}).get(k, LAY[k]); return x0 + (c + w / 2) * u, y0 + (r + 0.5) * h

for x in (392, 800): line(x, 40, x, H - 8)
heads = ((14, 384, "A", "Accepted model", "Which interactions are accepted?", "step 2 of Fig. 1"),
         (406, 788, "B", "Enumeration", "Nucleated on VAMP2: which binding orders are allowed?", "steps 3 and 4a"),
         (814, 1106, "C", "Explanation", "What changes, and why?", "step 5"))
for x, xr, a, b, q, st in heads:
    txt(x, 384, a, T, bold=True); txt(x + 22, 384, b, T, bold=True); txt(x, 361, q, S, it=True); txt(xr, 384, st, 13, ha="right")

# ---------------- A  evidence: the accepted model as pieces
X0, Y0, U, HH = 18, 276, 98, 32
for k, (c, r, w) in LAY.items(): tile(X0 + c * U, Y0 + r * HH, w * U, HH, k)
for cx, cy in ((1, 0.5), (2, 0.5), (0.71, 1), (1.21, 1), (1.79, 1), (2.29, 1), (1.47, 0), (2.27, 0), (2.8, 0)): dot(X0 + cx * U, Y0 + cy * HH)
# SNAP25--VAMP2 interface: the two pieces are not adjacent on the board, so it is drawn as a line over the bridge pieces
xa, xb, yt, ym = X0 + 0.2 * U, X0 + 2.8 * U, Y0 + HH, Y0 + 2 * HH + 7
line(xa, yt, xa, ym, LW); line(xa, ym, xb, ym, LW); line(xb, ym, xb, yt, LW); dot(xa, yt); dot(xb, yt)
tile(22, 196, 18, 11, r=1.5); tile(40, 196, 18, 11, r=1.5); tile(31, 207, 18, 11, fc=K, r=1.5)
txt(72, 214, "binding dependency: a bridge"); txt(72, 197, "needs both pieces under it")
# the dependency that is not a bridge: SNAP25 before syntaxin-1A (arrow across their shared edge)
ax.annotate("", xy=(X0 + 1.22 * U, Y0 + 0.2 * HH), xytext=(X0 + 0.78 * U, Y0 + 0.2 * HH), arrowprops=dict(arrowstyle="-|>", lw=LW, color=K, shrinkA=0, shrinkB=0), zorder=5)
arrow(24, 184, 58, 184); txt(72, 180, "arrow: SNAP25 before Syntaxin-1A")
txt(14, 164, "competition for one site on VAMP2", bold=True)
tile(266, 84, 98, 32, "VAMP2"); tile(206, 84, 60, 32, ls=DASH)
for i, (lab, ls) in enumerate((("SNAP25", "-"), ("AP180", DASH), ("CALM", DASH))):
    y = 116 - i * 32
    tile(22, y, 90, 28, lab, ls=ls); arrow(114, y + 14, 204, 100 + (1 - i) * 7)

# ---------------- B  enumeration: 5,040 -> 252 -> 120, then one allowed and one forbidden example
bx, bw = 408, 376
txt(bx, 338, "252 allowed", bold=True); txt(bx + bw, 338, "5,040 conceivable orders", ha="right")
ax.add_patch(Rectangle((bx, 314), bw, 14, fc="white", ec=K, lw=LW)); ax.add_patch(Rectangle((bx, 314), bw * 252 / 5040, 14, fc=K, ec=K, lw=LW))
line(bx, 314, bx, 300, THIN, DASH); line(bx + bw * 252 / 5040, 314, bx + bw, 300, THIN, DASH)
ax.add_patch(Rectangle((bx, 286), bw, 14, fc="white", ec=K, lw=LW)); ax.add_patch(Rectangle((bx, 286), bw * 120 / 252, 14, fc=K, ec=K, lw=LW))
txt(bx, 273, "120 complete the core first", bold=True); txt(bx + bw, 273, "of the 252", ha="right")
line(406, 256, 788, 256)
u, h, GAP = 23, 16, 26
def steps(y, seq, labels):
    x = 408
    for n, (st, lab) in enumerate(zip(seq, labels)):
        mini(x, y, u, h, st); txt(x + 1.5 * u, y - 14, lab, 13, ha="center")
        if n < len(seq) - 1: arrow(x + 3 * u + 5, y + h / 2, x + 3 * u + GAP - 5, y + h / 2)
        x += 3 * u + GAP
    return x - GAP
core0 = {"SNAP25": "off", "Syntaxin-1A": "off", "VAMP2": "on", "Complexin": "off"}
txt(406, 240, "an allowed order begins", bold=True)
seq = [dict(core0, VAMP2="new"), dict(core0, SNAP25="new"), dict(core0, SNAP25="on", **{"Syntaxin-1A": "new"}), dict(core0, SNAP25="on", Complexin="new", **{"Syntaxin-1A": "on"})]
xe = steps(190, seq, ["VAMP2", "+ SNAP25", "+ syntaxin-1A", "+ complexin"])
txt(408 + 2 * (3 * u + GAP) + 1.5 * u, 162, "(core complete)", 12, ha="center")
tick(xe + 14, 190 + h + 2)
line(406, 148, 788, 148)
txt(406, 132, "a move that is not allowed", bold=True)
seq = [dict(core0, VAMP2="new"), dict(core0, SNAP25="new"), dict(core0, SNAP25="on", Complexin="on")]
xe = steps(82, seq, ["VAMP2", "+ SNAP25", "+ complexin"])
cross(*centre(408 + 2 * (3 * u + GAP), 82, u, h, "Complexin"), d=8)
txt(xe + 16, 82 + h / 2 + 9, "syntaxin-1A"); txt(xe + 16, 82 + h / 2 - 9, "not yet in place")

# ---------------- C  explanation: one evidence update, two perturbations, same grammar in each row
u, h = 24, 15; RX = 954
core = {"SNAP25": "on", "Syntaxin-1A": "on", "VAMP2": "on"}
txt(1106, 340, "evidence updated", 13, ha="right", it=True)
txt(814, 340, "Structure re-read (1KIL)", bold=True)
mini(818, 290, u, h, dict(core, Complexin="new"), pos={"Complexin": (0, 1, 1)}); arrow(894, 298, 906, 298); mini(910, 290, u, h, dict(core, Complexin="new"))
txt(996, 314, "336 → 252", bold=True); txt(996, 297, "fewer allowed"); txt(996, 280, "orders")
line(814, 262, 1106, 262, 1.0)
txt(1106, 246, "assembly perturbed", 13, ha="right", it=True)
txt(814, 246, "Syntaxin-1A removed", bold=True)
full = {"SNAP25": "on", "Syntaxin-1A": "off", "VAMP2": "on", "Syt-1": "off", "Complexin": "off", "Munc18-1": "off", "α-Syn": "on", "Synaptophysin": "on"}
mini(826, 190, u, h, full); cross(*centre(826, 190, u, h, "Syntaxin-1A"), d=6)
txt(RX, 214, "no complete", bold=True); txt(RX, 197, "assembly", bold=True); txt(RX, 178, "required piece absent")
line(814, 156, 1106, 156)
txt(814, 140, "VAMP2–complexin interface removed", bold=True)
mini(826, 84, u, h, dict(core, Complexin="on"))
dot(826 + 1.79 * u, 84 + h, 6.5); cross(826 + 2.29 * u, 84 + h, d=5)
txt(RX, 114, "attachment kept", bold=True); txt(RX, 96, "redundant interface in"); txt(RX, 79, "this accepted network")

# ---------------- one legend for the whole figure
line(14, 40, 1106, 40)
x = 14; y = 20
def leg(draw, label, adv):
    global x
    draw(x); txt(x + 30, y, label, 13); x += adv
leg(lambda x: tile(x, y - 7, 24, 14, r=2), "piece present", 150)
leg(lambda x: tile(x, y - 7, 24, 14, fc=K, r=2), "piece added or moved", 196)
leg(lambda x: tile(x, y - 7, 24, 14, ls=DASH, r=2), "piece absent, or empty site", 228)
leg(lambda x: dot(x + 12, y), "accepted interface", 180)
leg(lambda x: tick(x + 12, y + 1, d=6), "allowed", 110)
leg(lambda x: cross(x + 12, y, d=6), "removed or not allowed", 0)

out = os.path.join(HERE, "fig_pcj_example_teaching.pdf")
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=110)
print("ok", FONT)
