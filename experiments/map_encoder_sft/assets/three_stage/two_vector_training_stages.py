"""Render the three-panel two-vector architecture in editable SVG and in PNG.

Coordinates are in diagram units, with the origin at the top left.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUTPUT = Path(__file__).resolve().with_suffix("")
WIDTH, HEIGHT = 1330, 580
INK, OUTLINE, MUTED = "#1f272c", "#49545b", "#53606a"
# A fill denotes parameters trained during one stage. Untrained items have white fill.
STAGES = [
    ("#116f62", "#cbece2"),  # task map
    ("#245e99", "#d7e8fb"),  # encoder, vector branches and readout heads
    ("#925219", "#f9dab1"),  # token projectors
    ("#70469b", "#e8d8f6"),  # LoRA factors
]
A_LINE, B_LINE = "#7851a9", "#087c72"


def draw():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "svg.fonttype": "none", "svg.hashsalt": OUTPUT.name,
    })
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    ax.axis("off")

    def label(x, y, value, size=14, *, color=INK, left=False, weight="normal"):
        ax.text(x, y, value, ha="left" if left else "center", va="center", fontsize=size,
                color=color, fontweight=weight, linespacing=1.15, zorder=5)

    def rect(x, y, w, h, *, fill="white", edge=OUTLINE, width=1, dashed=False, z=2):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, linewidth=width,
                               linestyle=(0, (3, 2)) if dashed else "solid", zorder=z))

    def module(x, y, w, h, value, *, trained_at=None, size=14, dashed=False):
        edge, fill = (OUTLINE, "white") if trained_at is None else STAGES[trained_at]
        rect(x, y, w, h, fill=fill, edge=edge, dashed=dashed)
        label(x+w/2, y+h/2, value, size)

    def wire(*points, color=INK, arrow=True, dashed=False):
        style = (0, (3, 3)) if dashed else "solid"
        xs, ys = zip(*points)
        end = -1 if arrow else None
        ax.plot(xs[:end], ys[:end], color=color, lw=1.05, ls=style,
                solid_capstyle="butt", dash_capstyle="butt", zorder=3)
        if arrow:
            ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                         mutation_scale=12, color=color, linewidth=1.05,
                                         linestyle=style, shrinkA=0, shrinkB=0.8, zorder=3))

    def stage(x, y, number):
        label(x, y, f"Stage {number}", 12, left=True, color=STAGES[number][0], weight="bold")

    # Match the source layout: map encoder, two projection MLPs, then the LLM.
    for x, w, title, fill in [
        (18, 487, "Map encoder", "white"),
        (522, 194, "Token projection", "#faf7f1"),
        (733, 579, "LLM context", "white"),
    ]:
        label(x+w/2, 35, title, 20)
        rect(x, 65, w, 498, fill=fill, edge="#747c80", width=0.95, z=0)

    # Stage 0 is task-specific. Stage 1 shares its encoder across tasks;
    # the two readout heads are used for supervision only.
    module(37, 502, 184, 47, "Current state, goal,\nlegal successors", size=12.5)
    module(37, 428, 175, 42, "Task Qmap MLP", trained_at=0, size=13.5)
    stage(37, 410, 0)
    module(37, 316, 175, 48, "Shared encoder", trained_at=1, size=13.5)
    stage(37, 298, 1)
    wire((127, 502), (127, 470))
    wire((127, 428), (127, 364))
    wire((212, 340), (231, 340), arrow=False)
    for name, y, color in [("A", 233, A_LINE), ("B", 458, B_LINE)]:
        wire((231, 340), (231, y), (261, y))
        module(261, y-21, 218, 42, f"{name} branch", trained_at=1)
        label(370, y-39 if name == "A" else y+39, f"vec{name} (1,024-d)", 11.8, color=color)
        wire((479, y), (548, y), color=color)
        module(548, y-21, 142, 42, f"MLP {name}", trained_at=2, size=15)
    stage(548, 194, 2)
    module(261, 289, 218, 35, "Arrival / nearest move",
           trained_at=1, size=12, dashed=True)
    label(370, 345, "Readouts", 12, color=MUTED)
    module(261, 367, 218, 35, "Legal IDs / ranking",
           trained_at=1, size=12, dashed=True)
    wire((370, 254), (370, 289), color=MUTED, dashed=True)
    wire((370, 437), (370, 402), color=MUTED, dashed=True)

    # Each projection writes to its original position in the current turn.
    cells = [
        (753, 152, "State / actions", INK), (905, 96, "A label", INK),
        (1001, 88, "[tokA]", A_LINE), (1089, 96, "B label", INK),
        (1185, 95, "[tokB]", B_LINE),
    ]
    for x, w, name, color in cells:
        rect(x, 421, w, 42)
        label(x+w/2, 442, name, 13.1, color=color, weight="bold" if name.startswith("[") else "normal")
    wire((690, 233), (759, 233), (759, 392), (1027, 392), color=A_LINE, arrow=False)
    wire((1035, 392), (1045, 392), (1045, 421), color=A_LINE)
    wire((690, 458), (725, 458), (725, 506), (1232.5, 506), (1232.5, 463), color=B_LINE)

    # LoRA is attached to the attention and feed-forward projections of each
    # decoder block. The LM head stays frozen.
    center = 1031
    label(center, 89, "Action / Stop", 14.4)
    module(931, 133, 200, 41, "LM head")
    wire((center, 133), (center, 108))
    module(931, 204, 200, 42, "Decoder L")
    wire((center, 204), (center, 174))
    for y in (259, 270, 281):
        ax.plot(center, y, marker="o", markersize=1.9, color=INK, zorder=4)
    module(931, 295, 200, 42, "Decoder 1")
    wire((center, 421), (center, 337))
    stage(794, 189, 3)
    for y in (225, 316):
        module(794, y-18, 96, 36, "LoRA", trained_at=3, size=13.5)
        wire((890, y), (931, y))
    wire((1140, 225), (1154, 225), (1154, 316), (1140, 316), color=MUTED, arrow=False)
    label(1225, 271, "Write A and B\nat each layer", 12)

    fig.savefig(OUTPUT.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    draw()
