"""Interactive view of the nine-box robot-packing counterexample.

Run: .venv/bin/python visualize_robot_counterexample.py
Save without opening a window: add --save /tmp/counterexample.png --no-show
Requires matplotlib. Drag to rotate; use the controls to inspect hidden boxes.

Derived from Figure 1(b), den Boef et al. (2005), with axis scaling (100, 10, 1):
https://doi.org/10.1287/opre.1050.0210
The default display stretches the axes equally for readability; coordinate
labels and box dimensions always retain the actual scaled instance values.
"""

import argparse
from itertools import combinations, permutations, product
from math import prod
from pathlib import Path

CONTAINER = (900, 90, 9)
# (dimensions, lower corner); all boxes have profit 1.
BOXES = (
    ((200, 40, 9), (400, 20, 0)),
    ((300, 70, 4), (600, 20, 0)),
    ((500, 20, 4), (400, 0, 0)),
    ((600, 30, 4), (0, 60, 0)),
    ((400, 60, 4), (0, 0, 0)),
    ((300, 60, 5), (600, 0, 4)),
    ((500, 30, 5), (400, 60, 4)),
    ((600, 20, 5), (0, 0, 4)),
    ((400, 70, 5), (0, 20, 4)),
)


def validate():
    """Check geometry and forced orientations (not global robot infeasibility)."""
    for size, pos in BOXES:
        assert all(0 <= pos[a] <= CONTAINER[a] - size[a] for a in range(3))
        fitting = {s for s in permutations(size)
                   if all(s[a] <= CONTAINER[a] for a in range(3))}
        assert fitting == {size}
    for (s, p), (t, q) in combinations(BOXES, 2):
        assert any(p[a] + s[a] <= q[a] or q[a] + t[a] <= p[a]
                   for a in range(3))
    assert sum(prod(s) for s, _ in BOXES) == prod(CONTAINER)


def faces(size, pos):
    vertices = {bits: tuple(pos[a] + bits[a] * size[a] for a in range(3))
                for bits in product((0, 1), repeat=3)}
    result = []
    for axis in range(3):
        other = [a for a in range(3) if a != axis]
        for side in (0, 1):
            face = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                bits = [0, 0, 0]
                bits[axis], bits[other[0]], bits[other[1]] = side, u, v
                face.append(vertices[tuple(bits)])
            result.append(face)
    return result


def create_viewer():
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    validate()
    fig = plt.figure(figsize=(12, 8), facecolor="#f8fafc")
    ax = fig.add_axes((0.03, 0.16, 0.70, 0.68), projection="3d")
    ax.set(xlim=(0, 900), ylim=(0, 90), zlim=(0, 9),
           xlabel="x", ylabel="y", zlabel="z")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=23, azim=-55)
    ax.set_title("Axes stretched for readability", fontsize=11)
    fig.suptitle("Nine boxes fit, but no robot packing exists", fontsize=18, y=0.97)
    fig.text(0.05, 0.91, "Container 900 × 90 × 9   |   Profit 9   |   Volume filled 100%")

    artists = []
    colors = plt.get_cmap("tab10").colors
    for i, (size, pos) in enumerate(BOXES):
        mesh = Poly3DCollection(faces(size, pos), facecolor=colors[i],
                                edgecolor="#263238", linewidth=0.8, alpha=0.65)
        ax.add_collection3d(mesh)
        center = tuple(pos[a] + size[a] / 2 for a in range(3))
        label = ax.text(*center, str(i + 1), ha="center", va="center",
                        fontsize=12, weight="bold", color="black", zorder=100,
                        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2))
        artists.append((mesh, label))
    corners = list(product(*[(0, c) for c in CONTAINER]))
    for p, q in combinations(corners, 2):
        if sum(a != b for a, b in zip(p, q)) == 1:
            ax.plot(*zip(p, q), color="#111827", linewidth=1)

    fig.text(0.76, 0.86, "Show / hide boxes", weight="bold")
    labels = [f"{i + 1}: {s[0]} × {s[1]} × {s[2]}" for i, (s, _) in enumerate(BOXES)]
    checks = CheckButtons(fig.add_axes((0.75, 0.43, 0.24, 0.41)), labels, [True] * 9)
    for label, color in zip(checks.labels, colors):
        label.set_color(color)
        label.set_fontsize(10)

    def toggle(label):
        index = labels.index(label)
        for artist in artists[index]:
            artist.set_visible(checks.get_status()[index])
        fig.canvas.draw_idle()

    checks.on_clicked(toggle)
    opacity = Slider(fig.add_axes((0.13, 0.09, 0.52, 0.025)), "Opacity", 0.05, 1, valinit=0.65)

    def set_opacity(value):
        for mesh, _ in artists:
            mesh.set_alpha(value)
        fig.canvas.draw_idle()

    opacity.on_changed(set_opacity)
    aspect = RadioButtons(fig.add_axes((0.75, 0.29, 0.24, 0.11)),
                          ("Readable proportions", "True proportions"))

    def set_aspect(label):
        readable = label == "Readable proportions"
        ax.set_box_aspect((1, 1, 1) if readable else CONTAINER)
        ax.set_title("Axes stretched for readability" if readable else
                     "True proportions: 100 : 10 : 1", fontsize=11)
        fig.canvas.draw_idle()

    aspect.on_clicked(set_aspect)
    cycle = Button(fig.add_axes((0.75, 0.21, 0.115, 0.05)), "Cycle only")
    show_all = Button(fig.add_axes((0.875, 0.21, 0.115, 0.05)), "Show all")

    def select(indices):
        for i, visible in enumerate(checks.get_status()):
            if visible != (i in indices):
                checks.set_active(i)

    cycle.on_clicked(lambda event: select({0, 3, 8}))
    show_all.on_clicked(lambda event: select(set(range(9))))
    fig.text(0.75, 0.125, "Cycle in this layout:\n1 before 4 before 9 before 1", fontsize=10)
    fig.text(0.05, 0.025, "Drag to rotate. Hide boxes to inspect the interior. "
             "The cycle explains this layout; the paper rules out all rearrangements.", fontsize=9)
    # Keep widgets alive for the lifetime of the figure.
    fig._counterexample_widgets = (checks, opacity, aspect, cycle, show_all)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="Save a PNG, PDF, or SVG snapshot")
    parser.add_argument("--no-show", action="store_true", help="Render without opening a GUI")
    args = parser.parse_args()
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = create_viewer()
    if args.save:
        fig.savefig(args.save, dpi=160)
        print(f"Saved {args.save.resolve()}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
