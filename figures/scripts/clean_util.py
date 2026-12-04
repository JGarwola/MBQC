"""Helpers shared by the figures/scripts/ scripts.

strip_text(fig, name) removes every non-empty in-axes text artist (ax.text,
ax.annotate labels, figure-level fig.text) while keeping legends, axes
titles, the figure suptitle, axis labels/ticks and empty-string annotations
(those are arrows). Every removed string is logged to
figures/scripts/removed_text/<name>.txt so the information can be moved into
the LaTeX caption.
"""
import os

import numpy as np

from matplotlib.text import Annotation

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
# the paper's figures; MBQC_PAPER_FIG redirects them (e.g. for a test run)
PAPER_FIG = os.environ.get("MBQC_PAPER_FIG", os.path.join(REPO_ROOT, "paper", "figures"))
LOG_DIR = os.path.join(HERE, "removed_text")


def _keep_arrow(t):
    """An annotation with an arrow keeps its arrow but loses its label."""
    return isinstance(t, Annotation) and t.arrow_patch is not None


def strip_text(fig, name, extra=()):
    """Remove in-figure text from `fig`; log it under `name`.

    `extra` lists additional strings removed by hand in the script (e.g. a
    shortened title or math tick labels) so the log is complete."""
    removed = list(extra)
    for ax in fig.axes:
        for t in list(ax.texts):
            s = t.get_text()
            if not s.strip():
                continue
            removed.append(s)
            if _keep_arrow(t):
                t.set_text("")
            else:
                t.remove()
    keep = {getattr(fig, "_suptitle", None), getattr(fig, "_supxlabel", None),
            getattr(fig, "_supylabel", None)}
    for t in list(fig.texts):
        if t in keep:                       # suptitle is a title: keep it
            continue
        s = t.get_text()
        if s.strip():
            removed.append(s)
            t.remove()
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, name + ".txt"), "w") as f:
        for s in removed:
            f.write(s.replace("\n", " / ") + "\n")
    print(f"[clean] {name}: removed {len(removed)} text item(s)")
    return removed


def out_path(name, ext=".pdf"):
    return os.path.join(PAPER_FIG, name + ext)


def strip_3d_axis_text(fig):
    """Drop axis labels and tick labels of every 3D axes (keeps panes,
    grid and tick marks). Returns the removed strings for the log."""
    removed = []
    for ax in fig.axes:
        if ax.name != "3d":
            continue
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            lab = a.get_label_text()
            if lab:
                removed.append(f"[3D axis label] {lab}")
            a.set_label_text("")
            a.set_ticklabels([])
    return removed


PAPER_PREAMBLE = r"\usepackage{times}\usepackage{amsmath}\usepackage{amssymb}"


def paper_font(fig):
    r"""Render every text of `fig` with LaTeX using the paper's font setup
    (revtex4-2 + \usepackage{times}: Times text, Computer Modern math).
    Text objects capture font settings at creation, so each one is
    switched explicitly; ticks created later copy these properties."""
    import matplotlib as mpl
    from matplotlib.text import Text
    mpl.rcParams.update({"text.usetex": True, "font.family": "serif",
                         # "Computer Modern Roman" makes matplotlib add NO font
                         # package (its "Times" maps to mathptmx, which would
                         # also turn math into Times); the paper preamble's
                         # \usepackage{times} then sets the text font.
                         "font.serif": ["Computer Modern Roman"],
                         "text.latex.preamble": PAPER_PREAMBLE})
    for t in fig.findobj(Text):
        t.set_usetex(True)
        t.set_fontfamily("serif")


def scale_fonts(fig, scale):
    """Multiply the size of every text in `fig` (titles, legends, axis and
    tick labels) by `scale`."""
    from matplotlib.text import Text
    for ax in fig.axes:                      # ticks are regenerated at draw
        axes = [ax.xaxis, ax.yaxis] + ([ax.zaxis] if hasattr(ax, "zaxis") else [])
        for a in axes:
            labs = a.get_ticklabels()
            if labs:
                a.set_tick_params(labelsize=labs[0].get_fontsize() * scale)
    seen = set()
    for t in fig.findobj(Text):
        if id(t) in seen:
            continue
        seen.add(id(t))
        t.set_fontsize(t.get_fontsize() * scale)


def _axes_on(ax):
    """3D axes keep axison False and track drawn panes in _axis3don."""
    return getattr(ax, "_axis3don", ax.axison)


def _content_bbox(ax, renderer):
    """Display-space bbox of what is drawn in `ax`, ignoring its titles.

    For 3D axes Axes.get_tightbbox returns the whole projection box, so
    the extents of the drawn lines/collections are unioned instead."""
    from matplotlib.transforms import Bbox
    if ax.name != "3d":
        titles = [ax.title, ax._left_title, ax._right_title]
        vis = [t.get_visible() for t in titles]
        for t in titles:
            t.set_visible(False)
        bb = ax.get_tightbbox(renderer)
        for t, v in zip(titles, vis):
            t.set_visible(v)
        return bb
    figbb = ax.figure.bbox
    boxes = []
    for art in list(ax.lines) + list(ax.collections) + list(ax.patches):
        if not art.get_visible():
            continue
        try:
            bb = art.get_window_extent(renderer)
        except Exception:
            continue
        if (not np.all(np.isfinite(bb.get_points())) or bb.width > 2 * figbb.width
                or bb.height > 2 * figbb.height):
            continue
        boxes.append(bb)
    if _axes_on(ax):                         # include the drawn panes/axes
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            bb = a.get_tightbbox(renderer)
            if bb is not None and np.all(np.isfinite(bb.get_points())):
                boxes.append(bb)
    return Bbox.union(boxes) if boxes else ax.get_window_extent(renderer)


def _zoom_3d(ax, renderer, fill=0.97):
    """Zoom a 3D axes about its centre so the drawing fills the axes box
    without any edge crossing it (so nothing is clipped)."""
    ab = ax.get_window_extent(renderer)
    cb = _content_bbox(ax, renderer)
    cx, cy = ab.x0 + ab.width / 2, ab.y0 + ab.height / 2
    reach = [(cx - cb.x0) / (ab.width / 2), (cb.x1 - cx) / (ab.width / 2),
             (cy - cb.y0) / (ab.height / 2), (cb.y1 - cy) / (ab.height / 2)]
    reach = max(r for r in reach if r > 0)
    zoom = fill / reach
    if zoom > 1.01:
        old = getattr(ax, "_clean_zoom", 1.0)
        ax.set_box_aspect(ax._box_aspect, zoom=old * zoom)
        ax._clean_zoom = old * zoom


def _wrap_title(t, max_w, renderer):
    """Re-flow a title to fit `max_w` px: greedy line count, and for two
    lines the split that balances their widths."""
    words = t.get_text().replace("\n", " ").split()

    def width(txt):
        t.set_text(txt)
        return t.get_window_extent(renderer).width

    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w) if cur else w
        if cur and width(trial) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    lines.append(cur)
    if len(lines) == 2:
        best = min(range(1, len(words)),
                   key=lambda k: max(width(" ".join(words[:k])),
                                     width(" ".join(words[k:]))))
        lines = [" ".join(words[:best]), " ".join(words[best:])]
    t.set_text("\n".join(lines))


def tighten(fig, title_gap=4, legend_gap=4):
    """Layout pass after the font scaling:
    * wrap any axes title wider than its axes,
    * 3D axes: drop the title to just above the drawn content,
    * figure legends: hang just below the lowest drawn content."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        w = ax.get_window_extent(r).width
        for t in (ax.title, ax._left_title, ax._right_title):
            if t.get_text() and t.get_window_extent(r).width > w:
                _wrap_title(t, w, r)
    fig.canvas.draw()
    for ax in fig.axes:
        if ax.name == "3d":
            _zoom_3d(ax, r)
    fig.canvas.draw()
    lowest = None
    tops = {}                 # 3D axes grouped by row -> highest content top
    for ax in fig.axes:
        cb = _content_bbox(ax, r)
        lowest = cb.y0 if lowest is None else min(lowest, cb.y0)
        if ax.name == "3d":
            row = round(ax.get_position().y1, 2)
            tops[row] = max(tops.get(row, cb.y1), cb.y1)
    for ax in fig.axes:
        if ax.name != "3d":
            continue
        ab = ax.get_window_extent(r)
        top = tops[round(ax.get_position().y1, 2)]   # same height per row
        for t in (ax.title, ax._left_title, ax._right_title):
            if t.get_text():
                t.set_y((top + title_gap - ab.y0) / ab.height)
                t.set_va("bottom")
    if fig.legends and lowest is not None:
        y = (lowest - legend_gap) / fig.bbox.height
        for leg in fig.legends:
            leg._loc = 9                         # "upper center" (mpl<3.8 API)
            leg.set_bbox_to_anchor((0.5, y), transform=fig.transFigure)


def finalize(fig, name, scale=1.5, pad=0.04):
    """Clean-figure output: fonts x`scale`, tightened layout, tight
    bounding box. Writes <name>.pdf here (PDF only)."""
    paper_font(fig)
    scale_fonts(fig, scale)
    tighten(fig)
    kw = dict(bbox_inches="tight", pad_inches=pad)
    fig.savefig(out_path(name), **kw)
    print("wrote", out_path(name))


def regular_3d_ticklabels(fig, ax, labels, fontsize, gap=2.5):
    """Hand-placed, evenly spaced tick labels for a 3D axes.

    matplotlib's own 3D tick labels drift by different amounts per axis.
    Here each label sits on the extension of its own tick mark, with the
    same `gap` (points) between the tick end and the text edge on all three
    axes. Where two axes meet at one corner, two labels can touch; they are
    then slid apart, each along its own axis, by the smallest step that
    separates them. Set the ticks first and blank the axis tick labels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    centre = ax.get_window_extent(r).get_points().mean(axis=0)
    placed = []                                   # (label, axis direction)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        ticks = axis.get_major_ticks()
        t0 = ticks[0].tick1line.get_data()
        t1 = ticks[-1].tick1line.get_data()
        a0 = ax.transData.transform((t0[0][0], t0[1][0]))
        a1 = ax.transData.transform((t1[0][0], t1[1][0]))
        along = (a1 - a0) / np.linalg.norm(a1 - a0)
        for tick, lab in zip(ticks, labels):
            xs, ys = tick.tick1line.get_data()   # projected 2D tick mark
            ends = ax.transData.transform(np.column_stack([xs, ys]))
            # the outer end is the one farther from the middle of the axes
            k = int(np.argmax(np.linalg.norm(ends - centre, axis=1)))
            d = ends[k] - ends[1 - k]
            d /= np.linalg.norm(d)
            t = ax.annotate(lab, xy=(xs[k], ys[k]), xycoords="data",
                            xytext=(0, 0), textcoords="offset points",
                            ha="center", va="center", fontsize=fontsize)
            bb = t.get_window_extent(r)
            # half the label's extent along d, so the gap is to its edge
            half = 0.5 * (abs(d[0]) * bb.width + abs(d[1]) * bb.height) / px_per_pt
            t.xyann = tuple((gap + half) * d)
            placed.append((t, along))

    step, clear = 0.5, 1.5                        # points
    for _ in range(60):
        moved = False
        for i, (ta, ua) in enumerate(placed):
            for tb, ub in placed[i + 1:]:
                ba = ta.get_window_extent(r).padded(clear * px_per_pt)
                bb = tb.get_window_extent(r)
                if not ba.overlaps(bb):
                    continue
                ca = ba.get_points().mean(axis=0)
                cb = bb.get_points().mean(axis=0)
                for t, u, sign in ((ta, ua, np.sign(np.dot(ca - cb, ua)) or 1),
                                   (tb, ub, np.sign(np.dot(cb - ca, ub)) or 1)):
                    t.xyann = tuple(np.array(t.xyann) + sign * step * u)
                moved = True
        if not moved:
            break
    return [t for t, _ in placed]
