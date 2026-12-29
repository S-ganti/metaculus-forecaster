"""Write a ForecastMap as one self-contained, interactive HTML file."""
import html, json
from dataclasses import asdict
from pathlib import Path

CW, CH, GAPX, GAPY, TOP, SIDE = 208, 164, 34, 92, 28, 76


def layout(m):
    """Rows by distance from the target; within a row, boxes sit near what they feed."""
    out = {n.id: [e for e in m.edges if e.src == n.id] for n in m.nodes}
    depth = {}
    for n in reversed(m.nodes):               # children before parents
        depth[n.id] = max((depth[e.dst] + 1 for e in out[n.id]), default=0)
    rows = {}
    for i, d in depth.items():
        rows.setdefault(d, []).append(i)
    width = 2 * SIDE + max(map(len, rows.values())) * (CW + GAPX) - GAPX
    pos = {}
    for d in sorted(rows):
        near = lambda i: [pos[e.dst][0] for e in out[i] if depth[e.dst] == d - 1] or [width / 2]
        r = sorted(rows[d], key=lambda i: sum(near(i)) / len(near(i)))
        step = (width - 2 * SIDE) / len(r)
        for k, i in enumerate(r):
            pos[i] = (round(SIDE + step * (k + .5) - CW / 2), TOP + d * (CH + GAPY))
    return pos, depth, width, TOP + (max(rows) + 1) * (CH + GAPY) - GAPY + 40


def render(m, path):
    pos, depth, w, h = layout(m)
    nodes = [{**asdict(n), "x": pos[n.id][0], "y": pos[n.id][1]} for n in m.nodes]
    edges = []
    for e in m.edges:
        skip = depth[e.src] - depth[e.dst] > 1      # long arrows run round the outside
        edges.append({**asdict(e), "lane": 0 if not skip else (-1 if pos[e.src][0] + CW / 2 < w / 2 else 1)})
    data = dict(nodes=nodes, edges=edges, target=m.target, w=w, h=h, range=[float(x) for x in m.target_range()],
                note=m.meta.get("note", ""), asof=m.meta.get("asof", ""))
    t = (Path(__file__).parent / "map_template.html").read_text("utf-8")
    t = t.replace("__TITLE__", html.escape(m.title)).replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    Path(path).write_text(t, "utf-8")
    return path
