"""Export a Result to CSV, Excel, JSON or PDF."""
import csv
import json
import math
import time
from xml.sax.saxutils import escape

import numpy as np

COLORS = ["#2a78d6", "#eb6834", "#1baa7f", "#8a5cd6", "#c9425b", "#8a8d91"]


def _clean(x):
    return [None if not math.isfinite(v) else v for v in np.ravel(x).tolist()]


def to_json(res, info, path):
    d = dict(program="SSL", exported=time.strftime("%Y-%m-%d %H:%M:%S"), task=info["title"], parameters=info["params"],
             metrics={k: dict(value=v if math.isfinite(v) else None, unit=u) for k, (v, u) in res.metrics.items()}, notes=res.notes,
             plots=[dict(title=p["title"], x_label=p["x"], y_label=p["y"],
                         curves=[dict(name=n, x=_clean(a), y=_clean(b)) for n, a, b in p["curves"]]) for p in res.plots],
             images=[dict(title=i["title"], shape=i["data"].shape, data=_clean(i["data"])) for i in res.images])
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(d, fh, allow_nan=False)


def to_csv(res, info, path):
    """One long table: section, item, x, y or value, unit."""
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "series", "x", "value", "unit"])
        for k, v in info["params"].items():
            w.writerow(["parameter", k, "", v, ""])
        for k, (v, u) in res.metrics.items():
            w.writerow(["metric", k, "", repr(v), u])
        for p in res.plots:
            for n, a, b in p["curves"]:
                w.writerows([p["title"], n, repr(float(x)), repr(float(y)), p["y"]] for x, y in zip(a, b))


def to_excel(res, info, path):
    from openpyxl import Workbook
    from openpyxl.chart import Reference, ScatterChart, Series
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    bold = Font(bold=True)
    ws.append([info["title"]])
    ws["A1"].font = Font(bold=True, size=14)
    ws.append([])
    for head, rows in (("Result", [(k, v if math.isfinite(v) else "n/a", u) for k, (v, u) in res.metrics.items()]),
                       ("Parameter", [(k, v, "") for k, v in info["params"].items()]), ("Note", [(n,) for n in res.notes])):
        if rows:
            ws.append([head, "Value", "Unit"] if len(rows[0]) > 1 else [head])
            for c in ws[ws.max_row]:
                c.font = bold
            for r in rows:
                ws.append(r)
            ws.append([])
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width, ws.column_dimensions["C"].width = 58, 18, 24
    for i, p in enumerate(res.plots, 1):
        s = wb.create_sheet(f"Plot {i}")
        s.append([p["title"]])
        s["A1"].font = bold
        ch = ScatterChart()
        ch.title, ch.x_axis.title, ch.y_axis.title, ch.width, ch.height = p["title"], p["x"], p["y"], 22, 12
        ch.x_axis.delete = ch.y_axis.delete = False
        for j, (n, a, b) in enumerate(p["curves"]):
            c = 2 * j + 1
            s.cell(2, c, f"{n}: {p['x']}").font = bold
            s.cell(2, c + 1, n).font = bold
            for k, (x, y) in enumerate(zip(_clean(a), _clean(b)), 3):
                s.cell(k, c, x)
                s.cell(k, c + 1, y)
            end = len(a) + 2
            q = Series(Reference(s, min_col=c + 1, min_row=2, max_row=end), Reference(s, min_col=c, min_row=3, max_row=end), title_from_data=True)
            q.smooth = False
            if "(points)" in n:
                q.marker.symbol = "circle"
                q.graphicalProperties.line.noFill = True
            ch.series.append(q)
        s.add_chart(ch, s.cell(3, 2 * len(p["curves"]) + 2).coordinate)
    wb.save(path)


def _chart(p, width=480, height=230):
    from reportlab.graphics.charts.legends import Legend
    from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, Rect, String
    from reportlab.lib.colors import HexColor
    d = Drawing(width, height)
    L, B, R, T = 52, 34, width - 8, height - 34
    xs = np.concatenate([a for _, a, _ in p["curves"]])
    ys = np.concatenate([b for _, _, b in p["curves"]])
    ok = np.isfinite(xs) & np.isfinite(ys)
    if not ok.any():
        return d
    bar = p["style"] == "bar"
    x0, x1, y0, y1 = xs[ok].min(), xs[ok].max(), ys[ok].min(), ys[ok].max()
    if bar or p["style"] == "step":
        y0, y1 = min(0, y0), max(0, y1)
    if bar:
        x0, x1 = x0 - 0.5, x1 + 0.5
    x1, y1 = x1 if x1 > x0 else x0 + 1, y1 if y1 > y0 else y0 + 1
    X, Y = lambda x: L + (x - x0) / (x1 - x0) * (R - L), lambda y: B + (y - y0) / (y1 - y0) * (T - B)

    def ticks(a, b):
        s = 10 ** math.floor(math.log10((b - a) / 4))
        s *= next(k for k in (1, 2, 5, 10) if (b - a) / (s * k) <= 6)
        return [k * s for k in range(math.ceil(a / s - 1e-9), math.floor(b / s + 1e-9) + 1)]
    grey = HexColor("#dddddd")
    for v in ticks(y0, y1):
        d.add(Line(L, Y(v), R, Y(v), strokeColor=grey, strokeWidth=0.5))
        d.add(String(L - 4, Y(v) - 3, f"{v:.4g}", fontSize=7, textAnchor="end"))
    for v in ticks(x0, x1):
        d.add(String(X(v), B - 10, f"{v:.4g}", fontSize=7, textAnchor="middle"))
    d.add(String((L + R) / 2, 6, p["x"][:110], fontSize=7.5, textAnchor="middle"))
    d.add(String(L, height - 9, p["y"], fontSize=7.5))
    lx = L
    for i, (n, a, b) in enumerate(p["curves"]):
        col = HexColor(COLORS[i % len(COLORS)])
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        if bar:
            w = 0.7 / len(p["curves"])
            for x, y in zip(a, b):
                xa = X(x - 0.35 + i * w)
                d.add(Rect(xa, min(Y(0), Y(y)), X(x - 0.35 + (i + 1) * w) - xa - 1, abs(Y(y) - Y(0)), fillColor=col, strokeColor=None))
        elif "(points)" in n:
            for x, y in zip(a, b):
                d.add(Circle(X(x), Y(y), 1.8, fillColor=col, strokeColor=None))
        else:
            k = max(1, len(a) // 1500)
            if p["style"] == "step":
                a, b, k = np.repeat(a, 2)[1:], np.repeat(b, 2)[:-1], 1
            pts = np.stack([X(a[::k]), Y(b[::k])], 1).ravel().tolist()
            if len(pts) >= 4:
                d.add(PolyLine(pts, strokeColor=col, strokeWidth=1.1))
        d.add(Rect(lx, height - 23, 8, 6, fillColor=col, strokeColor=None))
        d.add(String(lx + 11, height - 23, n, fontSize=7.5))
        lx += 22 + 4.1 * len(n)
    return d


def colormap(z):
    """Viridis-like RGB picture (uint8) with NaN shown white."""
    pts = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)
    lo, hi = np.nanmin(z), np.nanmax(z)
    t = np.nan_to_num((z - lo) / ((hi - lo) or 1))
    rgb = np.stack([np.interp(t, np.linspace(0, 1, 5), pts[:, k]) for k in range(3)], -1)
    rgb[~np.isfinite(z)] = 255
    return rgb.astype(np.uint8)


def to_pdf(res, info, path):
    import io
    from PIL import Image as PIm
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    st = getSampleStyleSheet()
    body, small = st["BodyText"], st["BodyText"].clone("s", fontSize=8, leading=10)
    P = lambda s, style=small: Paragraph(escape(str(s)), style)
    fl = [P(info["title"], st["Title"]), P(f"SSL result, exported {time.strftime('%Y-%m-%d %H:%M')}", body)]

    def table(rows, widths):
        t = Table([[P(c) for c in r] for r in rows], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ecf3")), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.lightgrey),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        return t
    fl += [P("Results", st["Heading2"]), table([("Quantity", "Value", "Unit")] + [(k, f"{v:.5g}", u) for k, (v, u) in res.metrics.items()], [290, 80, 110])]
    if res.notes:
        fl += [P("Notes", st["Heading2"])] + [P(n, body) for n in res.notes]
    for p in res.plots:
        fl.append(KeepTogether([P(p["title"], st["Heading3"]), _chart(p), Spacer(1, 8)]))
    for i in res.images:
        z = i["data"][::-1]
        b = io.BytesIO()
        PIm.fromarray(colormap(z)).save(b, "PNG")
        b.seek(0)
        h, w = z.shape
        s = min(480 / w, 300 / h)
        fl.append(KeepTogether([P(i["title"], st["Heading3"]), Image(b, w * s, h * s),
                                P(f"Colour scale from {np.nanmin(z):.4g} (dark) to {np.nanmax(z):.4g} (yellow)")]))
    fl += [P("Parameters", st["Heading2"]), table([("Parameter", "Value")] + list(info["params"].items()), [290, 190])]
    SimpleDocTemplate(str(path), pagesize=A4, title=info["title"], leftMargin=55, rightMargin=55, topMargin=50, bottomMargin=50).build(fl)


WRITERS = {".csv": to_csv, ".xlsx": to_excel, ".json": to_json, ".pdf": to_pdf}
