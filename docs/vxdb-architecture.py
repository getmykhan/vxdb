#!/usr/bin/env python3
"""Generate the README architecture diagram: docs/vxdb-architecture.svg and a 2x .png.

    python3 docs/vxdb-architecture.py

Stdlib only. It fetches Geist and Geist Mono from Google Fonts and embeds them in the
SVG, so the file renders the same everywhere. The PNG export needs Chrome or Chromium
(set CHROME=/path/to/chrome if it is not found). Edit the content lists below when the
architecture changes, rerun, and open the PNG to check nothing overlaps.
"""
import html
import pathlib

DOCS = pathlib.Path(__file__).resolve().parent


def e(s):
    return html.escape(str(s), quote=True)


# ---- shared content -------------------------------------------------------
ACCESS = [
    dict(title="Agent working memory", via="vxdb.agent", code="scratch(embed)",
         note="ephemeral; save() keeps facts", down="in-process", imp="from vxdb.agent import scratch",
         short="scratch, save() keeps facts"),
    dict(title="Embedded", via="import vxdb", code="PyO3 extension",
         note="zero-copy, <1 µs overhead", down="FFI", imp="import vxdb",
         short="PyO3, zero-copy, <1 µs"),
    dict(title="REST server", via="HTTP client", code="Axum, async",
         note="multi-client, persists with --path", down="async request", imp="HTTP client",
         short="Axum, async, --path persists"),
]
CORE = [("HNSW index", "approximate ANN"), ("Flat index", "exact search"),
        ("BM25 index", "full-text keywords"), ("SIMD distance", "cosine · L2 · dot"),
        ("Hybrid search", "rank fusion, RRF k=60"), ("Metadata filter", "10 operators")]
HYB = 4
STORE = [("mmap vectors", "vectors.vex", "cyl"), ("SQLite", "store.db, metadata", "cyl"),
         ("Write-ahead log", "vxdb.wal", "doc"), ("Saved indexes", "index.vxs, text.vxs", "doc")]
FACTS = [("1.5 MB", "native wheel"), ("0", "Python dependencies"), ("<10 ms", "to start")]
TAG = "The vector database that fits in your pocket. Fast enough to be memory in the loop."
PERSIST = "persist: Database(path=...) · vxdb-server --path · wm.save(path)"
MINT = '<stop offset="0" stop-color="#3ce6ac"/><stop offset="1" stop-color="#00e3ff"/>'


# ---- primitives -----------------------------------------------------------
def T(x, y, s, size, fill, fam, w=400, anchor="start", ls=None):
    a = f' letter-spacing="{ls}"' if ls is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" '
            f'font-weight="{w}" fill="{fill}" text-anchor="{anchor}"{a}>{e(s)}</text>')


def R(x, y, w, h, rx=0, fill="none", stroke=None, sw=1, filt=None, dash=None):
    s = f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}"'
    if stroke:
        s += f' stroke="{stroke}" stroke-width="{sw}"'
    if dash:
        s += f' stroke-dasharray="{dash}"'
    if filt:
        s += f' filter="url(#{filt})"'
    return s + "/>"


def P(d, stroke, sw=1, dash=None, end=None):
    s = (f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
         f'stroke-linecap="round" stroke-linejoin="round"')
    if dash:
        s += f' stroke-dasharray="{dash}"'
    if end:
        s += f' marker-end="url(#{end})"'
    return s + "/>"


def pill(cx, cy, s, size, fam, fg, bg, stroke=None, rx=None, cw=0.6, padx=7):
    w, h = len(s) * size * cw + 2 * padx, size + 9
    return R(cx - w / 2, cy - h / 2, w, h, h / 2 if rx is None else rx, bg, stroke) + \
        T(cx, cy + size * 0.36, s, size, fg, fam, 400, "middle")


def marker(mid, color, size=7):
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="{size}" '
            f'markerHeight="{size}" orient="auto" markerUnits="userSpaceOnUse">'
            f'<path d="M1.5,1.5 L8.5,5 L1.5,8.5" fill="none" stroke="{color}" stroke-width="1.6" '
            f'stroke-linecap="round" stroke-linejoin="round"/></marker>')


def CYL(x, y, w, h, fill, stroke, sw=1, ry=10, filt=None):
    f = f' filter="url(#{filt})"' if filt else ""
    d = f"M{x},{y + ry} V{y + h - ry} A{w / 2},{ry} 0 0 0 {x + w},{y + h - ry} V{y + ry} A{w / 2},{ry} 0 0 0 {x},{y + ry} Z"
    return (f'<g{f}><path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<ellipse cx="{x + w / 2}" cy="{y + ry}" rx="{w / 2}" ry="{ry}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/></g>')


def DOC(x, y, w, h, fill, stroke, sw=1, rx=6, filt=None, wave=7):
    f = f' filter="url(#{filt})"' if filt else ""
    d = (f"M{x + rx},{y} H{x + w - rx} Q{x + w},{y} {x + w},{y + rx} V{y + h - wave} "
         f"C{x + w * 0.72},{y + h + wave} {x + w * 0.28},{y + h - 3 * wave} {x},{y + h - wave} "
         f"V{y + rx} Q{x},{y} {x + rx},{y} Z")
    return f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{f}/>'


def facts(x, y, v, l, size, vc, lc, fam, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" fill="{lc}" '
            f'text-anchor="{anchor}"><tspan font-weight="600" fill="{vc}">{e(v)}</tspan>&#160;{e(l)}</text>')


def svg(w, h, bg, defs, body, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{e(label)}"><defs>{"".join(defs)}</defs>'
            f'<rect width="{w}" height="{h}" fill="{bg}"/>{"".join(body)}</svg>')


def title(x, y, size, ink, sec, fam, anchor="start", ls=-1):
    return (f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" font-weight="600" '
            f'fill="{ink}" text-anchor="{anchor}" letter-spacing="{ls}">vxdb<tspan font-weight="400" '
            f'fill="{sec}">&#160;architecture</tspan></text>')


# ---- A: Studio (HyperFrames light) ----------------------------------------
def A():
    W, H = 1200, 940
    S, M = "Geist, 'Inter Tight', system-ui, sans-serif", "'Geist Mono', ui-monospace, monospace"
    bg, card, panel, bd, strong = "#f6f5f1", "#ffffff", "#efeee8", "#e3e2dc", "#cfcec8"
    ink, sec, mut, line = "#0a0a0a", "#6b6b6b", "#9a9a97", "#bdbcb6"
    defs = [f'<linearGradient id="A_g" x1="0" y1="0" x2="1" y2="1">{MINT}</linearGradient>',
            '<filter id="A_sh" x="-10%" y="-20%" width="120%" height="160%">'
            '<feDropShadow dx="0" dy="1" stdDeviation="1.2" flood-color="#3d3a2e" flood-opacity="0.07"/>'
            '<feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#3d3a2e" flood-opacity="0.05"/></filter>',
            marker("A_m", line)]
    b = [title(64, 96, 40, ink, sec, S, ls=-1.2), T(64, 130, TAG, 16, sec, S)]
    X0, X1, CX = 232, 1136, 684

    def gl(y, s):
        return T(64, y, s, 11, mut, M, 500, ls=1.4)

    ay, ah, aw = 184, 56, 300
    b += [R(CX - aw / 2, ay, aw, ah, 10, card, bd, 1, "A_sh"),
          T(CX, ay + 35, "Your Python code", 16, ink, S, 500, "middle"), gl(ay + 33, "APPLICATION")]
    cy0, ch, cw, gap = 316, 96, 284, 26
    xs = [X0 + i * (cw + gap) for i in range(3)]
    cxs = [x + cw / 2 for x in xs]
    for cx in cxs:
        b.append(P(f"M{CX},{ay + ah} V262 H{cx} V{cy0 - 1}", line, 1, end="A_m"))
    for x, cx, a in zip(xs, cxs, ACCESS):
        b += [pill(cx, 289, a["via"], 11, M, sec, bg, bd),
              R(x, cy0, cw, ch, 10, card, bd, 1, "A_sh"),
              T(x + 20, cy0 + 33, a["title"], 15, ink, S, 600),
              T(x + 20, cy0 + 56, a["code"], 12, sec, M),
              T(x + 20, cy0 + 77, a["note"], 12.5, mut, S)]
    b.append(gl(cy0 + 52, "ACCESS"))
    py, ph = 464, 240
    for cx, a in zip(cxs, ACCESS):
        b += [P(f"M{cx},{cy0 + ch} V{py - 1}", line, 1, end="A_m"),
              pill(cx, (cy0 + ch + py) / 2, a["down"], 11, M, sec, bg, bd)]
    b += [R(X0, py, X1 - X0, ph, 16, panel, bd),
          T(X0 + 24, py + 36, "Rust core engine", 15, ink, S, 600),
          T(X1 - 24, py + 36, "pure Rust hot path, zero GIL contention", 12, sec, M, anchor="end")]
    nw, nh, ng = 274, 70, 17
    for i, (t, s) in enumerate(CORE):
        x, y = X0 + 24 + (i % 3) * (nw + ng), py + 60 + (i // 3) * 86
        b.append(R(x, y, nw, nh, 10, "#f1fcf7", "url(#A_g)", 1.6, "A_sh") if i == HYB
                 else R(x, y, nw, nh, 10, card, bd, 1, "A_sh"))
        b += [T(x + 18, y + 30, t, 14.5, ink, S, 600), T(x + 18, y + 51, s, 12, sec, M)]
    b.append(gl(py + ph / 2 + 4, "RUST CORE"))
    sy, sh, sw_, sg, by, n = 778, 84, 190, 48, 742, len(STORE)
    sxs = [CX - (n * sw_ + (n - 1) * sg) / 2 + i * (sw_ + sg) for i in range(n)]
    scx = [x + sw_ / 2 for x in sxs]
    b += [P(f"M{CX},{py + ph} V{by}", line, 1, "4 4"), P(f"M{scx[0]},{by} H{scx[-1]}", line, 1, "4 4")]
    b += [P(f"M{cx},{by} V{sy - 1}", line, 1, "4 4", end="A_m") for cx in scx]
    b.append(pill(CX, 721, PERSIST, 11, M, sec, bg, bd))
    for (t, s, k), x in zip(STORE, sxs):
        b.append(CYL(x, sy, sw_, sh, card, strong, 1, 10, "A_sh") if k == "cyl"
                 else DOC(x, sy, sw_, sh, card, strong, 1, 8, "A_sh"))
        b += [T(x + sw_ / 2, sy + 50, t, 14.5, ink, S, 600, "middle"),
              T(x + sw_ / 2, sy + 68, s, 11.5, sec, M, anchor="middle")]
    b += [gl(sy + 46, "STORAGE"), P(f"M{X0},874 H{X1}", bd, 1)]
    b += [facts(x, 906, v, l, 14, ink, sec, S) for (v, l), x in zip(FACTS, (X0, X0 + 250, X0 + 560))]
    return svg(W, H, bg, defs, b, "vxdb architecture, studio direction")



# ---- build ----------------------------------------------------------------
FONT_CSS = ("https://fonts.googleapis.com/css2?family=Geist:wght@400..600"
            "&family=Geist+Mono:wght@400..500&display=swap")
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"


def embedded_fonts():
    """Latin-subset @font-face rules with the woff2 files inlined as data URIs."""
    import base64
    import re
    import urllib.request

    def get(url):
        return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30).read()

    css = get(FONT_CSS).decode()
    rules = re.findall(r"/\* latin \*/\s*(@font-face \{.*?\})", css, re.S)
    assert len(rules) == 2, f"expected Geist + Geist Mono latin rules, got {len(rules)}"
    out = []
    for rule in rules:
        url = re.search(r"url\((https://[^)]+)\)", rule).group(1)
        data = base64.b64encode(get(url)).decode()
        out.append(rule.replace(url, f"data:font/woff2;base64,{data}"))
    return "".join(out)


def chrome():
    import os
    import shutil
    for c in (os.environ.get("CHROME"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")):
        if c and os.path.exists(c):
            return c
    raise SystemExit("Chrome not found; set CHROME=/path/to/chrome")


def build():
    import subprocess
    import tempfile
    s = A().replace("<defs>", f"<defs><style>{embedded_fonts()}</style>", 1)
    svg_path, png_path = DOCS / "vxdb-architecture.svg", DOCS / "vxdb-architecture.png"
    svg_path.write_text(s)
    png_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as profile:  # own profile: a running Chrome holds the default one
        # Chrome on macOS can exit 2 from a teardown watchdog after writing the file; check the file instead.
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                        f"--user-data-dir={profile}", "--force-device-scale-factor=2", "--window-size=1200,940",
                        f"--screenshot={png_path}", svg_path.as_uri()],
                       capture_output=True, timeout=120)
    if not png_path.exists():
        raise SystemExit("Chrome did not write the PNG")
    print(f"wrote {svg_path.name} ({svg_path.stat().st_size // 1024} KB), {png_path.name} ({png_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build()
