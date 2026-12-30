"""Export the plots for posts/aimlj-9-permutation-circuit.md in the blog theme.

The experiment itself lives in https://github.com/manavdahra/mech-interp (permutation/).
This script runs the code cells of that notebook, so the numbers always come from there:

    cd notebooks
    uv run --with matplotlib --with ipython python permutation_plots.py ~/workspace/mech-interp/permutation

Add names at the end to export only some of them, e.g. "overview" or "qk ov".
The overview is drawn as an SVG and turned into a PNG with Chrome.
"""
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

EXPERIMENT = Path(sys.argv[1]).expanduser()
PLOTS_DIR = Path(__file__).parent / "plots"
OVERVIEW = Path(__file__).parent.parent / "src/aiml/permutation-circuit/overview.png"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Site color palette (matches the blog theme)
SITE = dict(
    bg_primary='#213636', bg_secondary='#1a2d2d', bg_tertiary='#2a4444', border='#3a5454',
    text_primary='#c8c4b8', text_secondary='#a09890', accent='#bdb76b', olive='#828631',
)
MODEL_COLORS = ['#aaa23c', '#3d95cc', '#c4527c']   # checked for color-blind separation on bg_secondary
SEQUENTIAL = [[0, SITE['bg_primary']], [0.5, '#7d8148'], [1, '#e6df8c']]
DIVERGING = [[0, '#7cc4f0'], [0.25, '#38698a'], [0.5, '#2c3a3a'], [0.75, '#85803f'], [1, '#e6df8c']]
MONO = "JetBrains Mono, monospace"


def run_notebook():
    """run the settings, data, model, training and analysis cells; skip the ones that only draw"""
    cells = json.loads((EXPERIMENT / "permutation_circuit.ipynb").read_text())["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    ns = {"__name__": "permutation"}
    sys.modules["permutation"] = types.ModuleType("permutation")   # needed by @dataclass
    for source in code:
        if "explore(" in source or "def show_pattern" in source:
            continue
        source = source.replace("show_arcs(18)\nshow_arcs(19)", "")
        # the notebook saves its own figures; don't touch them
        source = source.replace('FIGURES = Path("figures"); FIGURES.mkdir(exist_ok=True)', "")
        exec(source, ns)
        ns["save_and_show"] = lambda name: ns["plt"].close("all")
    return types.SimpleNamespace(**ns)


def save(fig, name, title, **layout):
    fig.update_layout(
        title=dict(text=title, font=dict(color=SITE['text_primary'], size=16)),
        paper_bgcolor=SITE['bg_secondary'], plot_bgcolor=SITE['bg_primary'],
        font=dict(color=SITE['text_primary'], family="Inter, sans-serif"),
        autosize=True, **{"margin": dict(l=60, r=20, t=80, b=60), **layout},
    )
    fig.update_xaxes(color=SITE['text_secondary'], gridcolor=SITE['border'], zeroline=False)
    fig.update_yaxes(color=SITE['text_secondary'], gridcolor=SITE['border'], zeroline=False)
    fig.update_annotations(font_color=SITE['text_primary'])
    path = PLOTS_DIR / f"permutation_{name}.html"
    fig.write_html(path, config=dict(responsive=True, displayModeBar=False), include_plotlyjs='cdn')
    # the default white page background shows around the plot while it loads
    page = path.read_text().replace("<body>", f'<body style="margin:0; background:{SITE["bg_secondary"]}">', 1)
    path.write_text(page)


LEGEND = dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom")


def tokens(nb, word=None):
    return nb.decode(nb.make_sequences(nb.encode(word or nb.WORD))[0]).replace(" ", "_")


def plot_loss(nb):
    fig = go.Figure()
    for i, losses in enumerate(nb.curves):
        fig.add_trace(go.Scatter(x=list(range(1, len(losses) + 1)), y=np.round(losses, 4), mode="lines",
                                 name=f"Model {i + 1}", line=dict(color=MODEL_COLORS[i], width=2)))
    fig.update_xaxes(title="Step"); fig.update_yaxes(title="Loss", rangemode="tozero")
    save(fig, "loss", "Training loss", legend=LEGEND, hovermode="x unified",
         hoverlabel=dict(bgcolor=SITE['bg_tertiary']))


def plot_arcs(nb, target=18, min_weight=0.03):
    text = tokens(nb)
    fig = make_subplots(rows=3, cols=1, vertical_spacing=0.09, subplot_titles=[f"Model {i + 1}" for i in range(3)])
    for i, m in enumerate(nb.models):
        row = nb.attention(m)[target - 1]
        for j in range(target):
            w = row[j].item()
            if w < min_weight:
                continue
            t = np.linspace(0, np.pi, 60)
            mid, r = (j + target) / 2, (target - j) / 2
            fig.add_trace(go.Scatter(x=mid + r * np.cos(t), y=0.55 + 1.5 * np.sin(t) * (r / 7) ** 0.6, mode="lines",
                                     line=dict(color=SITE['accent'], width=1 + 5 * w), opacity=0.4 + 0.6 * w,
                                     hoverinfo="skip"), row=i + 1, col=1)
            fig.add_annotation(x=j, y=-0.85, text=f"{w:.0%}", showarrow=False, font_size=11, row=i + 1, col=1)
        fig.add_trace(go.Scatter(
            x=list(range(target + 1)), y=[0] * (target + 1), mode="text",
            text=list(text[:target]) + [f"<b>{text[target]}</b>"],
            textfont=dict(family=MONO, size=16, color=[SITE['text_primary']] * target + [SITE['accent']]),
            customdata=[f"{row[j].item():.1%}" for j in range(target)] + ["being predicted"],
            hovertemplate="position %{x}: %{customdata}<extra></extra>"), row=i + 1, col=1)
    fig.update_xaxes(visible=False, range=[-0.7, target + 0.7]); fig.update_yaxes(visible=False, range=[-1.2, 2.3])
    for i in range(3):
        fig.layout.annotations[i].update(x=0, xanchor="left", font_size=13)
    save(fig, "arcs", "Where does each model look to predict the last letter?", showlegend=False,
         margin=dict(l=20, r=20, t=80, b=10))


def token_axis(text, first, last):
    return dict(tickvals=list(range(first, last)), ticktext=list(text[first:last]),
                tickfont=dict(family=MONO, size=10), tickangle=0, showgrid=False)


def plot_pattern(nb, upto=42):
    text = tokens(nb)
    A = nb.attention(nb.models[0])[nb.FIRST:upto, :upto].numpy()
    fig = go.Figure(go.Heatmap(
        z=np.round(A, 3), x=list(range(upto)), y=list(range(nb.FIRST + 1, upto + 1)),
        customdata=[[f"predicting {text[p]} (position {p}), looking at {text[j]} (position {j})" for j in range(upto)]
                    for p in range(nb.FIRST + 1, upto + 1)],
        hovertemplate="%{customdata}: %{z:.0%}<extra></extra>", colorscale=SEQUENTIAL, zmin=0, zmax=1,
        xgap=1, ygap=1, colorbar=dict(title="Attention", tickformat=".0%", thickness=12, len=0.6)))
    fig.update_xaxes(title="Token being looked at ( _ is a space )", **token_axis(text, 0, upto))
    fig.update_yaxes(title="Token being predicted", autorange="reversed", **token_axis(text, nb.FIRST + 1, upto + 1))
    save(fig, "pattern", "Attention pattern of Model 1")


def plot_qk(nb, upto=27):
    text = tokens(nb)
    by_position, by_letter = nb.qk_circuit(nb.models[0])
    by_position = by_position[nb.FIRST:upto, :upto].numpy()
    by_letter = by_letter.numpy()
    k = float(np.nanmax(np.abs(by_position)))
    letters = list(nb.CHARS[3:])
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12, subplot_titles=("By position", "By letter"))
    fig.add_trace(go.Heatmap(
        z=np.where(np.isnan(by_position), None, np.round(by_position, 2)),
        x=list(range(upto)), y=list(range(nb.FIRST + 1, upto + 1)), coloraxis="coloraxis", hoverongaps=False,
        hovertemplate="predicting position %{y}, looking at position %{x}: %{z:.1f}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Heatmap(
        z=np.round(by_letter, 2), x=list(range(len(letters))), y=list(range(len(letters))), coloraxis="coloraxis",
        customdata=[[f"from {a}, looking at {b}" for b in letters] for a in letters],
        hovertemplate="%{customdata}: %{z:.1f}<extra></extra>"), row=1, col=2)
    fig.update_xaxes(title="Token being looked at", row=1, col=1, **token_axis(text, 0, upto))
    fig.update_yaxes(title="Token being predicted", autorange="reversed", row=1, col=1,
                     **token_axis(text, nb.FIRST + 1, upto + 1))
    ticks = dict(tickvals=list(range(0, len(letters), 10)), ticktext=letters[::10], showgrid=False,
                 tickfont=dict(family=MONO, size=10))
    fig.update_xaxes(title="Letter being looked at", row=1, col=2, **ticks)
    fig.update_yaxes(title="Letter it looks from", autorange="reversed", title_standoff=4, row=1, col=2, **ticks)
    save(fig, "qk", "What decides where the head looks? (Model 1)",
         coloraxis=dict(colorscale=DIVERGING, cmin=-k, cmax=k, colorbar=dict(title="Score", thickness=12, len=0.7)))


def plot_ov(nb):
    letters = list(nb.CHARS[3:])
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.05, subplot_titles=[f"Model {i + 1}" for i in range(3)])
    ovs = [nb.ov_circuit(m)[3:, 3:].numpy() for m in nb.models]
    k = float(max(np.abs(o).max() for o in ovs))
    ticks = dict(tickvals=list(range(0, len(letters), 10)), ticktext=letters[::10], showgrid=False,
                 tickfont=dict(family=MONO, size=10))
    for i, ov in enumerate(ovs):
        fig.add_trace(go.Heatmap(
            z=np.round(ov, 2), coloraxis="coloraxis",
            customdata=[[f"looks at {a}, writes {b}" for b in letters] for a in letters],
            hovertemplate="%{customdata}: %{z:.1f}<extra></extra>"), row=1, col=i + 1)
        fig.update_xaxes(title="Letter it writes", row=1, col=i + 1, **ticks)
        fig.update_yaxes(autorange="reversed", showticklabels=i == 0, row=1, col=i + 1, **ticks)
    fig.update_yaxes(title="Letter being looked at", row=1, col=1)
    save(fig, "ov", "What does the head write when it looks at a letter?",
         coloraxis=dict(colorscale=DIVERGING, cmin=-k, cmax=k, colorbar=dict(title="Score", thickness=12, len=0.8)))


def plot_fourier(nb):
    fig = go.Figure()
    for i, m in enumerate(nb.models):
        period, power = nb.spectrum(m.W_pos.weight)
        fig.add_trace(go.Scatter(x=np.round(period, 2), y=np.round(power.astype(float), 4), mode="lines",
                                 name=f"Model {i + 1}", line=dict(color=MODEL_COLORS[i], width=2),
                                 hovertemplate="period %{x}: %{y:.1%}"))
    fig.add_hline(y=1 / len(power), line=dict(color=SITE['text_secondary'], width=1, dash="dash"),
                  annotation_text="no pattern at all", annotation_position="top right", annotation_font_size=11)
    fig.update_xaxes(title="Period (tokens)", type="log", tickvals=[2, 2.5, 5, 10, 30, 60],
                     ticktext=["2", "2.5", "5", "10", "30", "60"])
    fig.update_yaxes(title="Share of the total", tickformat=".0%", rangemode="tozero")
    save(fig, "fourier", "Repeating patterns in the position embeddings", legend=LEGEND)


EXPLORER_THEME = f"""<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=JetBrains+Mono&display=swap" rel="stylesheet">
<style>
  body {{ margin: 0; background: {SITE['bg_secondary']}; }}
  .explorer {{ background: {SITE['bg_secondary']}; color: {SITE['text_primary']}; border: 0; border-radius: 0; font-family: Inter, sans-serif; }}
  .explorer .help {{ color: {SITE['text_secondary']}; }}
  .explorer .drawing {{ scrollbar-color: {SITE['border']} {SITE['bg_secondary']}; }}
  .explorer button {{ background: {SITE['bg_tertiary']}; color: {SITE['text_primary']}; border-color: {SITE['border']}; font-family: inherit; }}
  .explorer button[aria-pressed="true"] {{ background: {SITE['accent']}; border-color: {SITE['accent']}; color: {SITE['bg_primary']}; }}
  .explorer .arrow {{ stroke: {SITE['accent']}; }}
  .explorer .arrow-tip {{ fill: {SITE['accent']}; }}
  .explorer .weight {{ fill: {SITE['text_secondary']}; }}
  .explorer .token rect {{ fill: {SITE['bg_tertiary']}; }}
  .explorer .token text {{ fill: {SITE['text_primary']}; font-family: {MONO}; }}
  .explorer .token.selected rect {{ fill: {SITE['accent']}; }}
  .explorer .token.selected text {{ fill: {SITE['bg_primary']}; }}
  .explorer .token.future text {{ fill: #78877f; }}
</style>
"""


def export_explorer(nb):
    sys.path.insert(0, str(EXPERIMENT))
    from explorer import explore
    path = PLOTS_DIR / "permutation_explorer.html"
    explore({f"Model {i + 1}": m for i, m in enumerate(nb.models)},
            {w: nb.make_sequences(nb.encode(w))[0][:42] for w in ("abcd", "wxyz")},
            nb.CHARS, "Where does the head look?", start=18, save_to=path)
    page = path.read_text()
    path.write_text(page.replace('<div class="explorer"', EXPLORER_THEME + '<div class="explorer"', 1))


def svg_text(x, y, text, size=20, color=SITE['text_primary'], anchor="middle", mono=False, weight=400):
    """text may use _{...} for subscripts and ^T for a transpose"""
    parts, small = text.replace("^T", "\0^T\0").replace("_{", "\0_").replace("}", "\0").split("\0"), size * 0.68
    spans = ""
    for part in parts:
        if part[:1] in ("_", "^") and len(part) > 1:
            dy = size * (0.22 if part[0] == "_" else -0.38)
            spans += f'<tspan font-size="{small:.1f}" dy="{dy:.1f}">{part[1:]}</tspan><tspan dy="{-dy:.1f}">&#8203;</tspan>'
        else:
            spans += part.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    family = MONO if mono else "Inter, sans-serif"
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}">{spans}</text>')


def svg_box(x, y, w, h, fill=SITE['bg_tertiary'], stroke=SITE['border'], width=1.5, rx=8):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'


def svg_arrow(*points, color=SITE['accent']):
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.5" marker-end="url(#tip)"/>'


def svg_heatmap(z, x0, y0, w, h):
    """cells colored with the diverging scale, symmetric around 0"""
    stops = [(p, [int(c[i:i + 2], 16) for i in (1, 3, 5)]) for p, c in DIVERGING]
    k, cw, ch = np.nanmax(np.abs(z)), w / z.shape[1], h / z.shape[0]
    out = svg_box(x0, y0, w, h, fill=SITE['bg_primary'], stroke="none", rx=0)
    for (i, j), v in np.ndenumerate(z):
        if np.isnan(v):
            continue
        rgb = [np.interp((v / k + 1) / 2, [p for p, _ in stops], [c[n] for _, c in stops]) for n in range(3)]
        out += (f'<rect x="{x0 + j * cw:.2f}" y="{y0 + i * ch:.2f}" width="{cw + 0.3:.2f}" height="{ch + 0.3:.2f}" '
                f'fill="rgb({",".join(f"{c:.0f}" for c in rgb)})"/>')
    return out


def panel_transformer(x):
    """the parts of the model, from tokens to the next letter"""
    cx, stream, muted = x + 210, x + 62, SITE['text_secondary']
    return "".join([
        svg_text(cx, 122, "> abcd abdc acbd a?", 21, mono=True),
        svg_arrow((cx, 136), (cx, 162)),
        svg_box(x + 30, 166, 360, 72),
        svg_text(cx, 196, "Embedding", 20, weight=600),
        svg_text(cx, 224, "token W_{E}  +  position W_{pos}", 18, muted),
        # the residual stream goes around the head
        svg_arrow((stream, 238), (stream, 505), (cx - 22, 505), color=muted),
        svg_text(stream - 12, 372, "skip", 16, muted, anchor="end"),
        svg_arrow((cx + 30, 238), (cx + 30, 266)),
        svg_box(x + 90, 270, 300, 186, fill=SITE['bg_primary'], stroke=SITE['accent'], width=2),
        svg_text(cx + 30, 300, "Attention head", 20, SITE['accent'], weight=600),
        svg_box(x + 106, 318, 128, 120), svg_box(x + 246, 318, 128, 120),
        svg_text(x + 170, 352, "QK", 24, weight=600), svg_text(x + 310, 352, "OV", 24, weight=600),
        svg_text(x + 170, 386, "where", 18, muted), svg_text(x + 170, 410, "to look", 18, muted),
        svg_text(x + 310, 386, "what", 18, muted), svg_text(x + 310, 410, "to write", 18, muted),
        svg_arrow((cx + 70, 456), (cx + 70, 505), (cx + 22, 505)),
        f'<circle cx="{cx}" cy="505" r="17" fill="{SITE["bg_tertiary"]}" stroke="{SITE["accent"]}" stroke-width="2"/>',
        svg_text(cx, 513, "+", 24, SITE['accent']),
        svg_arrow((cx, 522), (cx, 546)),
        svg_box(x + 30, 550, 360, 48),
        svg_text(cx, 581, "Unembedding W_{U}", 20, weight=600),
        svg_arrow((cx, 598), (cx, 622)),
        svg_text(cx, 650, "c", 26, SITE['accent'], mono=True, weight=600),
    ])


def color_key(x):
    return svg_text(x + 210, 668, "yellow: higher score, blue: lower score", 16, SITE['text_secondary'])


def highlight(x, y, w, h):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="#ffffff" stroke-width="2"/>'


def panel_qk(nb, x, target=18, source=10, upto=21):
    """scores by position of Model 1, with the example of the post marked"""
    z = nb.qk_circuit(nb.models[0])[0][nb.FIRST:upto, :upto].numpy()
    text, row = tokens(nb), target - 1 - nb.FIRST
    assert np.nanargmax(z[row]) == source      # the figure says that this is where the head looks
    x0, y0, w, h = x + 62, 176, 330, 370
    cw, ch = w / z.shape[1], h / z.shape[0]
    out = svg_text(x + 210, 122, "W_{pos} W_{Q}^T W_{K} W_{pos}^T", 21) + svg_heatmap(z, x0, y0, w, h)
    out += svg_text(x0 + w / 2, 160, "Token being looked at", 16, SITE['text_secondary'])
    out += "".join(svg_text(x0 + (j + 0.5) * cw, y0 + h + 17, text[j], 15, mono=True,
                            color=SITE['accent'] if j == source else SITE['text_secondary'],
                            weight=700 if j == source else 400) for j in range(upto))
    out += "".join(svg_text(x0 - 12, y0 + (i + 0.5) * ch + 5, text[i + nb.FIRST + 1], 15, mono=True,
                            color=SITE['accent'] if i == row else SITE['text_secondary'],
                            weight=700 if i == row else 400) for i in range(len(z)))
    out += (f'<g transform="translate({x + 28},{y0 + h / 2}) rotate(-90)">'
            + svg_text(0, 0, "Token being predicted", 16, SITE['text_secondary']) + "</g>")
    out += highlight(x0 + source * cw, y0 + row * ch, cw, ch)
    out += svg_text(x + 210, 608, "To predict this c, the highest", 19)
    return out + svg_text(x + 210, 634, f"score is at position {source}", 19) + color_key(x)


def panel_ov(nb, x, letter="c", n=26):
    """how much looking at a letter pushes the model to write each letter (a to z)"""
    z = nb.ov_circuit(nb.models[0])[3:3 + n, 3:3 + n].numpy()
    letters, row = nb.CHARS[3:3 + n], nb.CHARS.index(letter) - 3
    assert (z.argmax(1) == np.arange(n)).all()
    x0, y0, w, h = x + 62, 176, 330, 370
    cw, ch = w / n, h / n
    out = svg_text(x + 210, 122, "W_{U} W_{O} W_{V} W_{E}^T", 21) + svg_heatmap(z, x0, y0, w, h)
    out += svg_text(x0 + w / 2, 160, "Letter it writes", 16, SITE['text_secondary'])
    for i, a in enumerate(letters):
        style = dict(mono=True, color=SITE['accent'] if i == row else SITE['text_secondary'], weight=700 if i == row else 400)
        out += svg_text(x0 + (i + 0.5) * cw, y0 + h + 17, a, 14, **style)
        out += svg_text(x0 - 12, y0 + (i + 0.5) * ch + 4, a, 14, **style)
    out += (f'<g transform="translate({x + 28},{y0 + h / 2}) rotate(-90)">'
            + svg_text(0, 0, "Letter being looked at", 16, SITE['text_secondary']) + "</g>")
    out += highlight(x0 + row * cw, y0 + row * ch, cw, ch)
    out += svg_text(x + 210, 608, "The diagonal means: whatever", 19)
    return out + svg_text(x + 210, 634, "I look at, I write", 19) + color_key(x)


def panel_steps(x):
    """the flowchart: what happens when the model fills in one letter"""
    steps = [("Fill in the ?", "abcd abdc acbd a?", True), ("QK: where do I look?", "at position 10", False),
             ("What is there?", "abdc  → c", True), ("OV: what do I write?", "a copy of it", False), ("Next letter", "c", True)]
    out, y = "", 108
    for i, (head, body, mono) in enumerate(steps):
        circuit = head[:2] in ("QK", "OV")
        out += svg_box(x + 40, y, 340, 80, stroke=SITE['accent'] if circuit else SITE['border'], width=2)
        out += svg_text(x + 210, y + 32, head, 20, SITE['accent'] if circuit else SITE['text_primary'], weight=600)
        out += svg_text(x + 210, y + 62, body, 19, mono=mono)
        if i < len(steps) - 1:
            out += svg_arrow((x + 210, y + 80), (x + 210, y + 113))
        y += 117
    return out


def export_overview(nb):
    width, height, panel, gap = 1800, 720, 420, 24
    titles = ("The transformer", "QK: where to look", "OV: what to write", "How it picks a letter")
    draw = (panel_transformer, lambda x: panel_qk(nb, x), lambda x: panel_ov(nb, x), panel_steps)
    body = ""
    for i, (title, content) in enumerate(zip(titles, draw)):
        x = gap + i * (panel + gap)
        body += svg_box(x, 24, panel, height - 48, fill=SITE['bg_secondary'], rx=12)
        body += svg_text(x + 24, 68, title, 25, SITE['accent'], anchor="start", weight=700) + content(x)
    page = f"""<!DOCTYPE html><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400;700&display=block" rel="stylesheet">
<body style="margin:0"><svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" style="display:block;background:{SITE['bg_primary']}">
<defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" orient="auto">
<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>{body}</svg></body>"""
    OVERVIEW.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "overview.html").write_text(page)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={tmp}/chrome", "--hide-scrollbars",
                        "--force-device-scale-factor=2", f"--window-size={width},{height}", "--virtual-time-budget=5000",
                        f"--screenshot={OVERVIEW.resolve()}", f"file://{tmp}/overview.html"], check=True, capture_output=True)


EXPORTS = dict(loss=plot_loss, arcs=plot_arcs, pattern=plot_pattern, qk=plot_qk, ov=plot_ov, fourier=plot_fourier,
               explorer=export_explorer, overview=export_overview)

if __name__ == "__main__":
    names = sys.argv[2:] or list(EXPORTS)
    exports = [EXPORTS[name] for name in names]     # fail on a wrong name before the training starts
    nb = run_notebook()
    for name, export in zip(names, exports):
        export(nb)
        print("exported", name)
