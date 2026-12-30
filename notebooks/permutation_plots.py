"""Export the plots for posts/permutation-circuit.md in the blog theme.

The experiment itself lives in https://github.com/manavdahra/mech-interp (permutation/).
This script runs the code cells of that notebook, so the numbers always come from there:

    cd notebooks
    uv run --with matplotlib --with ipython python permutation_plots.py ~/workspace/mech-interp/permutation
"""
import json
import sys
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


if __name__ == "__main__":
    nb = run_notebook()
    for export in (plot_loss, plot_arcs, plot_pattern, plot_qk, plot_ov, plot_fourier, export_explorer):
        export(nb)
        print("exported", export.__name__)
