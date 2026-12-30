"""
Plots for hidden_neurons.ipynb. The calculations are in the notebook, this file only draws them.
"""
from pathlib import Path

import plotly.graph_objects as go
import torch as t
from plotly.subplots import make_subplots

# Site color palette (matches the blog theme)
SITE = dict(
    bg_primary   = '#213636',
    bg_secondary = '#1a2d2d',
    bg_tertiary  = '#2a4444',
    border       = '#3a5454',
    text_primary = '#c8c4b8',
    text_secondary = '#a09890',
    accent       = '#bdb76b',
    olive        = '#828631',
)
# Blue is negative, yellow is positive, and 0 fades into the background
DIVERGING = [[0, '#7cc4f0'], [0.25, '#38698a'], [0.5, '#2c3a3a'], [0.75, '#85803f'], [1, '#e6df8c']]
FOR, AGAINST = '#bdb76b', '#5da9d6'

PLOTS_DIR = Path(__file__).parent / "plots"


def save_and_show(fig, name, title, **layout):
    fig.update_layout(
        title=dict(text=title, font=dict(color=SITE['text_primary'])),
        paper_bgcolor=SITE['bg_secondary'],
        plot_bgcolor=SITE['bg_secondary'],
        font=dict(color=SITE['text_primary']),
        autosize=True,
        showlegend=False,
        **layout,
    )
    fig.write_html(
        PLOTS_DIR / f"{name}.html",
        config=dict(responsive=True, displayModeBar=False),
        include_plotlyjs='cdn',
    )
    fig.show()

def plot_neuron_weights(W1, push, on_rate, order, columns=8, limit=0.15):
    """Draw the 784 input weights of every hidden neuron as a 28x28 image, all in one big heatmap."""
    size, gap_x, gap_y = 28, 3, 10                               # gap_y leaves room for the labels
    rows = -(-len(order) // columns)
    canvas = t.full((rows * (size + gap_y), columns * (size + gap_x)), float("nan"))
    centers_x, centers_y, hover = [], [], []

    fig = go.Figure()
    for n, u in enumerate(order):
        top, left = n // columns * (size + gap_y) + gap_y, n % columns * (size + gap_x)
        canvas[top:top + size, left:left + size] = W1[u].reshape(size, size)

        ranked = push[u].argsort(descending=True).tolist()
        centers_x.append(left + size / 2)
        centers_y.append(top + size / 2)
        hover.append(f"<b>Neuron {u}</b><br>pushes most for: {ranked[0]}, {ranked[1]}"
                     f"<br>pushes most against: {ranked[-1]}, {ranked[-2]}"
                     f"<br>on for {on_rate[u]:.0%} of the test images")
        fig.add_annotation(x=left + size / 2, y=top - 1, text=f"{u} → {ranked[0]}", showarrow=False,
                           yanchor="bottom", borderpad=0, font=dict(size=10, color=SITE['text_secondary']))

    fig.add_trace(go.Heatmap(z=canvas.numpy(), colorscale=DIVERGING, zmin=-limit, zmax=limit,
                             showscale=False, hoverinfo="skip"))
    # Invisible markers, so that hovering anywhere on an image describes its neuron
    fig.add_trace(go.Scatter(x=centers_x, y=centers_y, mode="markers", text=hover,
                             marker=dict(size=50, symbol="square", opacity=0),
                             hovertemplate="%{text}<extra></extra>"))
    fig.update_xaxes(visible=False, constrain="domain", range=[-1, canvas.shape[1] - gap_x])
    fig.update_yaxes(visible=False, constrain="domain", range=[canvas.shape[0], 0], scaleanchor="x")
    save_and_show(fig, "neurons_weights", "What each hidden neuron looks for",
                  margin=dict(l=10, r=10, t=50, b=10))

def plot_push_and_ablation(push, change, order, push_limit=0.3, change_limit=3):
    """Compare what the weights say about each neuron with what happens when we switch it off."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
        subplot_titles=("Weights: push for each digit",
                        "Ablation: change in accuracy"),
    )
    neurons, digits = [str(u) for u in order], [str(d) for d in range(10)]
    fig.add_trace(go.Heatmap(
        z=push[order].T.numpy(), x=neurons, y=digits, coloraxis="coloraxis", xgap=1, ygap=1,
        hovertemplate="neuron %{x}, digit %{y}<br>push: %{z:+.2f}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Heatmap(
        z=100 * change[order].T.numpy(), x=neurons, y=digits, coloraxis="coloraxis2", xgap=1, ygap=1,
        hovertemplate="without neuron %{x}, accuracy on digit %{y}:<br>%{z:+.1f} points<extra></extra>",
    ), row=2, col=1)
    fig.update_xaxes(type="category", showgrid=False, ticks="", tickfont=dict(size=8),
                     tickangle=-90, color=SITE['text_secondary'])
    fig.update_xaxes(title="Hidden neuron", dtick=1, row=2, col=1)
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False, ticks="", dtick=1,
                     tickfont=dict(size=10), title="Digit", color=SITE['text_secondary'])
    fig.update_annotations(font=dict(size=13, color=SITE['text_primary']))
    bar = dict(thickness=10, len=0.42, x=1.01, tickfont=dict(size=10))
    save_and_show(
        fig, "neurons_ablation", "Switching off one neuron at a time",
        margin=dict(l=50, r=20, t=90, b=60),
        coloraxis=dict(colorscale=DIVERGING, cmin=-push_limit, cmax=push_limit,
                       colorbar=dict(y=0.79, **bar)),
        coloraxis2=dict(colorscale=DIVERGING, cmin=-change_limit, cmax=change_limit,
                        colorbar=dict(y=0.21, tickvals=[-change_limit, 0, change_limit],
                                        ticktext=[f"≤ -{change_limit} pts", "0", f"≥ +{change_limit} pts"], **bar)),
    )

def plot_trace(ink, weights, contribution, neuron, first, second, name, title, top=9):
    """The image, what it does to one neuron, and how much every neuron favours the first digit over the second."""
    fig = make_subplots(
        rows=2, cols=3, row_heights=[0.5, 0.5], vertical_spacing=0.14, horizontal_spacing=0.03,
        specs=[[{}, {}, {}], [{"colspan": 3}, None, None]],
        subplot_titles=("Image", f"Neuron {neuron}", "Ink × weights",
                        f"How much each neuron favours {first} over {second}"),
    )
    evidence = ink * weights
    for col, (z, scale, limits) in enumerate([
        (ink, "gray_r", (0, ink.max().item())),
        (weights, DIVERGING, (-0.15, 0.15)),
        (evidence, DIVERGING, (-0.4, 0.4)),
    ], start=1):
        fig.add_trace(go.Heatmap(z=z.reshape(28, 28).numpy(), colorscale=scale, zmin=limits[0], zmax=limits[1],
                                 showscale=False, hoverinfo="skip"), row=1, col=col)
        fig.update_xaxes(visible=False, constrain="domain", row=1, col=col)
        fig.update_yaxes(visible=False, autorange="reversed", constrain="domain",
                         scaleanchor=f"x{col if col > 1 else ''}", row=1, col=col)

    size = contribution.abs()
    size[neuron] = float("inf")                                  # always show the neuron from the top row
    largest = size.argsort(descending=True)[:top]
    largest = largest[contribution[largest].argsort(descending=True)]
    values = contribution[largest].tolist() + [(contribution.sum() - contribution[largest].sum()).item()]
    names = [str(u) for u in largest.tolist()] + ["all others"]
    fig.add_trace(go.Bar(
        x=names, y=values, marker=dict(color=[FOR if v > 0 else AGAINST for v in values], cornerradius=4),
        text=[f"{v:+.1f}" for v in values], textposition="outside", cliponaxis=False, width=0.6,
        textfont=dict(color=SITE['text_primary'], size=11),
        hovertemplate="neuron %{x}: %{y:+.2f}<extra></extra>",
    ), row=2, col=1)
    fig.update_xaxes(type="category", title="Hidden neuron", color=SITE['text_secondary'], showgrid=False,
                     row=2, col=1)
    fig.update_yaxes(title="Score", range=[-4, 4], color=SITE['text_secondary'], gridcolor=SITE['border'],
                     zerolinecolor=SITE['text_secondary'], zerolinewidth=1, row=2, col=1)
    fig.update_annotations(font=dict(size=13, color=SITE['text_primary']))
    save_and_show(fig, name, title, margin=dict(l=60, r=20, t=90, b=60))

def plot_weight_decay(before, after, neurons):
    """The input weights of the same neurons, trained with a small and with a strong weight decay."""
    fig = make_subplots(rows=2, cols=len(neurons), horizontal_spacing=0.01, vertical_spacing=0.06,
                        subplot_titles=[f"#{u}" for u in neurons],
                        row_titles=["Decay 0.01", "Decay 1.0"])
    for row, W in enumerate([before, after], start=1):
        limit = W.abs().quantile(0.99).item()                    # each row has its own scale
        for col, u in enumerate(neurons, start=1):
            n = (row - 1) * len(neurons) + col
            fig.add_trace(go.Heatmap(z=W[u].reshape(28, 28).numpy(), colorscale=DIVERGING, zmin=-limit, zmax=limit,
                                     showscale=False, hoverinfo="skip"), row=row, col=col)
            fig.update_xaxes(visible=False, constrain="domain", row=row, col=col)
            fig.update_yaxes(visible=False, autorange="reversed", constrain="domain",
                             scaleanchor=f"x{n if n > 1 else ''}", row=row, col=col)
    fig.update_annotations(font=dict(size=11, color=SITE['text_primary']))
    save_and_show(fig, "neurons_weight_decay", "Same neurons, two weight decays",
                  margin=dict(l=10, r=30, t=80, b=10))

def plot_shift(shifts, accuracy):
    """Accuracy of every model when the digits are moved by a few pixels."""
    fig = go.Figure()
    for (name, values), color in zip(accuracy.items(), [AGAINST, FOR]):
        fig.add_trace(go.Scatter(x=shifts, y=values, mode="lines+markers", name=name,
                                 line=dict(color=color, width=2), marker=dict(size=8),
                                 hovertemplate=name + "<br>shifted by %{x} px: %{y:.1%}<extra></extra>"))
        fig.add_annotation(x=shifts[-2], y=values[-2], text=f"{name}: {values[-2]:.0%}", showarrow=False,
                           xanchor="right", yanchor="top", xshift=-8, yshift=-4,
                           font=dict(size=12, color=SITE['text_primary']))
    fig.update_xaxes(title="Shift (pixels)", dtick=1, zeroline=False, color=SITE['text_secondary'], gridcolor=SITE['border'])
    fig.update_yaxes(title="Test accuracy", tickformat=".0%", range=[0, 1.05], color=SITE['text_secondary'],
                     gridcolor=SITE['border'], zeroline=False)
    save_and_show(fig, "neurons_shift", "What if the digits move a little?", margin=dict(l=70, r=20, t=60, b=60))

def plot_feature_maps(image, filters, maps):
    """The first filters of a CNN, and where each of them responds in one image."""
    n = len(filters)
    fig = make_subplots(rows=2, cols=n + 1, horizontal_spacing=0.01, vertical_spacing=0.08,
                        subplot_titles=["Image"] + [f"Filter {k}" for k in range(n)],
                        specs=[[{}] * (n + 1), [None] + [{}] * n])
    limit = filters.abs().max().item()
    axis = 0
    for row, tiles in enumerate([[image, *filters], [None, *maps]], start=1):
        for col, z in enumerate(tiles, start=1):
            if z is None:
                continue
            axis += 1
            if col == 1:
                style = dict(colorscale="gray_r")
            elif row == 1:
                style = dict(colorscale=DIVERGING, zmin=-limit, zmax=limit)
            else:
                style = dict(colorscale=[[0, DIVERGING[2][1]], [0.5, DIVERGING[3][1]], [1, DIVERGING[4][1]]],
                             zmin=0, zmax=maps.max().item())
            fig.add_trace(go.Heatmap(z=z.numpy(), showscale=False, hoverinfo="skip", **style), row=row, col=col)
            fig.update_xaxes(visible=False, constrain="domain", row=row, col=col)
            fig.update_yaxes(visible=False, autorange="reversed", constrain="domain",
                             scaleanchor=f"x{axis if axis > 1 else ''}", row=row, col=col)
    fig.update_annotations(font=dict(size=11, color=SITE['text_primary']))
    save_and_show(fig, "neurons_feature_maps", "Filters of the CNN, and where they respond",
                  margin=dict(l=10, r=10, t=80, b=10))
