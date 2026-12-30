"""
Exact decision boundaries of a one-hidden-layer ReLU network on a 2-D slice of its input space.

Based on the idea of SplineCam (Humayun et al., CVPR 2023, https://arxiv.org/abs/2302.12828).
The math and a step by step walkthrough of this code are in decision_boundary_slices.ipynb.
"""
from copy import deepcopy
from pathlib import Path

import plotly.graph_objects as go
import torch as t
from torch.nn import CrossEntropyLoss
from torch.optim import Adam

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

PLOTS_DIR = Path(__file__).parent / "plots"


def flatten_onto(x, a, E):
    """The closest point to x on the plane a + E u."""
    return a + (x - a) @ E @ E.T

def find_plane(frozen, X, y, epochs=15):
    """Find the plane on which the frozen classifier can still read the flattened images."""
    t.manual_seed(1)
    ce_loss = CrossEntropyLoss()
    a = X.mean(dim=0).clone().requires_grad_()
    B = t.linalg.qr(t.randn(784, 2))[0].requires_grad_()
    optim = Adam([dict(params=[B], lr=3e-3), dict(params=[a], lr=1e-2)])
    for _ in range(epochs):
        for idx in t.randperm(len(X)).split(512):
            E = t.linalg.qr(B)[0]                                # keeps the 2 directions perpendicular
            loss = ce_loss(frozen(flatten_onto(X[idx], a, E)), y[idx])
            optim.zero_grad()
            loss.backward()
            optim.step()
    return a.detach(), t.linalg.qr(B)[0].detach()

def clip_polygon(poly, w, c):
    """Keep the part of a convex polygon where w·u + c >= 0."""
    values = poly @ w + c
    kept = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if values[i] >= 0:
            kept.append(poly[i])
        if (values[i] >= 0) != (values[j] >= 0):     # this edge crosses the line
            s = values[i] / (values[i] - values[j])
            kept.append(poly[i] + s * (poly[j] - poly[i]))
    return t.stack(kept) if len(kept) >= 3 else None

def clip_line(point, direction, W, c):
    """Keep the part of the line point + s·direction where W·u + c >= 0 for every row of W."""
    low, high = -float("inf"), float("inf")
    for slope, value in zip((W @ direction).tolist(), (W @ point + c).tolist()):
        if abs(slope) < 1e-12:
            if value < 0:
                return None
        elif slope > 0:
            low = max(low, -value / slope)
        else:
            high = min(high, -value / slope)
    return (point + low * direction, point + high * direction) if low < high else None

def slice_model(frozen, a, E, low, high):
    """Exact linear pieces, class regions and decision boundaries on the plane a + E u."""
    W1, b1, W2, b2 = [p.detach().double() for p in
                      (frozen.linear1.weight, frozen.linear1.bias, frozen.linear2.weight, frozen.linear2.bias)]
    a, E, low, high = a.double(), E.double(), low.double(), high.double()

    # The hidden layer on the plane: W1 x(u) + b1 = A u + d, one line per unit
    A, d = W1 @ E, W1 @ a + b1                                   # (64, 2), (64,)

    box = t.stack([low, t.stack([high[0], low[1]]), high, t.stack([low[0], high[1]])])
    box_W = t.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], dtype=t.float64)
    box_c = t.cat([-low, high])

    # Cut the view along every line. Inside each piece, the same units are on.
    pieces = [box]
    for w, k in zip(A, d):
        pieces = [part for piece in pieces for sign in (1, -1)
                  if (part := clip_polygon(piece, sign * w, sign * k)) is not None]

    regions, boundaries = [], []
    for piece in pieces:
        # The scores are linear inside this piece: z(u) = M u + m
        on = (A @ piece.mean(dim=0) + d > 0).double()
        M, m = W2 @ (on[:, None] * A), W2 @ (on * d) + b2

        # A linear function is largest at a corner, so if z_i < z_j at every corner, i can't win here
        z = piece @ M.T + m
        gap = (z[:, :, None] - z[:, None, :]).max(dim=0).values
        candidates = (gap >= 0).all(dim=1).nonzero().flatten().tolist()

        # Class i wins where z_i - z_j >= 0 for every j
        for i in candidates:
            region = piece
            for j in candidates:
                if j != i and region is not None:
                    region = clip_polygon(region, M[i] - M[j], m[i] - m[j])
            if region is not None:
                regions.append((i, region))

        # Classes i and j meet where z_i = z_j. Keep only the part of that line which is
        # inside this piece, and where no other class has a higher score.
        sign = 2 * on - 1
        for i in candidates:
            for j in candidates:
                if j <= i:
                    continue
                w, k = M[i] - M[j], m[i] - m[j]
                others = [o for o in range(10) if o not in (i, j)]
                segment = clip_line(
                    point=-k * w / (w @ w), direction=t.stack([-w[1], w[0]]) / w.norm(),
                    W=t.cat([box_W, sign[:, None] * A, M[i] - M[others]]),
                    c=t.cat([box_c, sign * d, m[i] - m[others]]),
                )
                if segment is not None:
                    boundaries.append(segment)

    return pieces, regions, boundaries

def check_slice(frozen, a, E, low, high, regions, n=20_000):
    """Compare the exact regions with the model's own predictions at random points of the plane."""
    u = low + t.rand(n, 2) * (high - low)
    exact = t.full((n,), -1)
    for digit, poly in regions:
        edges = poly.roll(-1, dims=0) - poly
        offset = u[:, None].double() - poly[None]
        cross = edges[:, 0] * offset[..., 1] - edges[:, 1] * offset[..., 0]
        exact[(cross >= 0).all(dim=1) | (cross <= 0).all(dim=1)] = digit
    return (exact == frozen(a + u @ E.T).argmax(dim=-1)).double().mean().item()

def label_positions(frozen, a, E, low, high, n=80):
    """For every digit, the point of its region which is furthest from the edges of the region."""
    axes = [t.linspace(low[k], high[k], n) for k in (0, 1)]
    u = t.cartesian_prod(*axes)
    digit = frozen(a + u @ E.T).argmax(dim=-1)
    to_border = t.minimum(u - low, high - u).min(dim=1).values
    spots = {}
    for k in digit.unique().tolist():
        mine = digit == k
        room = t.minimum(t.cdist(u[mine], u[~mine]).min(dim=1).values, to_border[mine])
        spots[k] = u[mine][room.argmax()].tolist()
    return spots

def plot_slice(model, cached, n_points=1000):
    """Draw a slice of a trained DigitClassifier that crosses the regions of all 10 digits."""
    X, y = (t.stack([r["image"] for r in cached["train"]]), t.tensor([r["label"] for r in cached["train"]]))
    X_test, y_test = (t.stack([r["image"] for r in cached["test"]]), t.tensor([r["label"] for r in cached["test"]]))

    # Our trained classifier. Its weights never change from here on.
    frozen = deepcopy(model).cpu().eval().requires_grad_(False)
    full = frozen(X_test).argmax(dim=-1)

    # The PCA plane, for comparison
    t.manual_seed(1)
    pca = frozen(flatten_onto(X_test, X.mean(dim=0), t.pca_lowrank(X, q=2)[2])).argmax(dim=-1)

    a, E = find_plane(frozen, X, y)
    flat = frozen(flatten_onto(X_test, a, E)).argmax(dim=-1)
    points = (X_test - a) @ E

    low, high = points.quantile(0.01, dim=0), points.quantile(0.99, dim=0)
    pad = (high - low) * 0.08
    low, high = low - pad, high + pad
    pieces, regions, boundaries = slice_model(frozen, a, E, low, high)

    print(f"Same prediction after flattening onto the PCA plane: {(pca == full).float().mean():.1%}")
    print(f"Same prediction after flattening onto our plane: {(flat == full).float().mean():.1%}")
    print(f"Correct digit after flattening onto our plane: {(flat == y_test).float().mean():.1%}")
    print(f"Digits with a region in view: {len({digit for digit, _ in regions})}")
    print(f"Linear pieces: {len(pieces)}, boundary segments: {len(boundaries)}")
    print(f"Agreement with the model at 20,000 random points: {check_slice(frozen, a, E, low, high, regions):.2%}")

    def outline(polygons):
        x, y = [], []
        for poly in polygons:
            closed = t.cat([poly, poly[:1]])
            x += [round(v, 3) for v in closed[:, 0].tolist()] + [None]
            y += [round(v, 3) for v in closed[:, 1].tolist()] + [None]
        return dict(x=x, y=y)

    # One muted color per digit. The regions are also labelled, so the color is only a visual aid.
    colors = ["#35607f", "#7a5a34", "#3f7257", "#7c4550", "#5b5288",
              "#6f7038", "#2f7276", "#8a5238", "#4d6b8f", "#70486f"]
    fig = go.Figure()
    for digit in range(10):
        parts = [poly for k, poly in regions if k == digit]
        if parts:
            fig.add_trace(go.Scatter(**outline(parts), mode="lines", fill="toself", fillcolor=colors[digit],
                                     line=dict(color=colors[digit], width=1), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(**outline(pieces), mode="lines", name="A ReLU switches",
                             line=dict(color="rgba(200,196,184,0.18)", width=1), hoverinfo="skip"))

    shown, truth, u = flat[:n_points], y_test[:n_points], points[:n_points]
    for name, mask, marker in [
        ("Correct", shown == truth, dict(color=SITE['bg_secondary'], size=4, opacity=0.6)),
        ("Wrong", shown != truth, dict(color=SITE['text_primary'], size=5, symbol="x-thin", opacity=0.7,
                                       line=dict(color=SITE['text_primary'], width=1))),
    ]:
        fig.add_trace(go.Scatter(
            x=u[mask][:, 0].tolist(), y=u[mask][:, 1].tolist(), mode="markers", name=name, marker=marker,
            customdata=t.stack([truth[mask], shown[mask]], dim=-1).tolist(),
            hovertemplate="a %{customdata[0]}, read as %{customdata[1]}<extra></extra>",
        ))
    fig.add_trace(go.Scatter(**outline([t.stack(s) for s in boundaries]), mode="lines", name="Decision boundary",
                             line=dict(color="#ffffff", width=2.5), hoverinfo="skip"))
    for digit, (px_, py_) in label_positions(frozen, a, E, low, high).items():
        fig.add_annotation(x=px_, y=py_, text=f"<b>{digit}</b>", showarrow=False, opacity=0.9,
                           font=dict(size=15, color="#ffffff"), bgcolor=SITE['bg_secondary'])

    fig.update_layout(
        title=dict(text="A slice of our classifier with all 10 digits", font=dict(color=SITE['text_primary'])),
        paper_bgcolor=SITE['bg_secondary'],
        plot_bgcolor=SITE['bg_secondary'],
        font=dict(color=SITE['text_primary']),
        legend=dict(orientation="h", x=0.5, y=-0.03, xanchor="center", yanchor="top", bgcolor=SITE['border']),
        autosize=True,
        margin=dict(l=20, r=20, t=60, b=60),
    )
    fig.update_xaxes(visible=False, range=[low[0].item(), high[0].item()], constrain="domain")
    fig.update_yaxes(visible=False, range=[low[1].item(), high[1].item()], constrain="domain",
                     scaleanchor="x")                            # same scale on both axes
    fig.write_html(
        PLOTS_DIR / "multiclass_slice.html",
        config=dict(responsive=True, displayModeBar=True),
        include_plotlyjs='cdn',
    )
    fig.show()
