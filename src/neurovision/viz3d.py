"""3D surface reconstruction (marching cubes) and slice overlays with Plotly.

Coordinates: arrays are RAS, so x = left->right, y = posterior->anterior, z = inferior->superior.
Meshes are returned in millimetres (voxel index * spacing).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from .constants import SUBREGION_COLORS
from .labels import enforce_hierarchy, regions_to_subregions


def mask_to_mesh(mask: np.ndarray, spacing=(1.0, 1.0, 1.0), smooth_sigma: float = 1.0,
                 step_size: int = 1):
    """Binary mask -> (verts_mm (N,3), faces (M,3)) or None if the mask is empty/too small."""
    mask = np.asarray(mask).astype(bool)
    if not mask.any():
        return None
    idx = np.argwhere(mask)
    pad = int(np.ceil(3 * smooth_sigma)) + 2
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + 1 + pad, mask.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    vol = mask[sl].astype(np.float32)
    # zero-pad one voxel so surfaces are closed at the crop border
    vol = np.pad(vol, 1)
    if smooth_sigma > 0:
        vol = ndi.gaussian_filter(vol, smooth_sigma)
    if vol.max() <= 0.5:
        return None
    try:
        verts, faces, _, _ = measure.marching_cubes(vol, level=0.5, spacing=tuple(spacing),
                                                    step_size=step_size, allow_degenerate=False)
    except (ValueError, RuntimeError):
        return None
    verts = verts + (lo - 1) * np.asarray(spacing)
    return verts.astype(np.float32), faces.astype(np.int32)


def export_obj(meshes: dict[str, tuple], path: str | Path) -> Path:
    """Write meshes (name -> (verts, faces)) to a Wavefront OBJ file with one object per name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    offset = 1
    with open(path, "w") as f:
        for name, mesh in meshes.items():
            if mesh is None:
                continue
            v, faces = mesh
            f.write(f"o {name}\n")
            for p in v:
                f.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
            for t in faces + offset:
                f.write(f"f {t[0]} {t[1]} {t[2]}\n")
            offset += len(v)
    return path


def build_meshes(regions: np.ndarray, spacing, smooth_sigma: float = 1.0) -> dict:
    sub = regions_to_subregions(enforce_hierarchy(regions))
    return {k: mask_to_mesh(m, spacing, smooth_sigma) for k, m in sub.items()}


def build_3d_figure(regions: np.ndarray, spacing, brain_mask: np.ndarray | None = None,
                    show_brain: bool = True, show: tuple[str, ...] = ("NCR", "ED", "ET"),
                    opacities: dict | None = None, smooth_sigma: float = 1.0, title: str = ""):
    import plotly.graph_objects as go

    op = {"NCR": 0.9, "ED": 0.25, "ET": 0.95}
    op.update(opacities or {})
    fig = go.Figure()
    if show_brain and brain_mask is not None and brain_mask.any():
        m = mask_to_mesh(brain_mask, spacing, smooth_sigma=2.0, step_size=3)
        if m is not None:
            v, f = m
            fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                    color="#9aa0a6", opacity=0.07, name="Brain (context)",
                                    hoverinfo="skip", showlegend=True))
    meshes = build_meshes(regions, spacing, smooth_sigma)
    for name in show:
        m = meshes.get(name)
        if m is None:
            continue
        v, f = m
        fig.add_trace(go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                color=SUBREGION_COLORS[name], opacity=op[name], flatshading=True,
                                name=name, showlegend=True, hoverinfo="name",
                                lighting=dict(ambient=0.5, diffuse=0.8, specular=0.2)))
    fig.update_layout(
        title=title, height=650, margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(xaxis_title="x (mm, L→R)", yaxis_title="y (mm, P→A)", zaxis_title="z (mm, I→S)",
                   aspectmode="data"),
        legend=dict(itemsizing="constant"),
    )
    return fig


def _slice(vol, axis, idx):
    return np.take(vol, int(idx), axis=axis).T   # first remaining axis -> horizontal


def _display_range(img):
    nz = img[img != 0]
    if nz.size == 0:
        return -1.0, 1.0
    return float(np.percentile(nz, 1)), float(np.percentile(nz, 99))


def _overlay_traces(label_regions, axis, idx, opacity, prefix=""):
    import plotly.graph_objects as go

    traces = []
    sub = regions_to_subregions(enforce_hierarchy(label_regions))
    for name in ("ED", "NCR", "ET"):
        sl = _slice(sub[name], axis, idx)
        if not sl.any():
            continue
        z = np.where(sl, 1.0, np.nan)
        traces.append(go.Heatmap(z=z, showscale=False, opacity=opacity, hoverinfo="skip",
                                 colorscale=[[0, SUBREGION_COLORS[name]], [1, SUBREGION_COLORS[name]]],
                                 name=f"{prefix}{name}"))
    return traces


def slice_figure(image: np.ndarray, regions: np.ndarray | None, axis: int, index: int,
                 spacing=(1.0, 1.0, 1.0), overlay_opacity: float = 0.5, title: str = ""):
    """Single-plane view: image (H,W,D) with optional region overlay (3,H,W,D)."""
    import plotly.graph_objects as go

    zmin, zmax = _display_range(image)
    fig = go.Figure(go.Heatmap(z=_slice(image, axis, index), colorscale="gray", zmin=zmin, zmax=zmax,
                               showscale=False, hoverinfo="skip"))
    if regions is not None:
        for t in _overlay_traces(regions, axis, index, overlay_opacity):
            fig.add_trace(t)
    horiz, vert = [a for a in range(3) if a != axis]
    fig.update_layout(title=title, height=560, margin=dict(l=0, r=0, t=40, b=0),
                      xaxis=dict(visible=False),
                      yaxis=dict(visible=False, scaleanchor="x", scaleratio=spacing[vert] / spacing[horiz]))
    return fig


def ortho_figure(image: np.ndarray, regions: np.ndarray | None, center: tuple[int, int, int],
                 spacing=(1.0, 1.0, 1.0), overlay_opacity: float = 0.5, heat: np.ndarray | None = None):
    """Sagittal / coronal / axial panels through `center` (voxel indices).

    If `heat` (H,W,D in [0,1]) is given, it is drawn as a translucent heat map instead of the
    region overlay (used for Grad-CAM).
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    names = ["Sagittal", "Coronal", "Axial"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=names, horizontal_spacing=0.02)
    zmin, zmax = _display_range(image)
    for col, axis in enumerate((0, 1, 2), start=1):
        fig.add_trace(go.Heatmap(z=_slice(image, axis, center[axis]), colorscale="gray",
                                 zmin=zmin, zmax=zmax, showscale=False, hoverinfo="skip"), row=1, col=col)
        if heat is not None:
            h = _slice(heat, axis, center[axis])
            fig.add_trace(go.Heatmap(z=np.where(h > 0.05, h, np.nan), colorscale="Jet", zmin=0, zmax=1,
                                     opacity=0.55, showscale=(col == 3), hoverinfo="skip",
                                     colorbar=dict(title="CAM", len=0.8)), row=1, col=col)
        elif regions is not None:
            for t in _overlay_traces(regions, axis, center[axis], overlay_opacity):
                fig.add_trace(t, row=1, col=col)
        horiz, vert = [a for a in range(3) if a != axis]
        fig.update_xaxes(visible=False, row=1, col=col)
        fig.update_yaxes(visible=False, row=1, col=col,
                         scaleanchor=f"x{col if col > 1 else ''}", scaleratio=spacing[vert] / spacing[horiz])
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=40, b=0), showlegend=False)
    return fig
