"""NeuroVision AI - interactive Streamlit dashboard.

Run:  streamlit run app/dashboard.py
Research use only; not a medical device.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from neurovision.constants import DISCLAIMER, MODALITIES, REGIONS, SUBREGION_COLORS
from neurovision.inference import Predictor
from neurovision.io import nifti_bytes
from neurovision.metrics import evaluate_regions
from neurovision.viz3d import build_3d_figure, build_meshes, export_obj, ortho_figure, slice_figure
from neurovision.volumetrics import compute_volumetrics, volumetrics_dataframe

st.set_page_config(page_title="NeuroVision AI", page_icon="🧠", layout="wide")
st.title("🧠 NeuroVision AI")
st.caption("Multimodal brain MRI analysis and 3D tumor reconstruction")
st.warning(DISCLAIMER)


@st.cache_resource(show_spinner="Loading model…")
def get_predictor(ckpt: str, device: str) -> Predictor:
    return Predictor(ckpt, device)


def _save_upload(upload, tmpdir: Path, stem: str) -> str:
    suffix = ".nii.gz" if upload.name.lower().endswith(".gz") else ".nii"
    p = tmpdir / f"{stem}{suffix}"
    p.write_bytes(upload.getbuffer())
    return str(p)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Model")
    ckpt_dir = st.text_input("Checkpoint folder", "runs")
    ckpts = sorted(Path(ckpt_dir).glob("**/*.pt")) if Path(ckpt_dir).exists() else []
    ckpt = st.selectbox("Checkpoint", [str(c) for c in ckpts]) if ckpts else None
    if not ckpt:
        ckpt = st.text_input("…or path to a checkpoint (.pt)", "")
    device = st.selectbox("Device", ["auto", "cpu", "cuda"])
    st.header("Inference")
    threshold = st.slider("Probability threshold", 0.1, 0.9, 0.5, 0.05)
    overlap = st.slider("Sliding-window overlap", 0.1, 0.75, 0.5, 0.05)
    min_vox = st.number_input("Remove tumor components smaller than (voxels)", 0, 5000, 0, 50)

# ------------------------------------------------------------------ input
st.subheader("1 · Input")
src = st.radio("Source", ["Upload NIfTI files", "Case from splits.json"], horizontal=True)
paths: dict[str, str] = {}
label_path = None
case_id = "uploaded_case"

if src == "Upload NIfTI files":
    st.caption("Co-registered, skull-stripped volumes of identical shape (BraTS-style). "
               "Upload as many modalities as you have; missing ones are zero-filled.")
    if "tmpdir" not in st.session_state:
        st.session_state.tmpdir = tempfile.mkdtemp(prefix="neurovision_")
    tmp = Path(st.session_state.tmpdir)
    cols = st.columns(4)
    for col, m in zip(cols, MODALITIES):
        up = col.file_uploader(m.upper(), type=["nii", "gz"], key=f"up_{m}")
        if up:
            paths[m] = _save_upload(up, tmp, m)
    gt_up = st.file_uploader("Optional: ground-truth segmentation (same label scheme as the model)",
                             type=["nii", "gz"], key="up_gt")
    if gt_up:
        label_path = _save_upload(gt_up, tmp, "gt")
else:
    sp = st.text_input("Splits file", "data/splits.json")
    if Path(sp).exists():
        splits = json.loads(Path(sp).read_text())
        split = st.selectbox("Split", ["val", "test", "train"])
        ids = [c["id"] for c in splits[split]]
        if ids:
            case_id = st.selectbox("Case", ids)
            case = next(c for c in splits[split] if c["id"] == case_id)
            paths = dict(case["images"])
            label_path = case["label"]
    else:
        st.info("Run `nv-prepare` first to create the splits file.")

run = st.button("▶ Run analysis", type="primary", disabled=not (ckpt and paths))

if run:
    try:
        predictor = get_predictor(ckpt, device)
        with st.spinner("Running sliding-window inference…"):
            res = predictor.predict(paths, label_path=label_path, case_id=case_id, threshold=threshold,
                                    overlap=overlap, min_component_voxels=int(min_vox))
        brain = (res.image != 0).any(0)
        st.session_state.update(
            res=res, brain=brain,
            vol=compute_volumetrics(res.regions, res.spacing, res.affine, brain),
            cam=None, ablation=None, predictor=predictor)
    except Exception as e:  # surface errors in the UI instead of a stack trace
        st.error(f"Analysis failed: {e}")

res = st.session_state.get("res")
if res is None:
    st.stop()

for w in res.warnings:
    st.warning(w)
vol = st.session_state["vol"]
brain = st.session_state["brain"]

t_view, t_3d, t_vol, t_met, t_xai, t_exp = st.tabs(
    ["Slice viewer", "3D tumor", "Volumetrics", "Metrics", "Explainability", "Export"])

# ------------------------------------------------------------------ slices
with t_view:
    c1, c2, c3, c4 = st.columns(4)
    mod = c1.selectbox("Modality", res.modalities, index=min(1, len(res.modalities) - 1))
    plane = c2.selectbox("Plane", ["Axial", "Coronal", "Sagittal"])
    axis = {"Sagittal": 0, "Coronal": 1, "Axial": 2}[plane]
    show_seg = c3.checkbox("Show prediction", True)
    alpha = c4.slider("Overlay opacity", 0.1, 1.0, 0.5)
    n = res.image.shape[1:][axis]
    default = int(np.argwhere(res.regions[1])[:, axis].mean()) if res.regions[1].any() else n // 2
    idx = st.slider("Slice", 0, n - 1, default)
    st.plotly_chart(slice_figure(res.image[res.modalities.index(mod)], res.regions if show_seg else None,
                                 axis, idx, res.spacing, alpha, f"{mod.upper()} · {plane} · {idx}"),
                    use_container_width=True)
    st.caption("Legend: red = necrotic/non-enhancing core, green = edema, yellow = enhancing tumor.")

# ------------------------------------------------------------------ 3D
with t_3d:
    if not res.regions[1].any():
        st.info("No tumor predicted for this case at the current threshold.")
    else:
        c1, c2, c3 = st.columns(3)
        show_brain = c1.checkbox("Brain context surface", True)
        parts = c2.multiselect("Sub-regions", ["NCR", "ED", "ET"], ["NCR", "ED", "ET"])
        smooth = c3.slider("Surface smoothing (σ, voxels)", 0.0, 2.0, 1.0, 0.25)
        with st.spinner("Extracting surfaces…"):
            fig3d = build_3d_figure(res.regions, res.spacing, brain, show_brain, tuple(parts),
                                    smooth_sigma=smooth, title=res.case_id)
        st.plotly_chart(fig3d, use_container_width=True)
        st.session_state["fig3d_html"] = fig3d.to_html(include_plotlyjs="cdn")

# ------------------------------------------------------------------ volumetrics
with t_vol:
    df = volumetrics_dataframe(vol)
    a, b = st.columns([3, 2])
    a.dataframe(df, use_container_width=True, hide_index=True)
    sub = df[df["region"].isin(["NCR", "ED", "ET"])]
    if sub["volume_mL"].sum() > 0:
        b.plotly_chart(px.pie(sub, names="region", values="volume_mL", hole=0.4, color="region",
                              color_discrete_map=SUBREGION_COLORS, title="Sub-region composition"),
                       use_container_width=True)
    comp = vol["composition"]
    st.write({k: (None if v is None else round(v, 3)) for k, v in comp.items()})
    lat = vol["laterality_approx"]
    if lat["left_fraction"] is not None:
        st.caption(f"Approximate laterality (bounding-box midline heuristic): "
                   f"left {lat['left_fraction']:.0%} / right {lat['right_fraction']:.0%}")
    if vol["lesions"]:
        st.markdown("**Connected lesions (whole-tumor components)**")
        st.dataframe(pd.DataFrame([{
            "lesion": r["lesion_id"], "volume_mL": round(r["volume_ml"], 3),
            "NCR %": round(100 * r["NCR_fraction"], 1), "ED %": round(100 * r["ED_fraction"], 1),
            "ET %": round(100 * r["ET_fraction"], 1),
            "extent_mm (x,y,z)": [round(v, 1) for v in r["extent_mm_xyz"]]} for r in vol["lesions"]]),
            use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ metrics
with t_met:
    if res.gt_regions is None:
        st.info("Provide a ground-truth segmentation to compute Dice, IoU, precision, recall and Hausdorff.")
    else:
        m = evaluate_regions(res.regions, res.gt_regions, res.spacing)
        mdf = pd.DataFrame(m).T[["dice", "iou", "precision", "recall", "hd", "hd95"]].round(4)
        mdf.index.name = "region"
        st.dataframe(mdf, use_container_width=True)
        st.caption("HD / HD95 in mm; NaN if exactly one of prediction/ground truth is empty.")

# ------------------------------------------------------------------ explainability
with t_xai:
    st.markdown("**Seg-Grad-CAM** highlights decoder activations that drive a region's prediction. "
                "**Modality ablation** measures how much the prediction changes when one sequence is removed. "
                "Both describe *model behaviour*, not clinical or biological causality.")
    region = st.selectbox("Region", list(REGIONS), index=1)
    c1, c2 = st.columns(2)
    if c1.button("Compute Seg-Grad-CAM"):
        if not res.regions[REGIONS.index(region)].any():
            st.info("The selected region is empty in the prediction.")
        else:
            from neurovision.explain import explain_region
            p = st.session_state["predictor"]
            with st.spinner("Computing Seg-Grad-CAM…"):
                st.session_state["cam"] = (region, explain_region(
                    p.model, res.image, res.regions, region, p.roi, p.device))
    if c2.button("Compute modality ablation"):
        from neurovision.explain import modality_ablation
        p = st.session_state["predictor"]
        with st.spinner("Ablating modalities…"):
            st.session_state["ablation"] = modality_ablation(
                p.model, res.image, res.regions, res.modalities, p.roi, p.device, res.spacing)
    cam = st.session_state.get("cam")
    if cam is not None:
        cam_region, cam_vol = cam
        centre = tuple(int(v) for v in np.argwhere(res.regions[REGIONS.index(cam_region)]).mean(0))
        bg = res.image[res.modalities.index("flair") if "flair" in res.modalities else 0]
        st.plotly_chart(ortho_figure(bg, None, centre, res.spacing, heat=cam_vol), use_container_width=True)
        st.caption(f"Seg-Grad-CAM for {cam_region} over a tumor-centred ROI.")
    abl = st.session_state.get("ablation")
    if abl is not None:
        st.plotly_chart(px.bar(abl, x="ablated_modality", y="dice_drop", color="region", barmode="group",
                               title="Prediction change when a modality is zeroed (1 − Dice vs full input)"),
                        use_container_width=True)

# ------------------------------------------------------------------ export
with t_exp:
    st.download_button("⬇ Segmentation (NIfTI)", nifti_bytes(res.label_map, res.affine),
                       file_name=f"{res.case_id}_pred_seg.nii.gz")
    report = {**vol, "case_id": res.case_id, "label_scheme": res.label_scheme,
              "modalities_supplied": res.present, "warnings": res.warnings, "disclaimer": DISCLAIMER}
    st.download_button("⬇ Volumetric report (JSON)", json.dumps(report, indent=2),
                       file_name=f"{res.case_id}_report.json")
    if "fig3d_html" in st.session_state:
        st.download_button("⬇ 3D view (HTML)", st.session_state["fig3d_html"],
                           file_name=f"{res.case_id}_3d.html")
    if res.regions[1].any():
        obj_path = Path(tempfile.mkdtemp()) / "tumor.obj"
        export_obj(build_meshes(res.regions, res.spacing), obj_path)
        st.download_button("⬇ Tumor meshes (OBJ)", obj_path.read_bytes(), file_name=f"{res.case_id}_tumor.obj")
