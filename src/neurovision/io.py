"""NIfTI I/O helpers (NiBabel) and SimpleITK utilities (N4 bias correction, resampling)."""
from __future__ import annotations

import gzip
import io as _io
from pathlib import Path

import numpy as np


def save_nifti(array: np.ndarray, affine: np.ndarray, path: str | Path, dtype=np.uint8) -> Path:
    import nibabel as nib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(array).astype(dtype), np.asarray(affine)), str(path))
    return path


def nifti_bytes(array: np.ndarray, affine: np.ndarray, dtype=np.uint8, compress: bool = True) -> bytes:
    """Serialise an array to NIfTI bytes (for dashboard downloads)."""
    import nibabel as nib
    img = nib.Nifti1Image(np.asarray(array).astype(dtype), np.asarray(affine))
    raw = img.to_bytes()
    if not compress:
        return raw
    buf = _io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as f:
        f.write(raw)
    return buf.getvalue()


def read_spacing(path: str | Path) -> tuple[float, float, float]:
    import nibabel as nib
    return tuple(float(z) for z in nib.load(str(path)).header.get_zooms()[:3])


def n4_bias_correction(in_path: str | Path, out_path: str | Path, shrink: int = 4,
                       iterations: tuple[int, ...] = (50, 50, 50, 50)) -> Path:
    """N4 bias-field correction (SimpleITK) for non-BraTS inputs.

    BraTS volumes are already co-registered, skull-stripped and resampled to 1 mm;
    running N4 on them is not required. Useful for your own raw T1/T2/FLAIR data.
    """
    import SimpleITK as sitk
    img = sitk.ReadImage(str(in_path), sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    small = sitk.Shrink(img, [shrink] * img.GetDimension())
    small_mask = sitk.Shrink(mask, [shrink] * img.GetDimension())
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations(list(iterations))
    corrector.Execute(small, small_mask)
    log_bias = corrector.GetLogBiasFieldAsImage(img)
    out = img / sitk.Exp(log_bias)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out, str(out_path))
    return Path(out_path)


def resample_to_reference(moving_path: str | Path, reference_path: str | Path,
                          out_path: str | Path, nearest: bool = True) -> Path:
    """Resample an image/segmentation onto the grid of a reference image (SimpleITK)."""
    import SimpleITK as sitk
    ref = sitk.ReadImage(str(reference_path))
    mov = sitk.ReadImage(str(moving_path))
    interp = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear
    out = sitk.Resample(mov, ref, sitk.Transform(), interp, 0, mov.GetPixelID())
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(out, str(out_path))
    return Path(out_path)
