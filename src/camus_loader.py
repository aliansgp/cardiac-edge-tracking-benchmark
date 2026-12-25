"""CAMUS Echocardiography open-access dataset loader (CC BY-NC-SA 4.0).

Citation:
    Leclerc et al., "Deep Learning for Segmentation Using an Open Large-Scale
    Dataset in 2D Echocardiography," IEEE Transactions on Medical Imaging, 2019.

Note:
    Raw patient files are downloaded locally to `data/camus/` (gitignored) and
    are never committed to this repository.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np


def download_camus_subset(
    target_dir: str | Path = "data/camus",
    repo_id: str = "zeahub/camus",
    max_patients: int = 10,
) -> Path:
    """Download a small subset of CAMUS half-sequences from Hugging Face."""
    from huggingface_hub import list_repo_files, snapshot_download

    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    files = list_repo_files(repo_id, repo_type="dataset")
    patient_ids = sorted(
        {
            f.split("/")[1]
            for f in files
            if "/patient" in f and len(f.split("/")) >= 2
        }
    )[:max_patients]
    patterns = [f"*{pid}*half_sequence*" for pid in patient_ids]
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=patterns or ["*.nii.gz", "*.mhd", "*.raw"],
    )
    return target


def load_nifti_or_mhd(path: str | Path) -> np.ndarray:
    """Load a 2D+T cardiac sequence as float32 `(T, H, W)` in [0, 1]."""
    p = str(path)
    if p.endswith(".nii") or p.endswith(".nii.gz"):
        import nibabel as nib

        arr = np.asarray(nib.load(p).get_fdata(), dtype=np.float32)
        if arr.ndim == 3:
            # Typical NIfTI layout (H, W, T) -> (T, H, W)
            arr = np.transpose(arr, (2, 0, 1))
    else:
        import SimpleITK as sitk

        arr = sitk.GetArrayFromImage(sitk.ReadImage(p)).astype(np.float32)

    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn > 1e-6:
        arr = (arr - mn) / (mx - mn)
    return arr
