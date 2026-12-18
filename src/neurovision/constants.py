"""Shared constants: modalities, tumor regions, label conventions, colors."""

DISCLAIMER = (
    "Research use only. NeuroVision AI is NOT a medical device and has not been "
    "clinically validated. Outputs must not be used for diagnosis, treatment "
    "planning, or any clinical decision."
)

# Canonical channel order used everywhere in the project.
MODALITIES = ("t1", "t1ce", "t2", "flair")

# File-name suffixes recognised per modality when scanning a BraTS-style folder.
# BraTS 2021 uses t1/t1ce/t2/flair; BraTS 2023 uses t1n/t1c/t2w/t2f.
MODALITY_SUFFIXES = {
    "t1": ("t1n", "t1"),
    "t1ce": ("t1c", "t1ce"),
    "t2": ("t2w", "t2"),
    "flair": ("t2f", "flair"),
}
SEG_SUFFIXES = ("seg",)

# Network output channels (multi-label, overlapping, sigmoid):
#   TC = tumor core (necrotic/non-enhancing core + enhancing tumor)
#   WT = whole tumor (TC + peritumoral edema)
#   ET = enhancing tumor
REGIONS = ("TC", "WT", "ET")

# Exclusive sub-regions derived from the overlapping regions.
SUBREGIONS = ("NCR", "ED", "ET")
SUBREGION_DESCRIPTIONS = {
    "NCR": "Necrotic / non-enhancing tumor core",
    "ED": "Peritumoral edema (FLAIR hyperintensity)",
    "ET": "Enhancing tumor",
}

# Integer labels of the *ground-truth* segmentation files per dataset.
#   ncr = necrotic / non-enhancing core, ed = edema, et = enhancing tumor
LABEL_SCHEMES = {
    "brats2021": {"ncr": 1, "ed": 2, "et": 4},   # BraTS 2018-2021
    "brats2023": {"ncr": 1, "ed": 2, "et": 3},   # BraTS 2023 (adult glioma)
    "msd": {"ncr": 2, "ed": 1, "et": 3},         # Medical Segmentation Decathlon Task01
}

# MSD Task01 4D channel names -> canonical modality names.
MSD_MODALITY_MAP = {"flair": "flair", "t1w": "t1", "t1gd": "t1ce", "t2w": "t2"}

SUBREGION_COLORS = {"NCR": "#d62728", "ED": "#2ca02c", "ET": "#ffd400"}
