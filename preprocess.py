# preprocess_fixed.py
# Fixed LIDC-IDRI preprocessing pipeline
# Matches exact folder structure:
# manifest-1600709154662/LIDC-IDRI/LIDC-IDRI-XXXX/<date>/<series>/*.dcm

import os
import numpy as np
import pydicom
import cv2
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import binary_dilation
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────
# CONFIGURATION — edit ONLY this section
# ──────────────────────────────────────────────────────────────

# Root of your downloaded dataset (the manifest folder)
MANIFEST_DIR = r"D:\project\dataset\manifest-1600709154662"

# Where preprocessed output will be saved
OUTPUT_DIR   = r"D:\project\processed"

IMAGE_SIZE        = 256     # resize all slices to 256x256
HU_MIN            = -1000   # lung window lower bound (Hounsfield Units)
HU_MAX            = 400     # lung window upper bound
MIN_NONZERO_FRAC  = 0.05    # skip slices with less than 5% non-zero pixels
MASK_DILATION     = 8       # pixels to dilate nodule mask outward

# ──────────────────────────────────────────────────────────────
# Create output folder structure
# ──────────────────────────────────────────────────────────────

SPLITS = ["train", "val", "test"]
for split in SPLITS:
    os.makedirs(os.path.join(OUTPUT_DIR, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, split, "masks"),  exist_ok=True)

print("Output directories ready.")
print(f"Reading dataset from: {MANIFEST_DIR}\n")


# ──────────────────────────────────────────────────────────────
# STEP 1: Walk the folder tree and collect all DICOM series
# ──────────────────────────────────────────────────────────────
# Structure:
#   MANIFEST_DIR/
#     LIDC-IDRI/
#       LIDC-IDRI-0001/
#         01-01-2000-NA-NA-30178/       ← study/date folder
#           0.000000-NA-82046/          ← series folder
#             1-001.dcm
#             1-002.dcm
#             ...
#         01-01-2000-NA-NA-35511/
#           ...
#       LIDC-IDRI-0002/
#         ...

def collect_series(manifest_dir):
    """
    Walk the full directory tree and return a list of dicts, one per DICOM series.
    Each dict has:
        patient_id  : e.g. "LIDC-IDRI-0001"
        series_path : full path to the folder containing .dcm files
        dcm_files   : sorted list of .dcm file paths in that folder
    """
    lidc_root = os.path.join(manifest_dir, "LIDC-IDRI")

    if not os.path.exists(lidc_root):
        raise FileNotFoundError(
            f"Could not find LIDC-IDRI folder inside:\n  {manifest_dir}\n"
            f"Make sure MANIFEST_DIR points to the manifest folder, "
            f"not to LIDC-IDRI itself."
        )

    series_list = []

    # Level 1: patient folders (LIDC-IDRI-0001, LIDC-IDRI-0002, ...)
    patient_dirs = sorted([
        d for d in os.listdir(lidc_root)
        if os.path.isdir(os.path.join(lidc_root, d)) and d.startswith("LIDC-IDRI-")
    ])

    print(f"Found {len(patient_dirs)} patient folders.")

    for patient_id in patient_dirs:
        patient_path = os.path.join(lidc_root, patient_id)

        # Level 2: study/date folders (01-01-2000-NA-NA-30178, ...)
        study_dirs = [
            d for d in os.listdir(patient_path)
            if os.path.isdir(os.path.join(patient_path, d))
        ]

        for study_dir in study_dirs:
            study_path = os.path.join(patient_path, study_dir)

            # Level 3: series folders
            series_dirs = [
                d for d in os.listdir(study_path)
                if os.path.isdir(os.path.join(study_path, d))
            ]

            for series_dir in series_dirs:
                series_path = os.path.join(study_path, series_dir)

                # Collect .dcm files in this series folder
                dcm_files = sorted([
                    os.path.join(series_path, f)
                    for f in os.listdir(series_path)
                    if f.lower().endswith(".dcm")
                ])

                if len(dcm_files) == 0:
                    continue  # skip empty folders

                series_list.append({
                    "patient_id":  patient_id,
                    "series_path": series_path,
                    "dcm_files":   dcm_files,
                })

    print(f"Found {len(series_list)} DICOM series total.\n")
    return series_list, patient_dirs


# ──────────────────────────────────────────────────────────────
# STEP 2: Filter to CT-only series
# ──────────────────────────────────────────────────────────────

def is_ct_series(dcm_files):
    """
    Read the first DICOM file in a series and check if Modality == CT.
    Skips DX (X-ray) and CR series automatically.
    """
    try:
        dcm = pydicom.dcmread(dcm_files[0], stop_before_pixels=True)
        modality = getattr(dcm, "Modality", "").strip().upper()
        return modality == "CT"
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────
# STEP 3: Patient-level train / val / test split
# ──────────────────────────────────────────────────────────────

def split_patients(patient_ids, train_ratio=0.80, val_ratio=0.10, seed=42):
    """
    Split at PATIENT level — never at slice level.
    80% train / 10% val / 10% test
    """
    ids = np.array(sorted(patient_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)

    n       = len(ids)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    train_set = set(ids[:n_train])
    val_set   = set(ids[n_train : n_train + n_val])
    test_set  = set(ids[n_train + n_val:])

    print(f"Patient split — Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}\n")
    return train_set, val_set, test_set


# ──────────────────────────────────────────────────────────────
# STEP 4: HU windowing + normalization
# ──────────────────────────────────────────────────────────────

def window_and_normalize(pixel_array, slope, intercept):
    """
    1. Convert stored pixel values → Hounsfield Units using DICOM rescale tags
    2. Clip to lung window [-1000, +400] HU
    3. Normalize to [0, 255] uint8
    """
    hu = pixel_array.astype(np.float32) * float(slope) + float(intercept)
    hu = np.clip(hu, HU_MIN, HU_MAX)
    hu = (hu - HU_MIN) / (HU_MAX - HU_MIN) * 255.0
    return hu.astype(np.uint8)


# ──────────────────────────────────────────────────────────────
# STEP 5: Load and sort a CT series
# ──────────────────────────────────────────────────────────────

def load_ct_series(dcm_files):
    """
    Load all DICOM slices in a series, sorted by ImagePositionPatient (z-position)
    so slices are in correct anatomical order (foot-to-head).

    Returns a list of (image_array, slope, intercept) tuples.
    """
    slices = []
    for path in dcm_files:
        try:
            dcm = pydicom.dcmread(path)

            # Skip if no pixel data
            if not hasattr(dcm, "PixelData"):
                continue

            # Get z-position for sorting (fallback to InstanceNumber)
            try:
                z = float(dcm.ImagePositionPatient[2])
            except Exception:
                z = float(getattr(dcm, "InstanceNumber", 0))

            slope    = float(getattr(dcm, "RescaleSlope",     1.0))
            intercept= float(getattr(dcm, "RescaleIntercept", 0.0))

            slices.append((z, dcm.pixel_array, slope, intercept))

        except Exception:
            continue  # skip corrupted files

    if len(slices) == 0:
        return []

    # Sort by z-position
    slices.sort(key=lambda x: x[0])
    return [(arr, sl, ic) for (_, arr, sl, ic) in slices]


# ──────────────────────────────────────────────────────────────
# STEP 6: Try to load LIDC nodule mask using pylidc
# ──────────────────────────────────────────────────────────────

def try_get_nodule_masks(patient_id, series_path, num_slices):
    """
    Attempt to load nodule annotations via pylidc for this series.
    Returns a dict {slice_index: binary_mask_array} or empty dict if unavailable.

    pylidc must be configured with a .pylidcrc file pointing to MANIFEST_DIR/LIDC-IDRI
    for this to work. If pylidc fails, we return empty masks and continue — the
    images are still saved, just without masks.
    """
    try:
        import pylidc as pl
        from pylidc.utils import consensus

        scans = pl.query(pl.Scan).filter(
            pl.Scan.patient_id == patient_id
        ).all()

        if not scans:
            return {}

        # Match scan to this series by series path substring
        matched_scan = None
        for scan in scans:
            try:
                scan_path = scan.get_path_to_dicom_files()
                if os.path.normpath(scan_path) == os.path.normpath(series_path):
                    matched_scan = scan
                    break
            except Exception:
                continue

        if matched_scan is None:
            # Fallback: just use first CT scan for this patient
            ct_scans = [s for s in scans]
            if ct_scans:
                matched_scan = ct_scans[0]
            else:
                return {}

        combined_masks = {}
        ann_clusters = matched_scan.cluster_annotations()

        for cluster in ann_clusters:
            try:
                cmask, cbbox, _ = consensus(cluster, clevel=0.5, pad=1)
                z_start = cbbox[0].start

                for z_local in range(cmask.shape[0]):
                    z_global = z_start + z_local
                    if z_global >= num_slices:
                        continue

                    slice_mask = cmask[z_local].astype(np.uint8)
                    if slice_mask.max() == 0:
                        continue

                    # Build full-size mask
                    full_mask = np.zeros(
                        (cmask.shape[1] + cbbox[1].start * 2,
                         cmask.shape[2] + cbbox[2].start * 2),
                        dtype=np.uint8
                    )

                    # Safe insertion
                    y0 = cbbox[1].start
                    x0 = cbbox[2].start
                    h  = min(slice_mask.shape[0], full_mask.shape[0] - y0)
                    w  = min(slice_mask.shape[1], full_mask.shape[1] - x0)
                    full_mask[y0:y0+h, x0:x0+w] = slice_mask[:h, :w]

                    # Dilate for inpainting margin
                    dilated = binary_dilation(
                        full_mask, iterations=MASK_DILATION
                    ).astype(np.uint8) * 255

                    if z_global in combined_masks:
                        combined_masks[z_global] = np.maximum(
                            combined_masks[z_global], dilated
                        )
                    else:
                        combined_masks[z_global] = dilated

            except Exception:
                continue

        return combined_masks

    except Exception:
        return {}


# ──────────────────────────────────────────────────────────────
# STEP 7: Save image + mask pair
# ──────────────────────────────────────────────────────────────

def save_slice(patient_id, series_idx, slice_idx, image, mask, split):
    """
    Save a single (image, mask) pair as PNG files.
    Filename: LIDC-IDRI-XXXX_sYY_sliceZZZZ.png
    sYY = series index within patient (handles patients with multiple CT series)
    """
    fname = f"{patient_id}_s{series_idx:02d}_slice{slice_idx:04d}.png"

    img_path  = os.path.join(OUTPUT_DIR, split, "images", fname)
    mask_path = os.path.join(OUTPUT_DIR, split, "masks",  fname)

    # Save image (grayscale PNG)
    Image.fromarray(image, mode="L").save(img_path)

    # Save mask (binary PNG — 255 where nodule, 0 elsewhere)
    if mask is not None and mask.max() > 0:
        # Resize mask to match image size
        mask_resized = cv2.resize(
            mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST
        )
        Image.fromarray(mask_resized, mode="L").save(mask_path)
    else:
        # Save blank mask for non-nodule slices
        blank = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        Image.fromarray(blank, mode="L").save(mask_path)


# ──────────────────────────────────────────────────────────────
# STEP 8: Main processing loop
# ──────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  LIDC-IDRI Preprocessing Pipeline (Fixed)")
    print("=" * 55 + "\n")

    # 1. Collect all series from disk
    series_list, patient_dirs = collect_series(MANIFEST_DIR)

    # 2. Split patients
    train_set, val_set, test_set = split_patients(patient_dirs)

    # Track per-patient series index
    patient_series_count = {}

    stats = {
        "series_processed":     0,
        "series_skipped_non_ct":0,
        "series_failed":        0,
        "slices_saved":         0,
        "slices_skipped_empty": 0,
        "slices_with_mask":     0,
    }

    for entry in tqdm(series_list, desc="Processing series"):
        patient_id  = entry["patient_id"]
        series_path = entry["series_path"]
        dcm_files   = entry["dcm_files"]

        # Determine split
        if patient_id in train_set:
            split = "train"
        elif patient_id in val_set:
            split = "val"
        else:
            split = "test"

        # Skip non-CT (DX, CR)
        if not is_ct_series(dcm_files):
            stats["series_skipped_non_ct"] += 1
            continue

        # Series index for this patient
        series_idx = patient_series_count.get(patient_id, 0)
        patient_series_count[patient_id] = series_idx + 1

        # Load and sort slices
        try:
            slices = load_ct_series(dcm_files)
        except Exception as e:
            stats["series_failed"] += 1
            continue

        if len(slices) == 0:
            stats["series_failed"] += 1
            continue

        # Try to get nodule masks from pylidc
        nodule_masks = try_get_nodule_masks(patient_id, series_path, len(slices))

        # Process each slice
        for slice_idx, (pixel_array, slope, intercept) in enumerate(slices):
            try:
                # Apply lung window + normalize
                image = window_and_normalize(pixel_array, slope, intercept)

                # Skip blank/empty slices
                nonzero = np.count_nonzero(image) / image.size
                if nonzero < MIN_NONZERO_FRAC:
                    stats["slices_skipped_empty"] += 1
                    continue

                # Resize to target size
                image = cv2.resize(
                    image, (IMAGE_SIZE, IMAGE_SIZE),
                    interpolation=cv2.INTER_AREA
                )

                # Get mask for this slice
                mask = nodule_masks.get(slice_idx, None)
                if mask is not None and mask.max() > 0:
                    stats["slices_with_mask"] += 1

                # Save
                save_slice(patient_id, series_idx, slice_idx, image, mask, split)
                stats["slices_saved"] += 1

            except Exception:
                continue

        stats["series_processed"] += 1

    # Final report
    print("\n" + "=" * 55)
    print("  Processing Complete")
    print("=" * 55)
    print(f"  CT series processed   : {stats['series_processed']}")
    print(f"  Non-CT series skipped : {stats['series_skipped_non_ct']}")
    print(f"  Series failed         : {stats['series_failed']}")
    print(f"  Total slices saved    : {stats['slices_saved']}")
    print(f"  Slices skipped(empty) : {stats['slices_skipped_empty']}")
    print(f"  Slices with nodule    : {stats['slices_with_mask']}")
    print()

    for split in SPLITS:
        img_dir = os.path.join(OUTPUT_DIR, split, "images")
        n = len(os.listdir(img_dir)) if os.path.exists(img_dir) else 0
        print(f"  {split:6s} images saved   : {n}")

    print("\nDone.")


if __name__ == "__main__":
    main()