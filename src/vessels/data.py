"""Loading of the 10-image IOSTAR subset, generic retinal datasets, and splits."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.morphology import disk, erosion

DATA_DIR = Path(__file__).resolve().parents[2] / "images_IOSTAR"

# File names are star<id>_<eye><centring>.jpg: eye is OS (left) or OD (right),
# centring is C (macula-centred) or N (optic-disc-centred).
IMAGE_STEMS = {
    "01": "star01_OSC",
    "02": "star02_OSC",
    "03": "star03_OSN",
    "08": "star08_OSN",
    "21": "star21_OSC",
    "26": "star26_ODC",
    "28": "star28_ODN",
    "32": "star32_ODC",
    "37": "star37_ODN",
    "48": "star48_OSN",
}

# Split fixed before developing any method: images sorted by group
# (ODC, ODN, OSC, OSN) then by id, and assigned alternately to tune and test.
# Both halves contain every eye/centring group. Parameters are chosen on TUNE
# only; TEST is used once, for the final numbers.
TUNE_IDS = ("01", "08", "21", "26", "28")
TEST_IDS = ("02", "03", "32", "37", "48")
ALL_IDS = tuple(sorted(IMAGE_STEMS))

DATASETS = ("iostar10", "iostar30", "stare", "chasedb1")
_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".ppm", ".bmp")


@dataclass(frozen=True)
class DatasetSample:
    """Single retinal image with primary annotation, FOV mask and optional 2nd annotator."""

    image_id: str
    image: np.ndarray
    ground_truth: np.ndarray
    fov: np.ndarray
    ground_truth_2: np.ndarray | None = None
    group: str = ""


def read_grayscale(path):
    """Open an image as uint8 grayscale, closing the file handle cleanly."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8)


def read_binary_mask(path):
    """Open a binary mask as a clean boolean array (0x01/0x00 bytes).

    PIL yields 1-bit PNG bool arrays whose True bytes are 0xFF instead of 0x01;
    ``astype(np.bool_)`` keeps those bytes and scikit-image 0.26's
    ``skeletonize`` then segfaults. Comparing to 0 builds a clean array.
    """
    with Image.open(path) as img:
        return np.asarray(img.convert("L")) > 0


def group(image_id):
    """Eye/centring group of an image, e.g. 'OSC'."""
    return IMAGE_STEMS[image_id].split("_")[1]


def load_image(image_id, data_dir=DATA_DIR):
    """Grayscale SLO image as uint8 (vessels are dark)."""
    path = Path(data_dir) / f"{IMAGE_STEMS[image_id]}.jpg"
    return read_grayscale(path)


def load_ground_truth(image_id, data_dir=DATA_DIR):
    """Expert vessel annotation as a clean boolean array."""
    path = Path(data_dir) / f"GT_{image_id}.png"
    return read_binary_mask(path)


def fov_mask(shape, margin=0):
    """Field of view: the disk inscribed in the image, as in the course script.

    Uses ``min(nrows, ncols) / 2`` as radius so non-square images keep an
    inscribed disk; identical to the course formula on square images.
    ``margin`` erodes the disk by that many pixels to drop the rim, where the
    black background creates strong artificial contrasts.
    """
    nrows, ncols = shape
    radius = min(nrows, ncols) / 2
    row, col = np.ogrid[:nrows, :ncols]
    mask = (row - nrows / 2) ** 2 + (col - ncols / 2) ** 2 <= radius ** 2
    if margin:
        mask = erosion(mask, disk(margin))
    return mask


def _first_match(root, patterns):
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        if matches:
            return matches[0]
    return None


def _erode_if_needed(mask, margin):
    return erosion(mask, disk(margin)) if margin else mask


def _load_green_or_gray(path):
    """Green channel for RGB colour fundus (best vessel contrast), else grayscale."""
    with Image.open(path) as img:
        arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return arr[..., 1].astype(np.uint8, copy=True)
    return read_grayscale(path)


def _auto_fov(image, margin=0, threshold=10):
    mask = image > threshold
    if mask.mean() > 0.98:
        return fov_mask(image.shape, margin)
    return _erode_if_needed(mask, margin)


def _list_images(directory):
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)


def load_dataset(name="iostar10", data_dir=None, margin=0):
    """Load a retinal vessel dataset from a local directory.

    Supported layouts (no automatic external download):
    - ``iostar10``: 10-image course subset (``images_IOSTAR/`` by default).
    - ``iostar30``: full 30-image IOSTAR (1024x1024) with ``image/`` (or flat),
      ``GT/`` (``*_GT.*`` or ``GT_<id>.*``), and optional ``mask/`` (``*_Mask.*``).
    - ``stare``: ``images/`` (or flat ``im*.ppm``), 1st annotator in
      ``labels-ah/`` (``<stem>.ah.*``), optional 2nd in ``labels-vk/`` (``<stem>.vk.*``).
    - ``chasedb1``: flat or ``images/`` ``Image_*.*`` with ``<stem>_1stHO.*``
      and optional 2nd annotator ``<stem>_2ndHO.*``.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; expected one of {DATASETS}")
    if name == "iostar10":
        root = DATA_DIR if data_dir is None else Path(data_dir)
        samples = []
        for image_id in ALL_IDS:
            image = load_image(image_id, root)
            gt = load_ground_truth(image_id, root)
            samples.append(DatasetSample(image_id, image, gt, fov_mask(image.shape, margin),
                                         group=group(image_id)))
        return samples

    if data_dir is None:
        raise ValueError(f"data_dir is required for dataset {name!r}")
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    samples = []
    if name == "iostar30":
        img_dir = root / "image" if (root / "image").is_dir() else (
            root / "images" if (root / "images").is_dir() else root)
        gt_dir = root / "GT" if (root / "GT").is_dir() else (
            root / "gt" if (root / "gt").is_dir() else root)
        mask_dir = root / "mask" if (root / "mask").is_dir() else (
            root / "masks" if (root / "masks").is_dir() else None)
        for img_path in _list_images(img_dir):
            stem = img_path.stem
            if stem.lower().startswith("gt_") or stem.lower().endswith(("_gt", "_mask")):
                continue
            digits = "".join(ch for ch in stem.split("_")[0] if ch.isdigit())
            gt_path = _first_match(gt_dir, [f"{stem}_GT.*", f"{stem}_gt.*", f"{stem}_Vessel.*",
                                            *([] if not digits else [f"GT_{digits}.*", f"STAR{digits}_*GT.*"])])
            if gt_path is None:
                continue
            image = _load_green_or_gray(img_path)
            gt = read_binary_mask(gt_path)
            m_path = _first_match(mask_dir, [f"{stem}_Mask.*", f"{stem}_mask.*", f"{stem}.*"]) if mask_dir else None
            fov = _erode_if_needed(read_binary_mask(m_path), margin) if m_path else fov_mask(image.shape, margin)
            grp = stem.split("_")[1] if "_" in stem else ""
            samples.append(DatasetSample(digits or stem, image, gt, fov, group=grp))
    elif name == "stare":
        img_dir = root / "images" if (root / "images").is_dir() else (
            root / "stare-images" if (root / "stare-images").is_dir() else root)
        ah_dir = root / "labels-ah" if (root / "labels-ah").is_dir() else root
        vk_dir = root / "labels-vk" if (root / "labels-vk").is_dir() else root
        for img_path in _list_images(img_dir):
            stem = img_path.stem
            if stem.endswith((".ah", ".vk")):
                continue
            gt1 = _first_match(ah_dir, [f"{stem}.ah.*", f"{stem}_ah.*"])
            if gt1 is None:
                continue
            gt2 = _first_match(vk_dir, [f"{stem}.vk.*", f"{stem}_vk.*"])
            image = _load_green_or_gray(img_path)
            samples.append(DatasetSample(stem, image, read_binary_mask(gt1), _auto_fov(image, margin),
                                         read_binary_mask(gt2) if gt2 else None))
    elif name == "chasedb1":
        img_dir = root / "images" if (root / "images").is_dir() else root
        gt_dir = root / "labels" if (root / "labels").is_dir() else root
        for img_path in _list_images(img_dir):
            stem = img_path.stem
            if stem.endswith(("_1stHO", "_2ndHO")):
                continue
            gt1 = _first_match(gt_dir, [f"{stem}_1stHO.*"])
            if gt1 is None:
                continue
            gt2 = _first_match(gt_dir, [f"{stem}_2ndHO.*"])
            image = _load_green_or_gray(img_path)
            samples.append(DatasetSample(stem, image, read_binary_mask(gt1), _auto_fov(image, margin),
                                         read_binary_mask(gt2) if gt2 else None))

    if not samples:
        raise FileNotFoundError(f"No matching image/annotation pairs found for {name!r} in {root}")
    return samples
