import numpy as np
import pytest
from PIL import Image
from skimage.morphology import skeletonize

from vessels.data import (ALL_IDS, DATA_DIR, TEST_IDS, TUNE_IDS, fov_mask, group,
                          load_dataset, load_ground_truth, load_image)

needs_data = pytest.mark.skipif(not DATA_DIR.is_dir(), reason="run scripts/download_data.py")


def test_split_is_a_partition():
    assert set(TUNE_IDS).isdisjoint(TEST_IDS)
    assert sorted(TUNE_IDS + TEST_IDS) == list(ALL_IDS)


def test_split_is_stratified():
    groups = {"ODC", "ODN", "OSC", "OSN"}
    assert {group(i) for i in TUNE_IDS} == groups
    assert {group(i) for i in TEST_IDS} == groups


def test_fov_margin_shrinks_the_disk():
    full, eroded = fov_mask((64, 64)), fov_mask((64, 64), margin=3)
    assert eroded.dtype == bool
    assert eroded.sum() < full.sum()
    assert not (eroded & ~full).any()


@needs_data
@pytest.mark.parametrize("image_id", ALL_IDS)
def test_ground_truth_is_a_clean_boolean_array(image_id):
    gt = load_ground_truth(image_id)
    assert gt.dtype == bool
    assert gt.view(np.uint8).max() == 1  # PIL would give 0xFF bytes
    assert skeletonize(gt).any()  # segfaulted with the course loader


@needs_data
def test_images_match_ground_truth_shape():
    for image_id in ALL_IDS:
        assert load_image(image_id).shape == load_ground_truth(image_id).shape == (512, 512)


def test_fov_mask_handles_non_square_shapes():
    tall = fov_mask((100, 60))
    wide = fov_mask((60, 100))
    assert tall.shape == (100, 60) and wide.shape == (60, 100)
    assert tall.sum() == wide.sum()
    assert not tall[0, 30] and not tall[99, 30]
    assert tall[50, 30] and wide[30, 50]


def _write_png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def test_load_dataset_iostar30_stare_and_chasedb1(tmp_path):
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[4:28, 4:28, 1] = 180  # green channel bright inside FOV
    gt1 = np.zeros((32, 32), dtype=np.uint8)
    gt1[10:22, 16] = 255
    gt2 = np.zeros((32, 32), dtype=np.uint8)
    gt2[10:22, 15:17] = 255
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[2:30, 2:30] = 255

    io_dir = tmp_path / "iostar30"
    _write_png(io_dir / "image" / "STAR05_OSC.png", rgb)
    _write_png(io_dir / "GT" / "STAR05_OSC_GT.png", gt1)
    _write_png(io_dir / "mask" / "STAR05_OSC_Mask.png", mask)
    io_samples = load_dataset("iostar30", io_dir, margin=1)
    assert len(io_samples) == 1
    assert io_samples[0].image_id == "05" and io_samples[0].group == "OSC"
    assert io_samples[0].image[16, 16] == 180
    assert io_samples[0].ground_truth.dtype == bool
    assert io_samples[0].ground_truth.view(np.uint8).max() == 1
    assert io_samples[0].ground_truth_2 is None

    stare_dir = tmp_path / "stare"
    _write_png(stare_dir / "images" / "im0001.png", rgb)
    _write_png(stare_dir / "labels-ah" / "im0001.ah.png", gt1)
    _write_png(stare_dir / "labels-vk" / "im0001.vk.png", gt2)
    stare_samples = load_dataset("stare", stare_dir)
    assert len(stare_samples) == 1 and stare_samples[0].ground_truth_2 is not None
    assert stare_samples[0].ground_truth_2.sum() == 24

    chase_dir = tmp_path / "chase"
    _write_png(chase_dir / "Image_01L.png", rgb)
    _write_png(chase_dir / "Image_01L_1stHO.png", gt1)
    _write_png(chase_dir / "Image_01L_2ndHO.png", gt2)
    chase_samples = load_dataset("chasedb1", chase_dir)
    assert len(chase_samples) == 1 and chase_samples[0].ground_truth_2 is not None


def test_load_dataset_rejects_unknown_or_missing(tmp_path):
    with pytest.raises(ValueError):
        load_dataset("unknown", tmp_path)
    with pytest.raises(ValueError):
        load_dataset("stare")
    with pytest.raises(FileNotFoundError):
        load_dataset("stare", tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        load_dataset("stare", tmp_path)
