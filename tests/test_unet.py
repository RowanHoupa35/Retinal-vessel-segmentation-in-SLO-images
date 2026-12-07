import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vessels.unet import (PatchSampler, UNet, count_parameters, default_device,
                          ensemble_probabilities, loss_function, normalize, predict,
                          select_threshold, soft_cldice_loss, train)


def test_unet_keeps_the_input_size():
    model = UNet()
    assert model(torch.zeros(2, 1, 64, 64)).shape == (2, 1, 64, 64)
    assert 1_000_000 < count_parameters(model) < 3_000_000


def test_normalize_is_centred_in_the_mask_and_zero_outside():
    image = np.arange(100, dtype=np.uint8).reshape(10, 10)
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    out = normalize(image, mask)
    assert abs(out[mask].mean()) < 1e-5 and abs(out[mask].std() - 1) < 1e-4
    assert (out[~mask] == 0).all()


def test_patches_keep_image_and_labels_aligned():
    image = np.zeros((64, 64), dtype=np.uint8)
    gt = np.zeros((64, 64), dtype=bool)
    gt[:, 30:33] = True
    image[gt] = 255
    mask = np.ones_like(gt)
    x, y, w = PatchSampler([image], [gt], [mask], seed=0).batch(size=8, patch=32)
    for b in range(8):
        bright = (x[b, 0] > x[b, 0].mean()).numpy()
        assert (bright == (y[b, 0] > 0.5).numpy()).all()


def test_loss_ignores_pixels_outside_the_field_of_view():
    target = torch.zeros(1, 1, 8, 8)
    weight = torch.zeros(1, 1, 8, 8)
    weight[..., :4] = 1
    logits = torch.full((1, 1, 8, 8), -5.0)
    worse = logits.clone()
    worse[..., 4:] = 5.0  # wrong, but outside the field of view
    assert torch.isclose(loss_function(logits, target, weight), loss_function(worse, target, weight))


def test_predict_is_zero_outside_the_mask():
    model = UNet(base=4, depth=2)
    mask = np.zeros((32, 32), dtype=bool)
    mask[4:28, 4:28] = True
    prob = predict(model, np.random.default_rng(0).integers(0, 255, (32, 32)).astype(np.uint8),
                   mask, device=torch.device("cpu"))
    assert prob.shape == (32, 32) and (prob[~mask] == 0).all()


def test_normalize_constant_and_empty_mask_return_zeros():
    const = np.full((12, 12), 42, dtype=np.uint8)
    mask = np.ones((12, 12), dtype=bool)
    out = normalize(const, mask)
    assert np.isfinite(out).all() and (out == 0).all()
    assert (normalize(const, np.zeros_like(mask)) == 0).all()


def test_default_device_prefers_cuda_then_mps_then_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert default_device().type == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert default_device().type == "mps"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert default_device().type == "cpu"


def test_unet_rejects_non_divisible_spatial_size():
    model = UNet(base=4, depth=3)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 1, 30, 32))


def test_soft_cldice_loss_ignores_outside_fov_and_backprops():
    target = torch.zeros(1, 1, 16, 16)
    target[:, :, 4:12, 3:5] = 1.0
    weight = torch.zeros(1, 1, 16, 16)
    weight[:, :, :, :8] = 1.0
    logits = torch.full((1, 1, 16, 16), -2.0, requires_grad=True)
    worse = logits.detach().clone()
    worse[:, :, :, 8:] = 4.0
    l1 = loss_function(logits, target, weight, cldice_weight=0.5, cldice_iters=2)
    l2 = loss_function(worse, target, weight, cldice_weight=0.5, cldice_iters=2)
    assert torch.isclose(l1, l2, atol=1e-5)
    l1.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.isfinite(soft_cldice_loss(torch.sigmoid(logits.detach()), target, weight, iters=2))


def test_patch_sampler_rich_aug_returns_finite_tensors():
    image = np.full((64, 64), 140, dtype=np.uint8)
    gt = np.zeros((64, 64), dtype=bool)
    gt[:, 30:34] = True
    image[gt] = 50
    mask = np.ones_like(gt)
    x, y, w = PatchSampler([image], [gt], [mask], seed=3, rich_aug=True).batch(size=4, patch=32)
    assert x.shape == y.shape == w.shape == (4, 1, 32, 32)
    assert torch.isfinite(x).all()
    assert set(y.unique().tolist()).issubset({0.0, 1.0})


def test_patch_sampler_rich_aug_uses_global_image_normalization():
    # Top half bright (220), bottom half dark (40): global mean = 130, std = 90.
    # Per-patch normalization would map uniform sub-patches to mean ~0; global
    # normalization keeps bright patches near +1 and dark patches near -1.
    image = np.empty((128, 128), dtype=np.uint8)
    image[:64, :] = 220
    image[64:, :] = 40
    gt = np.zeros((128, 128), dtype=bool)
    mask = np.ones((128, 128), dtype=bool)
    sampler = PatchSampler([image], [gt], [mask], seed=0, rich_aug=True)

    raw = image.astype(np.float64) / 255.0
    for gamma in (0.8, 1.0, 1.25):
        mean, std = sampler._global_gamma_stats(0, gamma)
        ref = raw[mask] ** gamma
        assert np.isclose(mean, ref.mean(), atol=1e-6)
        assert np.isclose(std, ref.std(), atol=1e-6)

    x, _, w = sampler.batch(size=32, patch=16)
    means = [float(x[b, 0][w[b, 0] > 0.5].mean()) for b in range(32)]
    assert max(means) > 0.7 and min(means) < -0.7
    assert (x[w < 0.5] == 0).all()


def test_predict_tta_is_zero_outside_mask_and_d4_invariant():
    model = UNet(base=4, depth=2)
    mask = np.ones((32, 32), dtype=bool)
    mask[:2, :] = mask[-2:, :] = mask[:, :2] = mask[:, -2:] = False
    img = np.random.default_rng(7).integers(0, 255, (32, 32)).astype(np.uint8)
    p1 = predict(model, img, mask, device=torch.device("cpu"), tta=True)
    p2 = predict(model, np.rot90(img, 1), np.rot90(mask, 1),
                 device=torch.device("cpu"), tta=True)
    assert (p1[~mask] == 0).all()
    assert np.allclose(p1, np.rot90(p2, -1), atol=1e-5)


def test_train_with_validation_and_threshold_ensemble():
    img = np.full((32, 32), 160, dtype=np.uint8)
    gt = np.zeros((32, 32), dtype=bool)
    gt[6:26, 15:18] = True
    img[gt] = 40
    mask = np.ones_like(gt)
    model, log = train([img], [gt], [mask], seed=0, steps=2, device=torch.device("cpu"),
                       log_every=1, patch=32, batch_size=2,
                       val_data=([img], [gt], [mask]), val_every=1, patience=2,
                       val_metric="covered_f1")
    assert len(log) >= 1 and "val_covered_f1" in log[0]
    p = predict(model, img, mask, device=torch.device("cpu"))
    assert p.shape == (32, 32)

    p_clean = np.where(gt, 0.9, 0.1).astype(np.float32)
    p_noisy = np.where(gt, 0.7, 0.3).astype(np.float32)
    ens = ensemble_probabilities([p_clean, p_noisy])
    assert np.allclose(ens[gt], 0.8) and np.allclose(ens[~gt], 0.2)
    thr = select_threshold([p_clean], [gt], [mask], metric="covered_f1")
    assert 0.25 <= thr <= 0.75
