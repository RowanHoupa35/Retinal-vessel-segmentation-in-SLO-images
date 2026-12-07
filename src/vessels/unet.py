"""A small U-Net (Ronneberger et al., 2015), the learning-based comparison.

The training recipe below was fixed before any cross-validation result was
seen; the only calibration run looked at the training loss alone (see
scripts/cv_unet.py). Nothing here is chosen on held-out images.

Requires PyTorch (``pip install -e ".[learning]"``).
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from torch import nn

from vessels.evaluation import cldice, dice as pixel_dice, evaluate
from vessels.thresholding import UNET_THRESHOLD

PATCH = 128
BATCH = 16
# Set from the training loss of scripts/cv_unet_pilot.py (6000 steps, cosine
# schedule): beyond about 4000 steps each further 1000 steps lowers it by less
# than 5 %, and longer runs mostly fit the 9 training images further, which
# cannot be checked without looking at held-out images.
STEPS = 4000
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BASE_CHANNELS = 16
DEPTH = 4
THRESHOLD = UNET_THRESHOLD  # on the predicted probability, fixed a priori


def default_device():
    """Prefer CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DoubleConv(nn.Sequential):
    def __init__(self, c_in, c_out):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Encoder-decoder with skip connections; the input side must be a multiple of 2**depth."""

    def __init__(self, base=BASE_CHANNELS, depth=DEPTH):
        super().__init__()
        self.depth = depth
        channels = [base * 2 ** k for k in range(depth + 1)]
        self.down = nn.ModuleList([DoubleConv(1, channels[0])] +
                                  [DoubleConv(channels[k], channels[k + 1]) for k in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(channels[k + 1], channels[k], 2, stride=2)
                                 for k in reversed(range(depth))])
        self.merge = nn.ModuleList([DoubleConv(2 * channels[k], channels[k])
                                    for k in reversed(range(depth))])
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, x):
        mult = 2 ** self.depth
        h, w = x.shape[-2:]
        if h % mult or w % mult:
            raise ValueError(f"Input spatial size {(h, w)} must be divisible by {mult}")
        skips = []
        for k, block in enumerate(self.down):
            x = block(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips[:-1])):
            x = merge(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def normalize(image, mask):
    """Zero mean, unit variance inside the field of view; 0 outside (or on constant images)."""
    image = image.astype(np.float32)
    values = image[mask]
    if values.size == 0:
        return np.zeros_like(image, dtype=np.float32)
    std = float(values.std())
    if std == 0.0:
        return np.zeros_like(image, dtype=np.float32)
    return np.where(mask, (image - values.mean()) / std, 0.0).astype(np.float32)


_UINT8_LEVELS = np.arange(256, dtype=np.float64) / 255.0


class PatchSampler:
    """Random training patches with D4 symmetries, intensity jitter, and optional rich aug.

    When ``rich_aug=True`` (opt-in for v2 campaigns), adds continuous rotation,
    mild scaling, gamma jitter (in [0, 1] normalised with *full-image* FOV
    statistics to match ``predict()``) and Gaussian noise.
    """

    def __init__(self, images, gts, masks, seed, rich_aug=False):
        self.rich_aug = rich_aug
        self.raw = [im.astype(np.float32) / 255.0 for im in images] if rich_aug else None
        self._hist = None
        if rich_aug:
            self._hist = []
            for im, m in zip(images, masks):
                if im.dtype == np.uint8 and np.any(m):
                    counts = np.bincount(im[m], minlength=256).astype(np.float64)
                    self._hist.append(counts / counts.sum())
                else:
                    self._hist.append(None)
        self.x = [normalize(im, m) for im, m in zip(images, masks)]
        self.y = [g.astype(np.float32) for g in gts]
        self.w = [m.astype(np.float32) for m in masks]
        self.rng = np.random.default_rng(seed)

    def _global_gamma_stats(self, i, gamma):
        """Exact full-image FOV mean and std of ``(raw ** gamma)``."""
        weights = self._hist[i]
        if weights is not None:
            vals = _UINT8_LEVELS ** gamma
            mean = float(np.dot(weights, vals))
            var = float(np.dot(weights, (vals - mean) ** 2))
            return mean, float(np.sqrt(max(var, 0.0)))
        mask = self.w[i] > 0.5
        if not mask.any():
            return 0.0, 0.0
        vals = np.clip(self.raw[i][mask], 0.0, 1.0) ** gamma
        return float(vals.mean()), float(vals.std())

    def _rich_crop(self, i, patch):
        h, w = self.raw[i].shape
        angle = float(self.rng.uniform(0.0, 360.0))
        scale = float(self.rng.uniform(0.9, 1.1))
        # Same centre distribution as v1 so the circular FOV rim is not under-sampled.
        r = int(self.rng.integers(max(1, h - patch + 1)))
        c = int(self.rng.integers(max(1, w - patch + 1)))

        # Inverse affine transform mapping output patch coords -> full-image coords.
        theta = np.deg2rad(angle)
        cos_t, sin_t = np.cos(theta) / scale, np.sin(theta) / scale
        rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float64)
        in_center = np.array([r + (patch - 1) / 2.0, c + (patch - 1) / 2.0], dtype=np.float64)
        out_center = np.array([(patch - 1) / 2.0, (patch - 1) / 2.0], dtype=np.float64)
        offset = in_center - rot @ out_center

        img = ndi.affine_transform(self.raw[i], rot, offset=offset, output_shape=(patch, patch),
                                   order=1, mode="constant", cval=0.0)
        gt = ndi.affine_transform(self.y[i], rot, offset=offset, output_shape=(patch, patch),
                                  order=0, mode="constant", cval=0.0)
        msk = ndi.affine_transform(self.w[i], rot, offset=offset, output_shape=(patch, patch),
                                   order=0, mode="constant", cval=0.0)
        if self.rng.integers(2):
            img, gt, msk = img[:, ::-1], gt[:, ::-1], msk[:, ::-1]

        gamma = float(self.rng.uniform(0.8, 1.25))
        in_fov = msk > 0.5
        mean, std = self._global_gamma_stats(i, gamma)
        if std > 0.0:
            img = np.where(in_fov, (np.clip(img, 0.0, 1.0) ** gamma - mean) / std, 0.0)
            img = img.astype(np.float32)
        else:
            img = np.zeros_like(img, dtype=np.float32)
        gain, shift = float(self.rng.uniform(0.9, 1.1)), float(self.rng.uniform(-0.1, 0.1))
        noise_std = float(self.rng.uniform(0.0, 0.05))
        img = img * gain + shift * in_fov
        if noise_std > 0:
            img = img + self.rng.normal(0.0, noise_std, size=img.shape).astype(np.float32) * in_fov
        return img, (gt > 0.5).astype(np.float32), in_fov.astype(np.float32)

    def batch(self, size=BATCH, patch=PATCH):
        n = len(self.x)
        out = np.empty((3, size, 1, patch, patch), dtype=np.float32)
        for b in range(size):
            i = int(self.rng.integers(n))
            if self.rich_aug:
                crops = self._rich_crop(i, patch)
            else:
                h, w = self.x[i].shape
                r, c = self.rng.integers(h - patch + 1), self.rng.integers(w - patch + 1)
                crops = [a[i][r:r + patch, c:c + patch] for a in (self.x, self.y, self.w)]
                k, flip = self.rng.integers(4), self.rng.integers(2)
                crops = [np.rot90(a, k) for a in crops]
                if flip:
                    crops = [a[:, ::-1] for a in crops]
                gain, offset = self.rng.uniform(0.9, 1.1), self.rng.uniform(-0.1, 0.1)
                crops[0] = crops[0] * gain + offset * (crops[2] > 0)
            for j in range(3):
                out[j, b, 0] = crops[j]
        return [torch.from_numpy(a) for a in out]


def _soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), stride=(1, 1), padding=(1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), stride=(1, 1), padding=(0, 1))
    return torch.min(p1, p2)


def _soft_dilate(img):
    return F.max_pool2d(img, (3, 3), stride=(1, 1), padding=(1, 1))


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def soft_skel(img, iters=5):
    """Differentiable skeletonisation of Shit et al. (CVPR 2021)."""
    opened = _soft_open(img)
    skel = F.relu(img - opened)
    cur = img
    for _ in range(iters - 1):
        cur = _soft_erode(cur)
        opened = _soft_open(cur)
        delta = F.relu(cur - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice_loss(prob, target, weight, iters=5, eps=1.0):
    """Soft clDice loss (Shit et al., CVPR 2021), restricted to the field of view."""
    p = prob * weight
    t = target * weight
    skel_p = soft_skel(p, iters=iters) * weight
    skel_t = soft_skel(t, iters=iters) * weight
    tprec = ((skel_p * t).sum() + eps) / (skel_p.sum() + eps)
    tsens = ((skel_t * p).sum() + eps) / (skel_t.sum() + eps)
    return 1.0 - 2.0 * (tprec * tsens) / (tprec + tsens).clamp(min=1e-8)


def loss_function(logits, target, weight, eps=1.0, cldice_weight=0.0, cldice_iters=5):
    """Binary cross-entropy plus soft Dice (and optional soft-clDice) inside the FOV."""
    bce = F.binary_cross_entropy_with_logits(logits, target, weight=weight, reduction="sum")
    bce = bce / weight.sum().clamp(min=1)
    prob = torch.sigmoid(logits) * weight
    soft_dice = 1 - (2 * (prob * target).sum() + eps) / (prob.sum() + (target * weight).sum() + eps)
    loss = bce + soft_dice
    if cldice_weight > 0.0:
        loss = loss + cldice_weight * soft_cldice_loss(prob, target, weight,
                                                       iters=cldice_iters, eps=eps)
    return loss


def _score_prob(prob, gt, mask, threshold, metric):
    seg = mask & (prob >= threshold)
    if metric == "covered_f1":
        return cldice(seg, gt)
    if metric == "dice":
        return pixel_dice(seg, gt)
    if metric == "f1":
        return evaluate(seg, gt)["f1"]
    raise ValueError(f"Unknown validation metric {metric!r}")


def select_threshold(probs, gts, masks, metric="covered_f1", grid=None):
    """Choose the best probability threshold on internal validation predictions."""
    candidates = [round(float(t), 2) for t in (
        np.arange(0.25, 0.755, 0.05) if grid is None else grid)]
    return max(candidates, key=lambda t: float(np.mean([
        _score_prob(p, g, m, t, metric) for p, g, m in zip(probs, gts, masks)])))


def ensemble_probabilities(prob_maps):
    """Mean probability map across seeds or models."""
    return np.mean([np.asarray(p, dtype=np.float32) for p in prob_maps], axis=0).astype(np.float32)


def train(images, gts, masks, seed, steps=STEPS, device=None, log_every=50, *,
          patch=PATCH, batch_size=BATCH, rich_aug=False, cldice_weight=0.0, cldice_iters=5,
          val_data=None, val_every=200, patience=None, val_metric="covered_f1", tta_val=False):
    """Train a U-Net from scratch; returns ``(model, log)``.

    When ``val_data=(val_images, val_gts, val_masks)`` is provided (e.g. an
    internal 8/1 split inside a LOO fold), validation is evaluated every
    ``val_every`` steps, the best checkpoint weights are restored at the end,
    and training stops early after ``patience`` non-improving checks.
    """
    device = device or default_device()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    sampler = PatchSampler(images, gts, masks, seed, rich_aug=rich_aug)
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    log, start = [], time.perf_counter()
    running = torch.zeros((), device=device)  # summed on the device: no sync per step
    best_state, best_val, stale = None, -1.0, 0
    model.train()
    for step in range(1, steps + 1):
        x, y, w = (t.to(device) for t in sampler.batch(size=batch_size, patch=patch))
        loss = loss_function(model(x), y, w, cldice_weight=cldice_weight, cldice_iters=cldice_iters)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        running += loss.detach()
        entry = None
        if step % log_every == 0:
            entry = {"step": step, "loss": running.item() / log_every,
                     "seconds": time.perf_counter() - start}
            running.zero_()
        if val_data is not None and (step % val_every == 0 or step == steps):
            v_imgs, v_gts, v_masks = val_data
            val_score = float(np.mean([
                _score_prob(predict(model, im, m, device=device, tta=tta_val), gt, m,
                            THRESHOLD, val_metric)
                for im, gt, m in zip(v_imgs, v_gts, v_masks)]))
            model.train()
            if entry is None:
                entry = {"step": step, "loss": float("nan"),
                         "seconds": time.perf_counter() - start}
            entry[f"val_{val_metric}"] = val_score
            if val_score > best_val:
                best_val = val_score
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
            if entry is not None:
                log.append(entry)
                entry = None
            if patience is not None and stale >= patience:
                break
        if entry is not None:
            log.append(entry)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, log


@torch.no_grad()
def predict(model, image, mask, device=None, tta=False):
    """Vessel probability on the whole image, 0 outside the field of view.

    When ``tta=True``, averages predictions over the 8 dihedral (D4) symmetries
    (4 quarter turns × optional horizontal flip).
    """
    device = device or next(model.parameters()).device
    model.eval()
    norm = normalize(image, mask)
    if not tta:
        x = torch.from_numpy(norm)[None, None].to(device)
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
        return np.where(mask, prob, 0).astype(np.float32)

    acc = np.zeros_like(norm, dtype=np.float32)
    for k in range(4):
        for flip in (False, True):
            aug = np.rot90(norm, k)
            if flip:
                aug = aug[:, ::-1]
            x = torch.from_numpy(np.ascontiguousarray(aug))[None, None].to(device)
            p = torch.sigmoid(model(x))[0, 0].cpu().numpy()
            if flip:
                p = p[:, ::-1]
            acc += np.rot90(p, -k)
    return np.where(mask, acc / 8.0, 0.0).astype(np.float32)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
