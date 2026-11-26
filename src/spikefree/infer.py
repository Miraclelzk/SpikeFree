"""Whole-scene / tiled inference, accuracy metrics and boundary / interior accuracy.

Tiling: the scene is cut into tile x tile blocks; each block is run with `halo` extra pixels on every side
(clipped at the scene border, so the convs zero-pad and the box pool excludes padding at exactly the same
places as in a whole-scene forward) and only the block centre is kept. The result equals the whole-scene
forward pixel for pixel when halo >= the receptive-field radius (stem 1 + one per block + box // 2;
1 + 4 + 5 = 10 for the default model). Every layer except the convs and the box pool is per-pixel.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .model import LIF


def _tiles(H, W, tile, halo):
    """Yield (y0, y1, x0, x1) of the kept block and (Y0, Y1, X0, X1) of its halo'd input window."""
    if tile <= 0:
        yield (0, H, 0, W), (0, H, 0, W)
        return
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            yield (y0, y1, x0, x1), (max(0, y0 - halo), min(H, y1 + halo), max(0, x0 - halo), min(W, x1 + halo))


def receptive_radius(net):
    return 1 + net.depth + (net.pool // 2 if net.pool > 1 else 0)


@torch.no_grad()
def scene_pass(net, x, T, tile=0, halo=32):
    """Run `net` over the whole scene. x: [H,W,C] numpy (or torch). Returns (pred [H,W] int64 torch on the
    model device, 1-based classes; per-LIF firing rates averaged over all processed pixels incl. halos)."""
    if tile > 0 and halo < receptive_radius(net):
        raise ValueError("halo %d < receptive-field radius %d" % (halo, receptive_radius(net)))
    p = next(net.parameters())
    xt = torch.as_tensor(x).to(p.device).to(p.dtype).permute(2, 0, 1).unsqueeze(0).contiguous()
    H, W = xt.shape[-2:]
    net.eval()
    pred = torch.empty(H, W, dtype=torch.long, device=p.device)
    lifs = [m for m in net.modules() if isinstance(m, LIF)]
    rate_sum, npix = np.zeros(len(lifs)), 0
    for (y0, y1, x0, x1), (Y0, Y1, X0, X1) in _tiles(H, W, tile, halo):
        o = net(xt[:, :, Y0:Y1, X0:X1], T)[0]
        pred[y0:y1, x0:x1] = o[:, y0 - Y0:y1 - Y0, x0 - X0:x1 - X0].argmax(0) + 1
        n = (Y1 - Y0) * (X1 - X0)
        rate_sum += np.array([m.rate for m in lifs]) * n
        npix += n
    return pred, (rate_sum / npix).tolist()


@torch.no_grad()
def scene_logits(net, x, T, tile=0, halo=32):
    """Logits [ncls,H,W] of the whole scene (model device and dtype), tiled exactly as scene_pass."""
    if tile > 0 and halo < receptive_radius(net):
        raise ValueError("halo %d < receptive-field radius %d" % (halo, receptive_radius(net)))
    p = next(net.parameters())
    xt = torch.as_tensor(x).to(p.device).to(p.dtype).permute(2, 0, 1).unsqueeze(0).contiguous()
    H, W = xt.shape[-2:]
    net.eval()
    out = None
    for (y0, y1, x0, x1), (Y0, Y1, X0, X1) in _tiles(H, W, tile, halo):
        o = net(xt[:, :, Y0:Y1, X0:X1], T)[0]
        if out is None:
            out = torch.empty(o.shape[0], H, W, dtype=o.dtype, device=o.device)
        out[:, y0:y1, x0:x1] = o[:, y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return out


POST_K = 11  # post-hoc filter window, the size of the trained box head


def post_filter_preds(logits, k=POST_K):
    """Post-hoc smoothing of a scene's logits [ncls,H,W]; class maps [H,W] (1-based numpy int64):
    logit_box: k x k box average of the logits (padding excluded), then argmax; on a no-box net this is the
               inference computation of the box head (1x1 head linear), so it isolates training with the box;
    majority:  k x k majority vote over the per-pixel argmax labels (ties: lowest class)."""
    def box(t):
        return F.avg_pool2d(t.unsqueeze(0), k, stride=1, padding=k // 2, count_include_pad=False)[0]
    lab = logits.argmax(0)
    onehot = F.one_hot(lab, logits.shape[0]).permute(2, 0, 1).to(logits.dtype)
    return {"logit_box": (box(logits).argmax(0) + 1).cpu().numpy(),
            "majority": (box(onehot).argmax(0) + 1).cpu().numpy()}


def predict_scene(net, x, T, tile=0, halo=32):
    """Class map [H,W] (int64, classes 1..ncls) of the whole scene; tile=0 = one whole-scene forward."""
    pred, _ = scene_pass(net, x, T, tile, halo)
    return pred.cpu().numpy()


def boundary_mask(gt, k=5):
    """Labeled pixels with a labeled pixel of a different class inside their k x k neighbourhood."""
    H, W = gt.shape
    r = k // 2
    gp = np.pad(gt, r)
    b = np.zeros((H, W), dtype=bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            nb = gp[r + dy:r + dy + H, r + dx:r + dx + W]
            b |= (nb != gt) & (nb > 0)
    return b & (gt > 0)


def metrics(pred, gt, test_xy):
    """OA, AA, Cohen's kappa (all in %), per-class recall (classes 1..gt.max(); None if a class has no test
    pixel), and OA over boundary / interior test pixels (boundary_mask). pred and gt are full [H,W] maps."""
    ncls = int(gt.max())
    yt = gt[test_xy[:, 0], test_xy[:, 1]].astype(np.int64)
    yp = pred[test_xy[:, 0], test_xy[:, 1]].astype(np.int64)
    cm = np.zeros((ncls, ncls), dtype=np.float64)
    if len(yt) and yt.min() < 1:
        raise ValueError("test pixels must be labeled (gt >= 1); %d unlabeled" % int((yt < 1).sum()))
    if yp.min() < 1 or yp.max() > ncls:
        raise ValueError("predictions must be classes 1..%d" % ncls)
    np.add.at(cm, (yt - 1, yp - 1), 1)
    n = cm.sum()
    correct = yp == yt
    oa = correct.mean()
    rows = cm.sum(1)
    per = [float(100 * cm[c, c] / rows[c]) if rows[c] > 0 else None for c in range(ncls)]
    aa = np.mean([p for p in per if p is not None])
    pe = float((rows * cm.sum(0)).sum()) / (n * n)
    kappa = 1.0 if pe >= 1 else (oa - pe) / (1 - pe)
    bnd = boundary_mask(gt)[test_xy[:, 0], test_xy[:, 1]]
    def acc(m):
        return float(100 * correct[m].mean()) if m.any() else None

    return dict(OA=float(100 * oa), AA=float(aa), kappa=float(100 * kappa), per_class=per,
                boundary_acc=acc(bnd), interior_acc=acc(~bnd), boundary_frac=float(bnd.mean()),
                n_test=int(len(yt)))
