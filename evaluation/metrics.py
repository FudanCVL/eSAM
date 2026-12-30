import numpy as np


def compute_j(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Jaccard (IoU) for a single frame."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)


def compute_f(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """
    Boundary F-measure using the distance transform from the eSAM evaluation.

    Uses resolution-dependent boundary threshold:
        bound = ceil(0.008 * sqrt(H * W))
    """
    from scipy.ndimage import distance_transform_edt

    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0

    H, W = pred.shape
    bound = max(int(np.ceil(0.008 * np.sqrt(H * W))), 1)

    def get_boundary_dt(mask):
        dist_in = distance_transform_edt(mask)
        return (dist_in <= bound) & mask

    b_pred = get_boundary_dt(pred)
    b_gt = get_boundary_dt(gt)

    if b_pred.sum() == 0 and b_gt.sum() == 0:
        return 1.0

    dist_pred = distance_transform_edt(~b_pred)
    dist_gt = distance_transform_edt(~b_gt)

    prec = (dist_gt[b_pred] <= bound).sum() / (b_pred.sum() + 1e-8)
    rec = (dist_pred[b_gt] <= bound).sum() / (b_gt.sum() + 1e-8)

    if prec + rec < 1e-8:
        return 0.0
    return float(2 * prec * rec / (prec + rec))
