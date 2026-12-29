"""Detection metrics."""

import numpy as np
from scipy import ndimage

EIGHT_CONNECTED = np.ones((3, 3))


def dice(gt_id, pred_mask):
    """2|G & P| / (|G| + |P|), G = all defect pixels. Both empty -> 1.0.
    Example: 0.4444."""
    n_defect = np.count_nonzero(gt_id)
    n_pred = np.count_nonzero(pred_mask)
    overlap = np.count_nonzero((pred_mask>0) & (gt_id>0))
    total = n_defect + n_pred
    if(total == 0):
        return 1.0
    return 2*overlap /(total)


def false_alarm_fraction(gt_id, pred_mask):
    """|P outside every defect| / |pristine pixels|. No pristine pixels -> 0.0.
    Example: 0.1569."""    
    false_pixel = np.count_nonzero((pred_mask>0) & (gt_id==0))
    pristine = np.count_nonzero(gt_id==0)
    if(pristine == 0):
        return 0.0
    return false_pixel / pristine


def per_defect_recall(gt_id, pred_mask, min_overlap=0.5):
    """Defect d is detected if (flagged pixels of d) / (pixels of d) >= min_overlap.
    Returns (n_detected, n_total, detected_dict).
    Example: (1, 2, {1: True, 2: False})."""
    defect_ids = np.unique(gt_id)    
    detected_dict = {}
    for id_ in defect_ids:
        if(id_ == 0):
            continue
        n_flagged = np.count_nonzero((pred_mask > 0) & (gt_id == id_))
        total_defect = np.count_nonzero(gt_id == id_)
        share = n_flagged / total_defect
        if share >= min_overlap:
            detected_dict[int(id_)] = True
        else:
            detected_dict[int(id_)] = False
    n_detected = sum(detected_dict.values())
    n_count = len(detected_dict)
    return n_detected, n_count, detected_dict


def component_precision(gt_id, pred_mask, min_overlap=0.3):
    """Blob k is a true positive if (pixels of k on any defect) / (pixels of k) >= min_overlap.
    Returns (n_true_pos, n_false_pos).
    Example: (1, 1)."""
    n_true_pos = 0
    n_false_pos = 0
    labels, counts = ndimage.label(pred_mask, structure=EIGHT_CONNECTED)    
    for k in range(1, counts+1):
        blob = labels == k
        size = np.count_nonzero(blob)
        n_blobdefect = np.count_nonzero(blob & (gt_id>0))
        share = n_blobdefect / size
        if share >= min_overlap:
            n_true_pos = n_true_pos+1
        else:
            n_false_pos = n_false_pos+1
    return n_true_pos, n_false_pos


def centroid_errors(gt_id, pred_mask, dx):
    """For each DETECTED defect: distance in meters between its centroid and the
    centroid of the blob that overlaps it most.
    Returns {d: meters}. Example with dx = 0.005: {1: 0.00608}."""
    raise NotImplementedError


def recall_by_size(gt_id, pred_mask, dx, bins_mm=(8, 15, 25, 40, 60)):
    """Equivalent diameter = 2*sqrt(area/pi), area = pixels * dx^2.
    Returns list of (bin_low_mm, bin_high_mm, n_detected, n_total).
    Example: [(8, 15, 0, 1), (15, 25, 1, 1), (25, 40, 0, 0), (40, 60, 0, 0)]."""
    raise NotImplementedError
