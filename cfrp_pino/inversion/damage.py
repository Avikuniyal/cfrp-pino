"""Turn a stiffness map into a list of damaged spots. Spec 8.8."""

import json
import numpy as np
from scipy import ndimage

EIGHT_CONNECTED = np.ones((3, 3))


def damage_mask(s, eta_ratio, s_thr=0.7, eta_thr=2.5):
    """Return True where a pixel is damaged: too soft OR too much damping."""
    mask = (s < s_thr) | (eta_ratio > eta_thr)                       
    mask = ndimage.binary_opening(mask, structure=np.ones((2, 2)))         
    labels, count = ndimage.label(mask, structure=EIGHT_CONNECTED)
    for k in range(1, count + 1):
        if (labels == k).sum() < 4:                                     
            mask[labels == k] = False                                   
    return mask


def describe(mask, s, dx): 
    """Return one dictionary per damaged spot. dx is the pixel size in meters."""
    labels, count = ndimage.label(mask, structure=EIGHT_CONNECTED)
    spots = []
    for k in range(1, count + 1):
        blob = labels == k                                            
        row, col = ndimage.center_of_mass(blob)
        area = blob.sum() * dx**2                                        
        spots.append({
            "x_mm": round(col * dx * 1000, 1),
            "y_mm": round(row * dx * 1000, 1),                          
            "area_cm2": round(area * 1e4, 2),
            "diameter_mm": round(2 * np.sqrt(area / np.pi) * 1000, 1),
            "mean_s": round(float(s[blob].mean()), 3),                 
        })
    return spots


if __name__ == "__main__":
    s, eta = np.ones((64, 64)), np.ones((64, 64))
    s[30:42, 14:26] = 0.4          # real damage
    eta[8:14, 40:46] = 3.0         # damaged, but only the damping shows it
    s[5, 50] = 0.1                 # a one-pixel speck
    s[50, 10:16] = 0.5             # a thin line
    mask = damage_mask(s, eta)
    print(mask.sum(), mask[5, 50], mask[50, 12])
    print(json.dumps(describe(mask, s, 0.3048 / 63), indent=2))