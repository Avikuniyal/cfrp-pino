"""Synthetic defect generator."""

import numpy as np
from scipy import ndimage


def fbh_multipliers(h_rem_frac):
    """Family A, thickness loss. h_rem_frac = remaining thickness / full thickness.
    Returns (s_global, s_local, r). Example: 0.5 -> (0.125, 0.125, 0.5)."""
    s_global = h_rem_frac**3
    s_local = h_rem_frac**3
    r = h_rem_frac
    return s_global, s_local, r


def delam_multipliers(d_frac):
    """Family B, delamination at depth fraction d_frac = d / h (tap side is d).
    Returns (s_global, s_local, r). Example: 0.5 -> (0.25, 0.125, 1.0)."""
    s_global = d_frac**3 + (1-d_frac)**3
    s_local = d_frac**3
    r = 1.0
    return s_global, s_local, r


def ellipse_mask(x, y, center, semi_axes, angle, taper_width):
    """Soft ellipse indicator on the grid.

    x, y:        float [N, N] node coordinates in m (from np.meshgrid).
    center:      (xc, yc) m.  semi_axes: (a1, a2) m.  angle: rad.
    taper_width: m (spec: half a grid cell).
    Returns float [N, N] in [0, 1]: ~1 inside, ~0 outside.
    """
    X = x-center[0]
    Y = y-center[1]
    u = X*np.cos(angle) + Y*np.sin(angle)
    v = -X*np.sin(angle) + Y*np.cos(angle)
    p = np.hypot((u / semi_axes[0]), (v / semi_axes[1]))
    r_eq = (semi_axes[0] * semi_axes[1])**0.5
    mask = 1/2 * (1-np.tanh((p-1)*r_eq/taper_width))
    return mask

def semi_axes_from(diam, aspect):
    """Semi-axes (a1, a2) with equivalent diameter 2*sqrt(a1*a2) = diam and a1/a2 = aspect.
    Example: diam 0.02, aspect 2 -> (0.014142, 0.007071)."""
    a1_a2_product = (diam/2)**2
    a1 = (a1_a2_product*aspect)**0.5
    a2 = a1/aspect
    return a1, a2


def draw_family(rng):
    """Pick a family 50/50 and its parameters (spec 6.1 step 5).
    Returns dict: family ('fbh' or 'delam'), depth_param, eta_factor, s_global, s_local, r.
    fbh: depth_param = h_rem_frac in [0.2, 0.75], eta_factor in [1, 2].
    delam: depth_param = d_frac in [0.15, 0.85], eta_factor in [2, 10]."""
    flip = rng.random()
    if flip < 0.5:
        family = 'fbh'
        depth_param = rng.uniform(0.2, 0.75)
        eta_factor = rng.uniform(1.0, 2.0)
        s_global, s_local, r = fbh_multipliers(depth_param)
    else:
        family = 'delam'
        depth_param = rng.uniform(0.15, 0.85)
        eta_factor = rng.uniform(2, 10)
        s_global, s_local, r = delam_multipliers(depth_param)

    family_dict = {"family": family, "depth_param": depth_param, "eta_factor": eta_factor, 
                   "s_global": s_global, "s_local": s_local, "r": r}
    return family_dict


def sample_defects(rng, x, y, W, n_probs=(0.15, 0.35, 0.30, 0.20),
                   diam_range=(0.008, 0.060), aspect_range=(1.0, 3.0),
                   margin=0.015, max_tries=50):
    """Draw 0-3 non-overlapping defects by rejection sampling.

    rng: numpy Generator (np.random.default_rng(seed)).
    x, y: [N, N] grid coordinates. W: panel width (m).
    Returns list of dicts, each with: center, semi_axes, angle, plus every key
    from draw_family().
    """
    dx= x[0,1] - x[0,0]
    occupied = np.zeros(x.shape, dtype=bool)
    defects = []
    n = rng.choice([0, 1, 2, 3], p=n_probs)
    for _ in range(n):
        placed = False
        for _ in range(max_tries):
            size = rng.uniform(*diam_range)
            aspect = rng.uniform(*aspect_range)
            a1,a2 = semi_axes_from(size, aspect)
            angle = rng.uniform(0, np.pi)
            xc = rng.uniform(margin, W-margin)
            yc = rng.uniform(margin, W-margin)
            mask = ellipse_mask(x,y,(xc,yc), (a1,a2), angle, dx/2)
            inside = mask > 0.5
            if((inside & occupied).any()):
                continue
            else:
                occupied = occupied | inside
                geometry = {"center": (xc, yc), "semi_axes": (a1,a2), "angle": angle}
                damage = draw_family(rng)
                defects.append({**geometry, **damage})
                placed = True
                break
        if not placed:
            break
    return defects
def background_field(rng, N, dx, sigma_frac=0.02, corr_len=0.050):
    """Smooth random thickness variation delta_h / h (spec 6.1 step 2).

    rng: numpy Generator. N: nodes per side. dx: grid spacing (m).
    sigma_frac: target std (0.02 = 2%). corr_len: patch size (m).
    Returns float32 [N, N] with mean 0 and std sigma_frac.
    """
    noise = rng.standard_normal((N,N))
    smooth = ndimage.gaussian_filter(noise, sigma=corr_len / dx)
    mean = np.mean(smooth)
    centered = smooth - mean
    stdev = np.std(centered)
    field = (centered * sigma_frac) / stdev
    return field.astype(np.float32)
def sample_panel(seed, N=64, W=0.3048, eta0=0.02, f_min=50.0, f_max=5000.0, n_freq=32,
                 sensor_xy=(0.095, 0.255), sensor_d=0.020, sensor_jitter=0.0015):
    """One complete synthetic panel (spec 6.1 steps 1-8).

    Returns dict:
        s_global, s_local, eta, r : float32 [N, N]
        defect_mask : uint8 [N, N]   (1 inside any defect)
        defect_id   : int16 [N, N]   (0 pristine, 1, 2, 3 = defect number)
        sensor_mask : uint8 [N, N]   (1 under the jittered sensor disc)
        freqs       : float32 [n_freq], log-uniform in [f_min, f_max]
        params      : dict (seed, E_mult, rho_mult, eta_mult, sensor_center, defects)
    """
    rng = np.random.default_rng(seed)
    dx = W / (N-1)
    coords = np.arange(N) * dx
    x, y = np.meshgrid(coords, coords)
    E_mult = rng.normal(1.0, 0.03)
    rho_mult = rng.normal(1.0, 0.02)
    eta_mult = rng.lognormal(0.0, 0.2)
    delta = background_field(rng, N, dx)
    s_bg = (1+delta)**3
    r_bg = 1+delta
    defects = sample_defects(rng, x, y, W)
    s_global = s_bg * E_mult
    s_local = s_bg * E_mult
    r = r_bg * rho_mult
    eta = np.full((N, N), eta0 * eta_mult)
    defect_mask = np.zeros((N,N), dtype=np.uint8)
    defect_id = np.zeros((N,N), dtype=np.int16)
    for k, d in enumerate(defects, start=1):
        soft = ellipse_mask(x, y, d["center"], d["semi_axes"], d["angle"], dx / 2)
        s_global = s_global * (1+soft*(d["s_global"]-1))
        s_local = s_local * (1+soft*(d["s_local"]-1))
        r = r * (1+soft*(d["r"]-1))
        eta = eta * (1+soft*(d["eta_factor"]-1))
        inside = soft > 0.5
        defect_mask[inside] = 1
        defect_id[inside] = k
    sx = sensor_xy[0] + rng.uniform(-sensor_jitter, sensor_jitter)
    sy = sensor_xy[1] + rng.uniform(-sensor_jitter, sensor_jitter)
    distance = np.hypot(x - sx, y - sy)
    sensor_mask = (distance <= sensor_d/2).astype(np.uint8)
    low = np.log10(f_min)
    high = np.log10(f_max)
    exponents = rng.uniform(low, high, size= n_freq)
    freqs = (10** exponents).astype(np.float32)
    params = {"seed": seed, "E_mult": E_mult, "rho_mult": rho_mult, 
              "eta_mult": eta_mult, "sensor_center": (sx, sy), "defects": defects}
    return {"s_global": s_global.astype(np.float32), "s_local": s_local.astype(np.float32), 
            "eta": eta.astype(np.float32), "r": r.astype(np.float32), 
            "defect_mask": defect_mask, "defect_id": defect_id, "sensor_mask": sensor_mask,
            "freqs": freqs, "params": params}