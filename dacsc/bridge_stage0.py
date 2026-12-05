"""Finite source-only subspace diagnostics; no safety or identifiability theorem."""
import numpy as np


FAMILIES = ('fourier', 'stripes', 'checker', 'gradient')


def procedural(image, foreground, family, seed):
    """Native uint8 RGB; preserve all masked pixels exactly, including geometry."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('uint8 HWC RGB required')
    if foreground.dtype != np.bool_ or foreground.shape != image.shape[:2]:
        raise ValueError('Boolean foreground mask in matching orientation required')
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    y, x = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing='ij')
    lo, hi = rng.uniform(16, 112, 3), rng.uniform(144, 240, 3)
    if family == 'fourier':
        value = sum(np.sin(2*np.pi*(fx*x+fy*y)+phase) for fx, fy, phase in
                    zip((2, 7, 19), (3, -11, 5), rng.uniform(0, 2*np.pi, 3))) / 6 + .5
    elif family == 'stripes':
        value = .5 + .5*np.sin(2*np.pi*(13*x+7*y)+rng.uniform(0, 2*np.pi))
    elif family == 'checker':
        value = ((np.floor(x*16)+np.floor(y*16)) % 2)
    elif family == 'gradient':
        value = .6*x+.4*y
    else:
        raise ValueError(family)
    texture = np.clip(np.rint(lo+(hi-lo)*value[..., None]), 0, 255).astype(np.uint8)
    out = image.copy()
    out[~foreground] = texture[~foreground]
    assert np.array_equal(out[foreground], image[foreground])
    return out


def covariance(deltas, axis):
    """Uncentered difference energy; equal weight per difference, then per token/channel."""
    if not deltas:
        raise ValueError('empty difference set')
    matrices = []
    for delta in deltas:
        x = np.asarray(delta, dtype=np.float64)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError('finite token x channel matrix required')
        matrices.append(x.T @ x/x.shape[0] if axis == 'channel' else x @ x.T/x.shape[1])
    return np.mean(matrices, axis=0)


def principal(cov, mass=.9):
    """Smallest numerical positive-support leading subspace reaching fixed energy mass."""
    if not 0 < mass <= 1:
        raise ValueError('energy mass outside (0,1]')
    c = np.asarray(cov, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not np.isfinite(c).all():
        raise ValueError('finite square energy matrix required')
    eigenvalues, q = np.linalg.eigh((c+c.T)/2)
    tol = np.finfo(float).eps*len(c)*max(float(np.max(np.abs(eigenvalues))), 1e-300)
    if eigenvalues.min() < -100*tol:
        raise ValueError('non-PSD energy')
    eigenvalues = np.maximum(eigenvalues[::-1], 0)
    q = q[:, ::-1]
    positive = int(np.sum(eigenvalues > tol))
    if not positive:
        return q[:, :0], eigenvalues
    k = min(positive, int(np.searchsorted(np.cumsum(eigenvalues), mass*eigenvalues.sum()))+1)
    return q[:, :k], eigenvalues


def orthogonalize(columns):
    a = np.asarray(columns, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError('nonfinite columns')
    if not a.shape[1]:
        return a.copy()
    q, s, _ = np.linalg.svd(a, full_matrices=False)
    # Columns supplied here are dimensionless orthonormal directions, not feature energy.
    return q[:, s > np.finfo(float).eps*max(a.shape)*max(float(s[0]), 1.)]


def protected_residual(background, protected):
    """Residualized U, NOT set intersection U intersect V-perp."""
    p = orthogonalize(protected)
    residual = background-p@(p.T@background)
    q = orthogonalize(residual)
    if q.shape[1] and np.max(np.abs(p.T@q), initial=0.) > 1e-8:
        raise ValueError('numerically unstable protection; stop, do not silently continue')
    return q


def energy_fraction(cov, basis):
    total = float(np.trace(cov))
    return None if total <= np.finfo(float).tiny else float(np.trace(basis.T@cov@basis)/total)


def diagnostics(bg, geo, u, v):
    cos = np.linalg.svd(u.T@v, compute_uv=False)
    return dict(background_rank=u.shape[1], geometry_rank=v.shape[1],
                background_energy_in_geometry=energy_fraction(bg, v),
                geometry_energy_in_background=energy_fraction(geo, u),
                principal_cosines=np.clip(cos, 0, 1).tolist(),
                principal_angles_degrees=np.degrees(np.arccos(np.clip(cos, 0, 1))).tolist(),
                background_token_or_channel_energy=(np.diag(bg)/np.trace(bg)).tolist() if np.trace(bg)>0 else None,
                geometry_token_or_channel_energy=(np.diag(geo)/np.trace(geo)).tolist() if np.trace(geo)>0 else None)


def project_difference(delta, basis):
    x = np.asarray(delta, dtype=np.float64)
    return (x@basis)@basis.T
