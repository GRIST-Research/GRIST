"""Bounds from the paper and the optimal weights of the ranking term.

Every function checks the domain and shape of its input and raises ValueError instead of returning a misleading number."""
import numpy as np


def _real(value, name, max_ndim):
    if np.ma.is_masked(value) or np.asarray(value).dtype.kind not in "iufO":
        raise ValueError(f"{name} must contain real numbers and no masked entries")
    try:
        x = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be numeric") from e
    if x.ndim > max_ndim or x.size == 0:
        raise ValueError(f"{name} must be " + ("a scalar" if max_ndim == 0 else "a scalar or a nonempty vector") + f", got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")
    return x


def _gate_arguments(sigma, tau, dof):
    s, t, d = _real(sigma, "sigma", 1), _real(tau, "tau", 0), _real(dof, "dof", 0)
    if (s < 0).any():
        raise ValueError("sigma must not be negative")
    if t < 0:
        raise ValueError("tau must not be negative")
    if d < 1 or d != np.floor(d):
        raise ValueError("dof must be a positive whole number")
    return s, float(t), int(d)


def opening_lower_bound(sigma, tau, dof):
    """Lower bound on P(gate open) for i.i.d. Gaussian position noise and any underlying motion.

    sigma: noise level in m, a scalar or a vector. tau: threshold in m^2. dof: pooled degrees of freedom D.
    The bound is zero at sigma = 0, where the proposition makes no statement."""
    from scipy.stats import chi2
    s, t, d = _gate_arguments(sigma, tau, dof)
    positive = s > 0
    out = np.where(positive, chi2.sf(d * t / np.where(positive, s, 1.0) ** 2, d), 0.0)
    return out if out.ndim else float(out)


def miss_upper_bound(sigma, tau, dof):
    """Chernoff bound on P(gate closed); valid for sigma**2 > tau. Arguments as in opening_lower_bound."""
    s, t, d = _gate_arguments(sigma, tau, dof)
    if (s ** 2 <= t).any():
        raise ValueError("requires sigma**2 > tau")
    r = t / s ** 2
    out = np.asarray((r * np.exp(1 - r)) ** (d / 2))
    return out if out.ndim else float(out)


def ranking_weights(expected_cost, temperature):
    """Unique minimizer of sum(p*m) + T*sum(p*log p) over the simplex, for the modes of one window.

    expected_cost: nonempty finite vector with one cost per mode. A matrix is rejected; call the function once per window.
    temperature: positive scalar T in the unit of the cost."""
    m, t = _real(expected_cost, "expected_cost", 1), _real(temperature, "temperature", 0)
    if m.ndim != 1:
        raise ValueError("expected_cost must be a vector with one cost per mode")
    if t <= 0:
        raise ValueError("temperature must be positive")
    with np.errstate(over="ignore", under="ignore"):   # very large costs correctly give weight zero
        p = np.exp(-(m - m.min()) / float(t))
    return p / p.sum()
