"""Cluster-based intervals and sign-flip tests for per-window errors."""
import math
import operator
import warnings
import numpy as np

MIN_DRAWS = 100        # fewer draws cannot support a 95% interval or a p-value near 0.01
WARN_CLUSTERS = 6      # with 5 clusters or fewer the exact two-sided p-value cannot fall below 2 / 2**5 = 0.0625


def _errors(values, name):
    if np.ma.is_masked(values):
        raise ValueError(f"{name} has masked entries; remove these windows from both error vectors and the clusters")
    if np.asarray(values).dtype.kind not in "iufO":
        raise ValueError(f"{name} must contain real numbers")
    try:
        x = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be a one-dimensional numeric vector") from e
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional vector, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return x


def _cluster_index(labels, n):
    """Map labels to 0..k-1. Labels must be all integers (integer-valued floats are accepted) or all nonempty strings."""
    if np.ma.is_masked(labels):
        raise ValueError("cluster has masked entries")
    if isinstance(labels, (str, bytes)) or np.ndim(labels) == 0:
        raise ValueError("cluster must be a one-dimensional vector with one label per window")
    if np.asarray(labels).dtype.kind not in "iufUOT":
        raise ValueError("cluster labels must be integers or strings")
    items = labels.tolist() if isinstance(labels, np.ndarray) else [x.item() if isinstance(x, np.generic) else x for x in labels]
    if np.ndim(labels) != 1 or len(items) != n:
        raise ValueError(f"cluster must be a vector of {n} labels, one per window, got shape {np.shape(labels)}")
    if all(isinstance(x, str) for x in items):
        if not all(x.strip() for x in items):
            raise ValueError("cluster contains empty labels")
    elif all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in items):
        if not all(isinstance(x, int) or (math.isfinite(x) and x == int(x)) for x in items):
            raise ValueError("numeric cluster labels must be finite whole numbers")
        items = [int(x) for x in items]
    else:
        raise ValueError("cluster labels must be all integers or all strings, without missing values")
    code = {}
    return np.array([code.setdefault(x, len(code)) for x in items]), sorted(code), code


def _draws(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        value = operator.index(value)
    except TypeError as e:
        raise ValueError(f"{name} must be an integer") from e
    if value < MIN_DRAWS:
        raise ValueError(f"{name} must be at least {MIN_DRAWS}, got {value}")
    return value


def paired_clusters(error_a, error_b, cluster, equal_weight=False, n_boot=10000, n_perm=100000, seed=0):
    """Compare per-window errors of two methods with clusters (scenes or vehicles) as units.

    error_a, error_b: finite vectors of equal length, one entry per window. Shapes are never broadcast.
    cluster: one integer or string label per window, at least two different labels.
    equal_weight: False weights windows equally, True gives every cluster the same weight.
    n_boot, n_perm: numbers of bootstrap draws and sign flips, at least MIN_DRAWS each.

    Returns the difference A - B, its 95% percentile bootstrap interval, the two-sided Monte Carlo
    p-value (hits + 1) / (n_perm + 1), and the number of clusters. Invalid input raises ValueError
    before any random draw. A RuntimeWarning is issued below WARN_CLUSTERS clusters."""
    a, b = _errors(error_a, "error_a"), _errors(error_b, "error_b")
    if a.shape != b.shape:
        raise ValueError(f"error_a and error_b must have the same length, got {a.size} and {b.size}")
    if not isinstance(equal_weight, (bool, np.bool_)):
        raise ValueError("equal_weight must be True or False")
    n_boot, n_perm = _draws(n_boot, "n_boot"), _draws(n_perm, "n_perm")
    first, ordered, code = _cluster_index(cluster, a.size)
    n = len(ordered)
    if n < 2:
        raise ValueError("at least two clusters are needed")
    rank = np.empty(n, dtype=int)
    rank[[code[x] for x in ordered]] = np.arange(n)   # sorted label order, so results do not depend on the row order
    inv = rank[first]
    with np.errstate(over="ignore", invalid="ignore"):
        d = a - b
        scale = np.abs(d).sum()
    if not np.isfinite(scale):
        raise ValueError("the differences overflow double precision")
    if n < WARN_CLUSTERS:
        warnings.warn(f"only {n} clusters: the interval is unreliable and the exact p-value cannot fall below {2.0 ** (1 - n):.3g}", RuntimeWarning, stacklevel=2)

    count = np.bincount(inv, minlength=n).astype(float)
    total = np.bincount(inv, weights=d, minlength=n)
    num, den = (total / count, np.ones(n)) if equal_weight else (total, count)
    rng = np.random.default_rng(seed)
    boot = []
    for s in range(0, n_boot, 1000):
        i = rng.integers(0, n, (min(1000, n_boot - s), n))
        boot.append(num[i].sum(1) / den[i].sum(1))
    observed, tol, hits = abs(num.sum()), 1e-12 * np.abs(num).sum(), 0   # the tolerance keeps exact ties despite rounding
    for s in range(0, n_perm, 5000):
        sign = rng.choice([-1.0, 1.0], (min(5000, n_perm - s), n))
        hits += int((np.abs((sign * num).sum(1)) >= observed - tol).sum())   # no matmul: some BLAS builds emit false warnings
    return dict(difference=float(num.sum() / den.sum()), interval=[float(v) for v in np.percentile(np.concatenate(boot), [2.5, 97.5])],
                p=(hits + 1) / (n_perm + 1), clusters=n)
