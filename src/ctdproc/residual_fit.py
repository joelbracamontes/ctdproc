"""Least-squares fits of the residual between bottle and CTD conductivity.

The residual is y = bottle - CTD at each bottle stop. A model is a set of terms
(a constant, pressure P, the CTD conductivity C, optionally temperature T) and the
correction added to the CTD conductivity is the fitted sum of those terms:

    C_corrected = C + c0 + cp1*P + cc1*C + ct1*T

This is the form used by ctdcal (https://github.com/SIO-ODF/ctdcal), Copyright (c)
2017-2025, The SIO-ODF working group and contributors, BSD 3-clause. The code here is an
independent re-implementation of the method, not affiliated with or endorsed by its
authors. See THIRD_PARTY_NOTICES.md.

Every standard error and standard deviation uses the degrees of freedom n - k written
out in the function that computes it, never a library default.
"""

import numpy as np
from scipy.stats import f as _f_dist

#: Model name -> terms, in the order of the design-matrix columns. '1' is the constant,
#: 'P' pressure [dbar], 'C' CTD conductivity, 'T' CTD temperature. 'gain' has no constant:
#: it is the through-the-origin gain of the slope finder, written as cc1 = m - 1.
MODELS = {
    "gain": ("C",),
    "offset": ("1",),
    "offset_P": ("1", "P"),
    "gain_offset": ("1", "C"),
    "gain_offset_P": ("1", "P", "C"),
    "gain_offset_P_T": ("1", "P", "C", "T"),
}

#: Term -> coefficient name used in reports and in the cond_polyfit step.
COEF_NAMES = {"1": "c0", "P": "cp1", "C": "cc1", "T": "ct1"}

#: Largest absolute residual still counted as good, from the deepest band to the shallowest,
#: in S/m (0.002, 0.005, 0.010 and 0.020 mS/cm), and the pressures [dbar] between the bands.
BAND_THRESHOLDS = (0.0002, 0.0005, 0.001, 0.002)
BAND_EDGES = (2000.0, 1000.0, 500.0)

#: A variance inflation factor above this means the coefficients of that model are not
#: separately determined.
VIF_WARNING = 10.0


def design_matrix(terms, pressure, conductivity, temperature):
    """Build the design matrix of a model, one column per term.

    INPUT:
      terms         =  term names from MODELS, e.g. ('1', 'P', 'C')       [ tuple of str ]
      pressure      =  CTD pressure at each bottle                          [ array, dbar ]
      conductivity  =  CTD conductivity at each bottle                       [ array, S/m ]
      temperature   =  CTD temperature at each bottle                         [ array, C ]

    OUTPUT:
      matrix with len(pressure) rows and len(terms) columns                  [ array ]
    """
    columns = {
        "1": np.ones(len(pressure)),
        "P": np.asarray(pressure, dtype=float),
        "C": np.asarray(conductivity, dtype=float),
        "T": np.asarray(temperature, dtype=float),
    }
    return np.column_stack([columns[t] for t in terms])


def fit_terms(y, x):
    """Ordinary least squares y = x @ coefficients, with standard errors.

    The standard errors are sqrt(diag(s2 * inv(x.T @ x))) with s2 = RSS / (n - k), n the
    number of rows and k the number of columns. With n - k < 1, or columns that are not
    independent, the coefficients and errors are NaN.

    INPUT:
      y  =  response                          [ array, length n ]
      x  =  design matrix                       [ array, n by k ]

    OUTPUT:
      coefficients, standard errors, residual sum of squares, n - k         [ array, array, float, int ]
    """
    y = np.asarray(y, dtype=float)
    n, k = x.shape
    dof = n - k
    nan = np.full(k, np.nan)
    if dof < 1 or np.linalg.matrix_rank(x) < k:
        return nan, nan.copy(), float("nan"), dof
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ coefficients
    rss = float(residual @ residual)
    covariance = (rss / dof) * np.linalg.inv(x.T @ x)
    return coefficients, np.sqrt(np.diag(covariance)), rss, dof


def nested_f_p_value(rss_reduced, k_reduced, rss_full, k_full, n):
    """P-value of the F-test that the extra terms of the full model are needed.

    F = ((RSS_reduced - RSS_full) / (k_full - k_reduced)) / (RSS_full / (n - k_full)),
    compared with the F distribution of (k_full - k_reduced, n - k_full) degrees of
    freedom. The reduced model must be the full one with terms removed.

    INPUT:
      rss_reduced, rss_full  =  residual sums of squares               [ float ]
      k_reduced, k_full      =  number of fitted terms                   [ int ]
      n                      =  number of bottles                          [ int ]

    OUTPUT:
      p-value, or NaN when n - k_full < 1 or the full model fits exactly   [ float ]
    """
    dof_full = n - k_full
    extra = k_full - k_reduced
    if dof_full < 1 or extra < 1 or not np.isfinite(rss_full) or rss_full <= 0:
        return float("nan")
    f_value = ((rss_reduced - rss_full) / extra) / (rss_full / dof_full)
    return float(_f_dist.sf(f_value, extra, dof_full))


def variance_inflation(predictors):
    """Variance inflation factor of each predictor against the others.

    For predictor j, 1 / (1 - R2_j), where R2_j comes from regressing it on a constant and
    all the other predictors. A value near 1 means the predictor is independent of the
    rest, above 10 means the fit cannot tell it apart from them.

    INPUT:
      predictors  =  name -> values, at least two entries              [ dict of array ]

    OUTPUT:
      name -> factor, inf for an exactly dependent predictor              [ dict of float ]
    """
    names = list(predictors)
    factors = {}
    for name in names:
        target = np.asarray(predictors[name], dtype=float)
        others = [np.asarray(predictors[o], dtype=float) for o in names if o != name]
        x = np.column_stack([np.ones(len(target))] + others)
        coefficients = np.linalg.lstsq(x, target, rcond=None)[0]
        residual = target - x @ coefficients
        rss = float(residual @ residual)
        tss = float(np.sum((target - target.mean()) ** 2))
        r2 = 1.0 - rss / tss if tss > 0 else 1.0
        factors[name] = float("inf") if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return factors


def sigma_clip(y, x, n_sigma=3.0, max_iter=20):
    """Iterative rejection of bottles whose residual from a fitted model is large.

    The model is fitted to the bottles still kept, s = sqrt(RSS / (n_kept - k)), and any
    kept bottle with |residual| > n_sigma * s is dropped. This repeats until nothing more
    is dropped, or max_iter passes.

    INPUT:
      y        =  response                                    [ array, length n ]
      x        =  design matrix of the model used to judge        [ array, n by k ]
      n_sigma  =  rejection limit in standard deviations           [ float ]
      max_iter =  most passes                                       [ int ]

    OUTPUT:
      True for each bottle kept                                       [ bool array ]
    """
    y = np.asarray(y, dtype=float)
    keep = np.ones(len(y), dtype=bool)
    k = x.shape[1]
    for _ in range(max_iter):
        n_kept = int(keep.sum())
        coefficients, _, rss, dof = fit_terms(y[keep], x[keep])
        if dof < 1 or not np.isfinite(rss) or rss == 0:
            break
        s = np.sqrt(rss / dof)
        outside = keep & (np.abs(y - x @ coefficients) > n_sigma * s)
        if not outside.any() or n_kept - int(outside.sum()) <= k:
            break
        keep &= ~outside
    return keep


def two_pass_clip(y, n_sigma_first=2.0, n_sigma_second=4.0):
    """Two-pass rejection of extreme residuals, before any fit.

    Pass 1 marks values more than n_sigma_first standard deviations from the mean. Pass 2
    takes the mean and standard deviation of the unmarked values only and rejects values
    more than n_sigma_second of those from that mean. Standard deviations use n - 1.

    INPUT:
      y               =  residuals                                [ array ]
      n_sigma_first   =  limit of the first pass                     [ float ]
      n_sigma_second  =  limit of the second pass                     [ float ]

    OUTPUT:
      True for each value kept                                         [ bool array ]
    """
    y = np.asarray(y, dtype=float)
    if len(y) < 3:
        return np.ones(len(y), dtype=bool)
    marked = np.abs(y - y.mean()) > n_sigma_first * y.std(ddof=1)
    rest = y[~marked]
    if len(rest) < 2:
        return np.ones(len(y), dtype=bool)
    return ~(np.abs(y - rest.mean()) > n_sigma_second * rest.std(ddof=1))


def depth_band_flags(
    residual, pressure, thresholds=BAND_THRESHOLDS, edges=BAND_EDGES
):
    """Flag each bottle 2 (good) or 3 (questionable) by a residual limit that depends on depth.

    The limit is thresholds[0] below edges[0], thresholds[1] down to edges[1],
    thresholds[2] down to edges[2], and thresholds[3] at or above edges[2]. A bottle with
    a larger absolute residual is questionable. A bottle without a finite residual or
    pressure is flagged 9.

    INPUT:
      residual    =  bottle minus corrected CTD conductivity              [ array, S/m ]
      pressure    =  CTD pressure at each bottle                            [ array, dbar ]
      thresholds  =  four limits, deep to shallow                            [ tuple, S/m ]
      edges       =  three pressures, deep to shallow                         [ tuple, dbar ]

    OUTPUT:
      flag per bottle                                                          [ int array ]
    """
    residual = np.asarray(residual, dtype=float)
    pressure = np.asarray(pressure, dtype=float)
    limit = np.full(len(residual), thresholds[3])
    limit[pressure > edges[2]] = thresholds[2]
    limit[pressure > edges[1]] = thresholds[1]
    limit[pressure > edges[0]] = thresholds[0]
    flags = np.where(np.abs(residual) > limit, 3, 2)
    flags[~(np.isfinite(residual) & np.isfinite(pressure))] = 9
    return flags


def fit_model(name, y, pressure, conductivity, temperature):
    """Fit one model of MODELS and describe the fit.

    INPUT:
      name          =  model name                                         [ str ]
      y             =  bottle minus CTD conductivity                        [ array, S/m ]
      pressure, conductivity, temperature  =  CTD values at the bottles     [ arrays ]

    OUTPUT:
      dict with name, terms, n, k, rss, rms_after (sqrt(RSS / n)), sigma (sqrt(RSS / (n - k))),
      and for each term its coefficient under COEF_NAMES (NaN when the model lacks it)
      plus 'se_<coefficient>'                                                [ dict ]
    """
    terms = MODELS[name]
    x = design_matrix(terms, pressure, conductivity, temperature)
    coefficients, errors, rss, dof = fit_terms(y, x)
    n, k = x.shape
    result = {
        "model": name,
        "terms": terms,
        "n": n,
        "k": k,
        "rss": rss,
        "rms_after": float(np.sqrt(rss / n)) if np.isfinite(rss) else float("nan"),
        "sigma": float(np.sqrt(rss / dof)) if dof >= 1 and np.isfinite(rss) else float("nan"),
        "coefficients": coefficients,
    }
    for coef_name in COEF_NAMES.values():
        result[coef_name] = float("nan")
        result["se_" + coef_name] = float("nan")
    for term, value, error in zip(terms, coefficients, errors):
        result[COEF_NAMES[term]] = float(value)
        result["se_" + COEF_NAMES[term]] = float(error)
    return result


def correction(result, pressure, conductivity, temperature):
    """Correction that a fitted model adds to the CTD conductivity.

    INPUT:
      result        =  output of fit_model                                  [ dict ]
      pressure, conductivity, temperature  =  CTD values to correct           [ arrays ]

    OUTPUT:
      value to add to each conductivity                                       [ array, S/m ]
    """
    x = design_matrix(result["terms"], pressure, conductivity, temperature)
    return x @ result["coefficients"]
