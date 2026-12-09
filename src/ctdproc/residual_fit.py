"""Least-squares fits of the residual between bottle and CTD conductivity.

The residual is y = bottle - CTD at each bottle stop. A model is a set of terms
(a constant, pressure P, the CTD conductivity C, optionally temperature T) and the
correction added to the CTD conductivity is the fitted sum of those terms:

    C_corrected = C + c0 + cp1*P + cc1*C + ct1*T

This is the form used by ctdcal (https://github.com/SIO-ODF/ctdcal), Copyright (c)
2017-2025, The SIO-ODF working group and contributors, BSD 3-clause. The code here is an
independent re-implementation of the method, not affiliated with or endorsed by its
authors. See THIRD_PARTY_NOTICES.md.

Every standard deviation uses the degrees of freedom written out in the function that
computes it, never a library default.
"""

import numpy as np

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
    """Ordinary least squares y = x @ coefficients.

    With n - k < 1 (n rows, k columns), or columns that are not independent, the
    coefficients and the residual sum of squares are NaN.

    INPUT:
      y  =  response                          [ array, length n ]
      x  =  design matrix                       [ array, n by k ]

    OUTPUT:
      coefficients, residual sum of squares, n - k                  [ array, float, int ]
    """
    y = np.asarray(y, dtype=float)
    n, k = x.shape
    dof = n - k
    if dof < 1 or np.linalg.matrix_rank(x) < k:
        return np.full(k, np.nan), float("nan"), dof
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ coefficients
    return coefficients, float(residual @ residual), dof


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
        coefficients, rss, dof = fit_terms(y[keep], x[keep])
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


def fit_model(name, y, pressure, conductivity, temperature):
    """Fit one model of MODELS and describe the fit.

    INPUT:
      name          =  model name                                         [ str ]
      y             =  bottle minus CTD conductivity                        [ array, S/m ]
      pressure, conductivity, temperature  =  CTD values at the bottles     [ arrays ]

    OUTPUT:
      dict with name, terms, n, k, rss, rms_after (sqrt(RSS / n)), and for each term its
      coefficient under COEF_NAMES (NaN when the model lacks it)             [ dict ]
    """
    terms = MODELS[name]
    x = design_matrix(terms, pressure, conductivity, temperature)
    coefficients, rss, _ = fit_terms(y, x)
    n, k = x.shape
    result = {
        "model": name,
        "terms": terms,
        "n": n,
        "k": k,
        "rss": rss,
        "rms_after": float(np.sqrt(rss / n)) if np.isfinite(rss) else float("nan"),
        "coefficients": coefficients,
    }
    for coef_name in COEF_NAMES.values():
        result[coef_name] = float("nan")
    for term, value in zip(terms, coefficients):
        result[COEF_NAMES[term]] = float(value)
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
