"""Statistics: paired bootstrap CIs, sign-flip permutation tests, Holm correction, Spearman with
bootstrap CI, mixed-effects regression (prompt random intercept), grouped-CV logistic AUROC, power."""
from __future__ import annotations

import math
import warnings

import numpy as np


def bootstrap_ci(x, stat=np.median, n_boot=10000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    bs = np.apply_along_axis(stat, 1, x[idx]) if stat not in (np.mean, np.median) else \
        (x[idx].mean(1) if stat is np.mean else np.median(x[idx], axis=1))
    return float(stat(x)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def bootstrap_fn_ci(n, fn, n_boot=10000, alpha=0.05, seed=0):
    """CI for an arbitrary statistic of resampled prompt indices: fn(idx) -> float."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = fn(np.arange(n))
    vals = np.array([fn(rng.integers(0, n, size=n)) for _ in range(n_boot)], float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return point, float("nan"), float("nan")
    return float(point), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def perm_test_paired(a, b, n_perm=10000, seed=0, alternative="greater"):
    """H0: E[a-b] = 0; sign-flip permutation on paired differences. Returns (mean diff, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    if len(d) == 0:
        return float("nan"), float("nan")
    obs = d.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(1)
    if alternative == "greater":
        p = (1 + np.sum(null >= obs)) / (n_perm + 1)
    elif alternative == "less":
        p = (1 + np.sum(null <= obs)) / (n_perm + 1)
    else:
        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_perm + 1)
    return float(obs), float(p)


def holm(pvals: dict) -> dict:
    items = [(k, v) for k, v in pvals.items() if v == v]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    for k, v in pvals.items():
        out.setdefault(k, float("nan"))
    return out


def spearman_ci(x, y, n_boot=10000, seed=0):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y) | np.isinf(x) | np.isinf(y))
    x, y = x[m], y[m]
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return dict(rho=float("nan"), lo=float("nan"), hi=float("nan"), p=float("nan"), n=int(len(x)))
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(min(n_boot, 2000)):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i])[0])
    return dict(rho=float(rho), lo=float(np.nanquantile(bs, 0.025)) if bs else float("nan"),
                hi=float(np.nanquantile(bs, 0.975)) if bs else float("nan"), p=float(p), n=int(len(x)))


def mixed_effects(df, y, x, group):
    """y ~ x + (1 | group). Returns slope, se, p (statsmodels MixedLM); falls back to OLS cluster SE."""
    d = df[[y, x, group]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 8 or d[group].nunique() < 3:
        return dict(slope=float("nan"), se=float("nan"), p=float("nan"), n=int(len(d)), method="none")
    try:
        import statsmodels.formula.api as smf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = smf.mixedlm(f"{y} ~ {x}", d, groups=d[group]).fit(reml=True, method="lbfgs")
        return dict(slope=float(r.params[x]), se=float(r.bse[x]), p=float(r.pvalues[x]), n=int(len(d)), method="mixedlm")
    except Exception:
        try:
            import statsmodels.formula.api as smf
            r = smf.ols(f"{y} ~ {x}", d).fit(cov_type="cluster", cov_kwds={"groups": d[group].astype("category").cat.codes})
            return dict(slope=float(r.params[x]), se=float(r.bse[x]), p=float(r.pvalues[x]), n=int(len(d)), method="ols-cluster")
        except Exception as e:
            return dict(slope=float("nan"), se=float("nan"), p=float("nan"), n=int(len(d)), method=f"failed:{e}")


def mixed_effects_adjusted(df, y, x, covs, group):
    """y ~ x + covs + (1 | group): slope of x after controlling for covariates (e.g. FVU, KL)."""
    covs = [c for c in covs if c in df and df[c].notna().sum() > 0 and df[c].nunique() > 1]
    d = df[[y, x, group] + covs].replace([np.inf, -np.inf], np.nan).dropna()
    nan = dict(slope=float("nan"), se=float("nan"), p=float("nan"), n=int(len(d)), covariates=",".join(covs))
    if len(d) < 8 + len(covs) or d[group].nunique() < 3:
        return dict(nan, method="none")
    f = f"{y} ~ {x}" + "".join(f" + {c}" for c in covs)
    import statsmodels.formula.api as smf
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = smf.mixedlm(f, d, groups=d[group]).fit(reml=True, method="lbfgs")
        meth = "mixedlm"
    except Exception:
        try:
            r = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": d[group].astype("category").cat.codes})
            meth = "ols-cluster"
        except Exception as e:
            return dict(nan, method=f"failed:{e}")
    return dict(slope=float(r.params[x]), se=float(r.bse[x]), p=float(r.pvalues[x]), n=int(len(d)),
                covariates=",".join(covs), method=meth)


def trend_test(D, order, n_perm=10000, seed=0):
    """Paired monotone-trend test. D: [prompts x conditions] with columns in the hypothesised increasing order.
    Per prompt, Kendall tau between condition rank and value; sign-flip permutation test that mean tau > 0
    (a Page-style test that uses every prompt as its own control)."""
    from scipy.stats import kendalltau
    D = np.asarray(D, float)
    D = D[~np.isnan(D).any(axis=1)]
    if len(D) < 3 or D.shape[1] < 2:
        return dict(n=int(len(D)), mean_tau=float("nan"), p=float("nan"))
    taus = []
    for row in D:
        t = kendalltau(np.arange(D.shape[1]), row).statistic if np.ptp(row) > 0 else 0.0
        taus.append(0.0 if t != t else t)
    taus = np.array(taus)
    m, p = perm_test_paired(taus, np.zeros_like(taus), n_perm, seed)
    return dict(n=int(len(D)), mean_tau=float(m), p=float(p), order=list(order))


def grouped_cv_auroc(X, y, groups, folds=5, seed=0):
    """Logistic regression, GroupKFold (no prompt group in both train and test). Returns AUROC,
    out-of-fold scores (for the ROC curve), and a bootstrap CI over rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, groups = np.asarray(X, float), np.asarray(y, int), np.asarray(groups)
    if len(np.unique(y)) < 2 or len(y) < 6:
        return dict(auroc=float("nan"), lo=float("nan"), hi=float("nan"), n=int(len(y)),
                    n_pos=int(y.sum()), scores=None)
    k = max(2, min(folds, len(np.unique(groups))))
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            oof[te] = y[tr].mean()
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, oof)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            bs.append(roc_auc_score(y[i], oof[i]))
    return dict(auroc=float(auc), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)),
                n=int(len(y)), n_pos=int(y.sum()), scores=oof)


def raw_auroc(score, y):
    from sklearn.metrics import roc_auc_score
    score, y = np.asarray(score, float), np.asarray(y, int)
    m = ~np.isnan(score)
    if len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], score[m]))


def power_paired_proportions(n=200, diff=0.10, discordant=0.30, alpha=0.05):
    """Approximate power of McNemar's test for a difference `diff` between two paired proportions
    with total discordance `discordant` (Connor 1987 normal approximation)."""
    from scipy.stats import norm
    pd_, psi = discordant, diff
    if psi >= pd_:
        return 1.0
    za = norm.ppf(1 - alpha / 2)
    num = math.sqrt(n * psi ** 2) - za * math.sqrt(pd_)
    den = math.sqrt(pd_ - psi ** 2)
    return float(norm.cdf(num / den))
