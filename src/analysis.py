"""
Collector Bias Analysis — Daily Novelty Counts Model

Framework:
  k_d = number of distinct new types introduced on day d
        (types not seen on any prior collection day)
  n_d = number of distinct types seen on day d

  Both quantities are set operations, fully independent of within-day
  recording order. This resolves the ordering ambiguity that arises when
  multiple items are recorded on the same day.

  Neutral baseline: permutation null over raw labels
    Shuffle all type-label assignments globally (keeping the day structure —
    i.e. which items fall on which date — fixed), recompute (k_d, n_d) per
    day, repeat n_permutations times.

    mu_d    = E_pi[k_d / n_d]       expected novelty rate at day d
    sigma_d = SD_pi[k_d / n_d]

    mu_d is invariant to permutation order — it is a property of the
    (labels, day-structure) multiset, not of any specific ordering.

  Continuous bias portrait — Bayesian GP logistic regression:
    beta_d ~ GP(0, Matern52(ls, eta))   [HSGP approximation]
    logit(p_d) = logit(mu_d) + beta_d   [mu_d as fixed offset]
    k_d ~ Binomial(n_d, p_d)

    beta_d > 0 : exploration bias (more new types than null expects)
    beta_d < 0 : exploitation bias (fewer new types than null expects)

    Returns posterior mean and 94% HDI over beta_d.

Input format:
    collections dict: { collector_name: (labels, dates) }
      labels : np.ndarray of type identifiers (strings or ints), shape (N,)
      dates  : np.ndarray of np.datetime64, shape (N,), sorted ascending
"""

import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit
from scipy.stats import pearsonr
import pymc as pm
import arviz as az


# ---------------------------------------------------------------------------
# 0. Novelty observation array (used by demo simulation)
# ---------------------------------------------------------------------------

def novelty_observation_array(labels: np.ndarray) -> np.ndarray:
    """
    Convert a sequence of type labels into a binary novelty array.
    z[t] = 1 if labels[t] has not been seen before position t, else 0.
    By definition z[0] = 1 always.
    """
    seen = set()
    z = np.zeros(len(labels), dtype=float)
    for i, label in enumerate(labels):
        if label not in seen:
            z[i] = 1
            seen.add(label)
    return z


# ---------------------------------------------------------------------------
# 1. Daily aggregation
# ---------------------------------------------------------------------------

def daily_novelty_counts(labels: np.ndarray,
                         dates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate item-level observations to daily novelty counts.

    For each collection day, counts the number of distinct types seen (n_d)
    and how many of those are new — not seen on any prior day (k_d).
    Both quantities are order-independent within a day.

    Parameters
    ----------
    labels : type-label sequence, shape (N,)
    dates  : np.datetime64 array, shape (N,), sorted ascending

    Returns
    -------
    days : shape (D,)  -- unique collection dates, sorted
    k    : shape (D,)  -- new distinct types per day
    n    : shape (D,)  -- total items collected per day
    """
    dates = np.asarray(dates, dtype='datetime64[D]')
    unique_days = np.unique(dates)
    seen = set()
    k_arr, n_arr = [], []
    for day in unique_days:
        mask        = dates == day
        types_today = set(labels[mask])
        new_types   = types_today - seen
        k_arr.append(len(new_types))
        n_arr.append(int(mask.sum()))   # total items, not distinct types
        seen |= types_today
    return unique_days, np.array(k_arr, dtype=int), np.array(n_arr, dtype=int)


# ---------------------------------------------------------------------------
# 2. Spatial displacement covariate
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float,
                 lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two points."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def compute_daily_displacement(labels: np.ndarray, dates: np.ndarray,
                               latitudes: np.ndarray,
                               longitudes: np.ndarray) -> np.ndarray:
    """
    Compute a standardised dist_prior covariate aligned with the daily
    novelty-counts array produced by daily_novelty_counts().

    dist_prior: distance (km) from the current day's centroid to the running
    centroid of *all prior* collection days — a causal measure of how far
    outside the collector's established territory today's fieldwork lies.
    Grows as the collector's range expands over their career.

    Steps:
      1. Aggregate item-level coordinates to daily centroids (mean lat/lon).
      2. For each day, compute haversine distance from the running centroid of
         all preceding days.  First day → 0 (no prior reference).
      3. Log-transform: log(1 + dist_km) to compress the right tail.
      4. Z-score within the collector so that γ is scale-free and comparable
         across collectors with different geographic footprints.

    Parameters
    ----------
    labels     : type-label sequence, shape (N,)  — used only for alignment
    dates      : np.datetime64 array, shape (N,), sorted ascending
    latitudes  : float array, shape (N,)
    longitudes : float array, shape (N,)

    Returns
    -------
    s_d : standardised dist_prior per collection day, shape (D,)
    """
    dates      = np.asarray(dates,      dtype='datetime64[D]')
    latitudes  = np.asarray(latitudes,  dtype=float)
    longitudes = np.asarray(longitudes, dtype=float)

    unique_days = np.unique(dates)
    day_lats, day_lons = [], []
    for day in unique_days:
        mask  = dates == day
        valid = mask & ~np.isnan(latitudes) & ~np.isnan(longitudes)
        day_lats.append(np.nanmean(latitudes[valid])  if valid.any() else np.nan)
        day_lons.append(np.nanmean(longitudes[valid]) if valid.any() else np.nan)

    day_lats = np.array(day_lats)
    day_lons = np.array(day_lons)

    dist = np.zeros(len(unique_days))
    prior_lats, prior_lons = [], []
    for i, (dlat, dlon) in enumerate(zip(day_lats, day_lons)):
        if prior_lats and not (np.isnan(dlat) or np.isnan(dlon)):
            dist[i] = haversine_km(dlat, dlon,
                                   np.nanmean(prior_lats),
                                   np.nanmean(prior_lons))
        if not (np.isnan(dlat) or np.isnan(dlon)):
            prior_lats.append(dlat)
            prior_lons.append(dlon)

    dist_log = np.log1p(dist)
    mu, sigma = dist_log.mean(), dist_log.std()
    s_d = (dist_log - mu) / sigma if sigma > 0 else np.zeros_like(dist_log)
    return s_d


def compute_daily_displacement_nearest(labels: np.ndarray, dates: np.ndarray,
                                       latitudes: np.ndarray,
                                       longitudes: np.ndarray,
                                       null_correct: bool = False,
                                       n_permutations: int = 200,
                                       seed: int = 42) -> np.ndarray:
    """
    Minimum-distance-to-prior spatial novelty covariate.

    For each collection day d, computes the haversine distance from today's
    daily centroid to the NEAREST prior daily centroid:

        dist_d = min over all j < d of haversine(centroid_d, centroid_j)

    This asks "how novel is today's location?" — zero means returning to
    a visited site, a large value means genuinely new territory.
    First day → 0 (no prior reference).

    Steps:
      1. Aggregate item-level coords to daily centroids (mean lat/lon).
      2. For each day d, compute haversine to all j < d; take minimum.
         O(D²) in collection days — fine for corpus sizes we have.
      3. Log-transform: log(1 + dist_km).
      4. Optionally null-correct: shuffle lat/lon pairs across items (holding
         day structure fixed), recompute min-distance, repeat n_permutations
         times, subtract the per-day null mean. Then z-score.
      5. Z-score.

    Parameters
    ----------
    labels         : type-label sequence, shape (N,) — used for alignment only
    dates          : np.datetime64 array, shape (N,), sorted ascending
    latitudes      : float array, shape (N,)
    longitudes     : float array, shape (N,)
    null_correct   : if True, subtract permutation-null mean before z-scoring
    n_permutations : permutations for null correction (only when null_correct=True)
    seed           : random seed

    Returns
    -------
    s_d : standardised covariate, shape (D,), aligned with daily_novelty_counts
    """
    dates      = np.asarray(dates,      dtype='datetime64[D]')
    latitudes  = np.asarray(latitudes,  dtype=float)
    longitudes = np.asarray(longitudes, dtype=float)

    unique_days = np.unique(dates)
    D = len(unique_days)

    def _day_centroids(lats: np.ndarray, lons: np.ndarray):
        c_lats = np.full(D, np.nan)
        c_lons = np.full(D, np.nan)
        for i, day in enumerate(unique_days):
            mask  = dates == day
            valid = mask & ~np.isnan(lats) & ~np.isnan(lons)
            if valid.any():
                c_lats[i] = np.nanmean(lats[valid])
                c_lons[i] = np.nanmean(lons[valid])
        return c_lats, c_lons

    def _min_dist_to_prior(c_lats: np.ndarray, c_lons: np.ndarray) -> np.ndarray:
        dist = np.zeros(D)
        for i in range(1, D):
            if np.isnan(c_lats[i]) or np.isnan(c_lons[i]):
                continue
            best = np.inf
            for j in range(i):
                if np.isnan(c_lats[j]) or np.isnan(c_lons[j]):
                    continue
                d = haversine_km(c_lats[i], c_lons[i], c_lats[j], c_lons[j])
                if d < best:
                    best = d
            dist[i] = best if np.isfinite(best) else 0.0
        return dist

    c_lats, c_lons = _day_centroids(latitudes, longitudes)
    raw = np.log1p(_min_dist_to_prior(c_lats, c_lons))

    if null_correct:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(latitudes))
        null_vals = np.zeros((n_permutations, D))
        for p in range(n_permutations):
            perm = rng.permutation(idx)
            pc_lats, pc_lons = _day_centroids(latitudes[perm], longitudes[perm])
            null_vals[p] = np.log1p(_min_dist_to_prior(pc_lats, pc_lons))
        raw = raw - null_vals.mean(axis=0)

    mu, sigma = raw.mean(), raw.std()
    return (raw - mu) / sigma if sigma > 0 else np.zeros(D)


def compute_daily_informant_covariate(labels: np.ndarray, dates: np.ndarray,
                                      creators: np.ndarray,
                                      null_correct: bool = False,
                                      n_permutations: int = 200,
                                      seed: int = 42) -> np.ndarray:
    """
    Proportion-of-new-informants covariate per collection day.

    For each collection day d:
        raw_d = n_new_informants_d / n_informants_d

    where "new" means not seen on any prior collection day.  Days with no
    informants get raw_d = 0.

    Then z-scored (and optionally null-corrected) before returning.

    Parameters
    ----------
    labels         : type-label sequence, shape (N,) — used for alignment only
    dates          : np.datetime64 array, shape (N,), sorted ascending
    creators       : informant identifiers, shape (N,)
    null_correct   : if True, shuffle creator labels across items (holding day
                     structure fixed), recompute new-informant rate per day,
                     repeat n_permutations times, subtract per-day null mean.
                     Corrects for the mechanical depletion of new informants
                     as the pool gets visited. Then z-score.
    n_permutations : permutations for null correction
    seed           : random seed

    Returns
    -------
    s_d : standardised covariate, shape (D,), aligned with daily_novelty_counts
    """
    dates    = np.asarray(dates,    dtype='datetime64[D]')
    creators = np.asarray(creators)

    unique_days = np.unique(dates)
    D = len(unique_days)

    def _new_inf_rate(cre_arr: np.ndarray) -> np.ndarray:
        rates = np.zeros(D)
        seen: set = set()
        for i, day in enumerate(unique_days):
            mask      = dates == day
            today     = set(cre_arr[mask])
            n_tot     = len(today)
            if n_tot > 0:
                rates[i] = len(today - seen) / n_tot
            seen |= today
        return rates

    raw = _new_inf_rate(creators)

    if null_correct:
        rng = np.random.default_rng(seed)
        null_vals = np.zeros((n_permutations, D))
        for p in range(n_permutations):
            perm = rng.permutation(creators)
            null_vals[p] = _new_inf_rate(perm)
        raw = raw - null_vals.mean(axis=0)

    mu, sigma = raw.mean(), raw.std()
    return (raw - mu) / sigma if sigma > 0 else np.zeros(D)


# ---------------------------------------------------------------------------
# 3. Permutation null (daily, label-based)
# ---------------------------------------------------------------------------

def compute_permutation_null(labels: np.ndarray, dates: np.ndarray,
                             n_permutations: int = 1000,
                             seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute daily mu_d and sigma_d by permuting type labels globally.

    The day structure (which items fall on which date) is held fixed.
    Labels are shuffled across all items, then k_d/n_d is recomputed per day.

    Parameters
    ----------
    labels         : type-label sequence, shape (N,)
    dates          : np.datetime64 array, shape (N,), sorted ascending
    n_permutations : number of random permutations
    seed           : random seed

    Returns
    -------
    mu_d    : shape (D,) -- mean novelty rate under null
    sigma_d : shape (D,) -- std of novelty rate under null
    """
    rng   = np.random.default_rng(seed)
    dates = np.asarray(dates, dtype='datetime64[D]')
    D     = len(np.unique(dates))
    perm_rates = np.zeros((n_permutations, D))
    for i in range(n_permutations):
        shuffled       = rng.permutation(labels)
        _, k_p, n_p    = daily_novelty_counts(shuffled, dates)
        perm_rates[i]  = k_p / np.where(n_p == 0, 1, n_p)
    mu_d    = perm_rates.mean(axis=0)
    sigma_d = perm_rates.std(axis=0)
    sigma_d = np.where(sigma_d == 0, 1e-8, sigma_d)
    return mu_d, sigma_d


# ---------------------------------------------------------------------------
# 4. Standardized residuals
# ---------------------------------------------------------------------------

def compute_residuals(obs_rate: np.ndarray, mu_d: np.ndarray,
                      sigma_d: np.ndarray) -> np.ndarray:
    """Standardized novelty residuals r_d = (k_d/n_d - mu_d) / sigma_d."""
    return (obs_rate - mu_d) / sigma_d


# ---------------------------------------------------------------------------
# 5. Continuous bias portrait -- Bayesian GP logistic regression (PyMC)
# ---------------------------------------------------------------------------

def estimate_beta_t(k: np.ndarray, n: np.ndarray, mu_d: np.ndarray,
                    dates: np.ndarray,
                    time_mode: str = 'calendar',
                    covariate: np.ndarray = None,
                    covariates: dict | None = None,
                    compute_log_likelihood: bool = False,
                    n_samples: int = 1000, tune: int = 1000,
                    chains: int = 2, target_accept: float = 0.9,
                    hsgp_m: int = 20, hsgp_c: float = 1.5,
                    ls_prior_mean: float = None,
                    seed: int = 42) -> dict:
    """
    Estimate time-varying bias beta_d via Bayesian GP logistic regression.

    Base model:
        beta_d ~ GP(0, Matern52(ls, eta))   [HSGP approximation]
        logit(p_d) = logit(mu_d) + beta_d   [mu_d as fixed logit offset]
        k_d ~ Binomial(n_d, p_d)

    Extended model (when covariates are supplied):
        gamma_{name} ~ Normal(0, 1)   for each named covariate
        logit(p_d) = logit(mu_d) + beta_d + sum_name(gamma_{name} * s_{name,d})

    Parameters
    ----------
    k         : new distinct types per day, shape (D,)
    n         : total items per day, shape (D,)
    mu_d      : expected novelty rate under null, shape (D,)
    dates     : collection dates, shape (D,)
    time_mode : 'calendar' or 'observation'
    covariate : deprecated single covariate array; wrapped as
                covariates={'covariate': covariate} for backward compatibility
    covariates: dict mapping covariate name → standardised array shape (D,).
                Each entry adds gamma_{name} * s_d to the linear predictor.
    compute_log_likelihood : if True, store pointwise log-likelihoods in the
                trace (needed for LOO-CV) and compute az.loo. Slightly slower.
    n_samples, tune, chains, target_accept, hsgp_m, hsgp_c, ls_prior_mean, seed:
                as before.

    Returns
    -------
    dict with:
        beta_mean, beta_hdi (2, D), eta_gp, eta_gp_hdi, ls, ls_hdi
        gammas : dict of {name: {'mean': float, 'hdi': array}} for each covariate
                 (replaces old 'gamma' key; None if no covariates)
        gamma  : backward-compat alias — set to gammas['covariate'] if the old
                 single covariate arg was used, else None
        loo    : az.loo result if compute_log_likelihood=True, else None
        trace, t_norm, time_mode
    """
    # Backward compatibility: wrap single covariate
    if covariate is not None and covariates is None:
        covariates = {'covariate': np.asarray(covariate)}
    elif covariate is not None and covariates is not None:
        covariates = dict(covariates)
        covariates['covariate'] = np.asarray(covariate)

    D = len(k)
    if time_mode == 'calendar':
        elapsed    = (dates - dates[0]).astype('timedelta64[D]').astype(float)
        total_days = float(elapsed[-1])
        t_norm     = elapsed / total_days if total_days > 0 else np.linspace(0, 1, D)
    else:
        t_norm     = np.arange(D, dtype=float) / max(D - 1, 1)

    mu_clipped = np.clip(mu_d, 1e-4, 1 - 1e-4)
    eta        = np.log(mu_clipped / (1 - mu_clipped))

    if ls_prior_mean is None:
        ls_prior_mean = 0.25

    with pm.Model() as model:
        eta_gp = pm.HalfNormal('eta_gp', sigma=1.0)
        ls     = pm.InverseGamma('ls', mu=ls_prior_mean,
                                 sigma=ls_prior_mean / 2)
        cov    = eta_gp**2 * pm.gp.cov.Matern52(1, ls=ls)
        gp     = pm.gp.HSGP(m=[hsgp_m], L=[hsgp_c], cov_func=cov)
        beta   = gp.prior('beta', X=t_norm[:, None])

        linear = eta + beta
        if covariates:
            for cov_name, cov_arr in covariates.items():
                gamma_var = pm.Normal(f'gamma_{cov_name}', mu=0, sigma=1)
                linear    = linear + gamma_var * cov_arr

        p = pm.math.sigmoid(linear)
        pm.Binomial('obs', n=n, p=p, observed=k)

        sample_kwargs = dict(draws=n_samples, tune=tune, chains=chains,
                             target_accept=target_accept, cores=chains,
                             random_seed=seed, progressbar=True)
        if compute_log_likelihood:
            sample_kwargs['idata_kwargs'] = {'log_likelihood': True}

        trace = pm.sample(**sample_kwargs)

    beta_post    = trace.posterior['beta'].values   # (chains, draws, D)
    beta_flat    = beta_post.reshape(-1, D)
    beta_mean    = beta_flat.mean(axis=0)
    beta_hdi_raw = az.hdi(beta_flat, hdi_prob=0.94)  # (D, 2)
    beta_hdi     = beta_hdi_raw.T                     # (2, D)

    gammas = None
    gamma_compat = None
    if covariates:
        gammas = {}
        for cov_name in covariates:
            gpost = trace.posterior[f'gamma_{cov_name}'].values.flatten()
            gammas[cov_name] = dict(mean=float(gpost.mean()),
                                    hdi=az.hdi(gpost, hdi_prob=0.94))
        # backward compat: if the old single-covariate path was used
        if 'covariate' in gammas and len(gammas) == 1:
            g = gammas['covariate']
            gamma_compat = dict(gamma_mean=g['mean'], gamma_hdi=g['hdi'])

    eta_gp_post = trace.posterior['eta_gp'].values.flatten()
    ls_post     = trace.posterior['ls'].values.flatten()

    loo_result = None
    if compute_log_likelihood:
        try:
            loo_result = az.loo(trace)
        except Exception as e:
            print(f"    LOO computation failed: {e}")

    return dict(beta_mean=beta_mean, beta_hdi=beta_hdi,
                eta_gp=float(eta_gp_post.mean()),
                eta_gp_hdi=az.hdi(eta_gp_post, hdi_prob=0.94),
                ls=float(ls_post.mean()),
                ls_hdi=az.hdi(ls_post, hdi_prob=0.94),
                gammas=gammas,
                gamma=gamma_compat,
                loo=loo_result,
                trace=trace, t_norm=t_norm, time_mode=time_mode)


# ---------------------------------------------------------------------------
# 6. Burn-in: coverage-based trimming
# ---------------------------------------------------------------------------

def find_burnin(mu_d: np.ndarray, coverage_threshold: float = 0.5) -> int:
    """
    Find the first day index where mu_d drops below coverage_threshold.
    Returns 0 if the threshold is never reached.
    """
    below = np.where(mu_d < coverage_threshold)[0]
    if len(below) == 0:
        return 0
    return int(below[0])


# ---------------------------------------------------------------------------
# 7. Full analysis pipeline per collector
# ---------------------------------------------------------------------------

def analyze_collector(name: str, labels: np.ndarray, dates: np.ndarray,
                      latitudes: np.ndarray = None,
                      longitudes: np.ndarray = None,
                      n_permutations: int = 2000,
                      min_days: int = 30,
                      coverage_threshold: float = 0.5,
                      gp_samples: int = 1000,
                      gp_tune: int = 1000,
                      gp_chains: int = 2,
                      time_mode: str = 'calendar') -> dict | None:
    """
    Run full daily bias analysis for a single collector.

    Parameters
    ----------
    labels     : type-label sequence, shape (N,)
    dates      : np.datetime64 array, shape (N,), sorted ascending
    latitudes  : optional float array, shape (N,). When provided together with
                 longitudes, a spatial-displacement covariate is computed and
                 added to the GP model as a fixed linear term with coefficient
                 gamma ~ Normal(0, 1).
    longitudes : optional float array, shape (N,)
    min_days   : minimum number of collection days required to run analysis
    time_mode  : 'calendar'     -- GP axis is elapsed calendar days
                 'observation'  -- GP axis is collection-day rank (gaps ignored)
    """
    labels = np.asarray(labels)
    dates  = np.asarray(dates, dtype='datetime64[D]')
    N      = len(labels)

    days, k, n = daily_novelty_counts(labels, dates)
    D = len(days)

    if D < min_days:
        print(f"  Skipping {name}: D={D} days below threshold {min_days}")
        return None

    use_spatial = latitudes is not None and longitudes is not None
    print(f"  Analyzing {name} (N={N} items, D={D} days"
          f"{', +spatial covariate' if use_spatial else ''})...")

    mu_d_full, sigma_d_full = compute_permutation_null(
        labels, dates, n_permutations=n_permutations)

    d_start    = find_burnin(mu_d_full, coverage_threshold)
    days_tr    = days[d_start:]
    k_tr       = k[d_start:]
    n_tr       = n[d_start:]
    mu_d_tr    = mu_d_full[d_start:]
    sigma_d_tr = sigma_d_full[d_start:]

    print(f"    Burn-in: {d_start} days trimmed "
          f"({100*d_start/D:.1f}%, threshold={coverage_threshold})")

    obs_rate    = k / np.where(n == 0, 1, n)
    obs_rate_tr = obs_rate[d_start:]
    r_d         = compute_residuals(obs_rate_tr, mu_d_tr, sigma_d_tr)

    covariate = None
    if use_spatial:
        s_d       = compute_daily_displacement(labels, dates,
                                               np.asarray(latitudes,  dtype=float),
                                               np.asarray(longitudes, dtype=float))
        covariate = s_d[d_start:]

    print(f"    Fitting GP model on trimmed sequence "
          f"(D={len(days_tr)} days, time={time_mode})...")
    beta = estimate_beta_t(k_tr, n_tr, mu_d_tr, days_tr,
                           time_mode=time_mode,
                           covariate=covariate,
                           n_samples=gp_samples, tune=gp_tune,
                           chains=gp_chains)

    sd_post = posterior_sd_beta(beta)

    return dict(name=name, N=N, D=D, d_start=d_start, time_mode=time_mode,
                labels=labels, dates=dates,
                days=days, k=k, n=n, obs_rate=obs_rate,
                days_trimmed=days_tr, k_trimmed=k_tr, n_trimmed=n_tr,
                obs_rate_trimmed=obs_rate_tr,
                mu_d=mu_d_full, sigma_d=sigma_d_full,
                mu_d_trimmed=mu_d_tr, sigma_d_trimmed=sigma_d_tr,
                r_d=r_d, beta=beta, sd_post=sd_post,
                displacement=covariate)


def analyze_collectors(collections: dict,
                       n_permutations: int = 2000,
                       coverage_threshold: float = 0.5,
                       gp_samples: int = 1000,
                       gp_tune: int = 1000,
                       gp_chains: int = 2,
                       time_mode: str = 'calendar') -> dict:
    """
    Run daily analysis for all collectors.

    Parameters
    ----------
    collections : dict of { name: (labels, dates) }
                  or      { name: (labels, dates, latitudes, longitudes) }
      labels     : type-label sequence, shape (N,)
      dates      : np.datetime64 array, shape (N,), sorted ascending
      latitudes  : optional float array, shape (N,) — enables spatial covariate
      longitudes : optional float array, shape (N,)
    time_mode : 'calendar'    -- GP axis is elapsed calendar days
                'observation' -- GP axis is collection-day rank (gaps ignored)

    Example
    -------
    collections = {
        'Jaarsma':  (labels_j, dates_j),                          # no spatial
        'Kooijman': (labels_k, dates_k, lats_k, lons_k),          # with spatial
    }
    """
    results = {}
    for name, entry in collections.items():
        if len(entry) == 4:
            labels, dates, lats, lons = entry
        else:
            labels, dates = entry
            lats = lons = None
        r = analyze_collector(name,
                              np.asarray(labels),
                              np.asarray(dates, dtype='datetime64[D]'),
                              latitudes=lats,
                              longitudes=lons,
                              n_permutations=n_permutations,
                              coverage_threshold=coverage_threshold,
                              gp_samples=gp_samples,
                              gp_tune=gp_tune,
                              gp_chains=gp_chains,
                              time_mode=time_mode)
        if r is not None:
            results[name] = r
    return results


# ---------------------------------------------------------------------------
# 8. Visualisation
# ---------------------------------------------------------------------------

def plot_collector(result: dict, ax_top=None, ax_bot=None,
                   show: bool = True):
    """
    Two-panel plot for a single collector:
      Top    : daily novelty rate vs permutation null (full sequence)
      Bottom : GP posterior beta_d with 94% HDI (trimmed sequence)
    """
    name      = result['name']
    N         = result['N']
    D         = result['D']
    d_start   = result['d_start']
    obs_rate  = result['obs_rate']
    mu_d      = result['mu_d']
    sigma_d   = result['sigma_d']
    beta_mean = result['beta']['beta_mean']
    beta_hdi  = result['beta']['beta_hdi']
    calendar  = result.get('time_mode', 'calendar') == 'calendar'

    # x-axis: calendar dates or observation-day index
    x_full  = result['days']           if calendar else np.arange(D)
    x_tr    = result['days_trimmed']   if calendar else np.arange(d_start, D)
    xlabel  = 'Date'                   if calendar else 'Collection day'

    standalone = ax_top is None
    if standalone:
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(10, 6), sharex=False)
        # fig.suptitle(
        #     f"Collector: {name}  (N={N} items, D={D} days, burn-in={d_start} days)",
        #     fontsize=13)

    # -- Top: daily novelty rate with rolling mean
    smooth_rate = pd.Series(obs_rate).rolling(
        window=30, center=True, min_periods=1).mean()
    ax_top.scatter(x_full, obs_rate, color='steelblue', s=4, alpha=0.3,
                   label='Daily novelty rate (k/n)')
    ax_top.plot(x_full, smooth_rate, color='steelblue', lw=1.5,
                label='30-day rolling mean')
    ax_top.plot(x_full, mu_d, color='black', lw=1.5, ls='--',
                label=r'$\mu_d$ (null)')
    ax_top.fill_between(x_full, np.clip(mu_d - sigma_d, 0, 1), mu_d + sigma_d,
                        alpha=0.15, color='grey', label=r'$\pm\sigma_d$')
    if d_start > 0:
        ax_top.axvline(x_full[d_start], color='red', lw=1.2, ls=':',
                       label=f'Burn-in cutoff (day {d_start})')
        ax_top.axvspan(x_full[0], x_full[d_start], alpha=0.05, color='red')
    ax_top.set_ylabel('P(new type)')
    ax_top.legend(fontsize=8)
    if calendar:
        ax_top.tick_params(axis='x', rotation=30)

    # -- Bottom: GP posterior beta_d
    gamma = result['beta'].get('gamma')
    ylabel = (r'$\hat{\beta}_d$ (residual)' if gamma is not None
              else r'$\hat{\beta}_d$')

    ax_bot.axhline(0, color='black', lw=0.8, ls='--')
    ax_bot.fill_between(x_tr, beta_hdi[0], beta_hdi[1],
                        alpha=0.15, color='grey', label='94% HDI')
    ax_bot.fill_between(x_tr, beta_mean, 0, where=beta_mean > 0,
                        color='#0072B2', alpha=0.5,
                        label='Exploration ($\\beta_d > 0$)')
    ax_bot.fill_between(x_tr, beta_mean, 0, where=beta_mean < 0,
                        color='#E69F00', alpha=0.5,
                        label='Exploitation ($\\beta_d < 0$)')
    ax_bot.plot(x_tr, beta_mean, color='black', lw=1.5,
                label='Posterior mean')
    ax_bot.set_ylabel(ylabel)
    ax_bot.set_xlabel(xlabel)
    if gamma is not None:
        lo, hi = gamma['gamma_hdi']
        ax_bot.text(0.02, 0.97,
                    rf"$\gamma = {gamma['gamma_mean']:+.3f}$"
                    rf"  94% HDI [{lo:.3f}, {hi:.3f}]",
                    transform=ax_bot.transAxes,
                    fontsize=8, va='top',
                    bbox=dict(boxstyle='round,pad=0.3', fc='white',
                              ec='grey', alpha=0.8))
    ax_bot.legend(fontsize=8)
    if calendar:
        ax_bot.tick_params(axis='x', rotation=30)

    if standalone:
        plt.tight_layout()
        if show:
            plt.show()
        return fig


def plot_all_collectors(results: dict, ncols: int = 2, show: bool = True, exclude=None):
    """Grid of GP beta_d portraits for all collectors."""
    names = [name for name in results.keys() if exclude is None or name not in exclude]
    n     = len(names)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows))
    axes = np.array(axes).flatten()

    for i, name in enumerate(names):
        r         = results[name]
        ax        = axes[i]
        beta_mean = r['beta']['beta_mean']
        beta_hdi  = r['beta']['beta_hdi']
        calendar  = r.get('time_mode', 'calendar') == 'calendar'
        x_tr      = r['days_trimmed'] if calendar else np.arange(r['d_start'], r['D'])
        xlabel    = 'Date'            if calendar else 'Collection day'

        gamma  = r['beta'].get('gamma')
        ylabel = (r'$\hat{\beta}_d$ (residual)' if gamma is not None
                  else r'$\hat{\beta}_d$')

        ax.axhline(0, color='black', lw=0.8, ls='--')
        ax.fill_between(x_tr, beta_hdi[0], beta_hdi[1],
                        alpha=0.15, color='grey')
        ax.fill_between(x_tr, beta_mean, 0, where=beta_mean > 0,
                        color='#0072B2', alpha=0.5)
        ax.fill_between(x_tr, beta_mean, 0, where=beta_mean < 0,
                        color='#E69F00', alpha=0.5)
        ax.plot(x_tr, beta_mean, color='black', lw=1.2)

        gamma_str = ''
        if gamma is not None:
            lo, hi = gamma['gamma_hdi']
            gamma_str = (f'\n'
                         rf'$\gamma={gamma["gamma_mean"]:+.3f}$'
                         f' [{lo:.3f}, {hi:.3f}]')
        ax.set_title(
            f'{name}  (N={r["N"]}, D={r["D"]}, burn-in={r["d_start"]}d)'
            f'{gamma_str}',
            fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        if calendar:
            ax.tick_params(axis='x', rotation=30)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    # fig.suptitle('Collector Bias Portraits (GP posterior mean + 94% HDI)',
    #              fontsize=13, y=1.01)
    plt.tight_layout()
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 9. Permutation artifact diagnostic
# ---------------------------------------------------------------------------

def diagnose_artifact(name: str, labels: np.ndarray, dates: np.ndarray,
                      n_permutations: int = 20,
                      n_null_permutations: int = 2000,
                      coverage_threshold: float = 0.5,
                      gp_samples: int = 300, gp_tune: int = 300,
                      gp_chains: int = 2, seed: int = 42,
                      time_mode: str = 'calendar',
                      show: bool = True):
    """
    Artifact diagnostic: fit the GP to label-permuted sequences and compare
    the resulting beta_d shapes to the observed trajectory.

    mu_d is computed once and reused for all permutations (it is invariant
    to label permutation order). The burn-in cutoff d_start is also fixed.

    Parameters
    ----------
    n_permutations      : number of label permutations to fit GP on
    n_null_permutations : permutations used to estimate mu_d (computed once)
    """
    rng   = np.random.default_rng(seed)
    dates = np.asarray(dates, dtype='datetime64[D]')
    N     = len(labels)

    days, k_obs, n_obs = daily_novelty_counts(labels, dates)
    D = len(days)

    print(f"Computing permutation null for {name} "
          f"(N={N} items, D={D} days, n_null_permutations={n_null_permutations})...")
    mu_d_full, _ = compute_permutation_null(labels, dates,
                                            n_permutations=n_null_permutations,
                                            seed=seed)
    d_start = find_burnin(mu_d_full, coverage_threshold)
    days_tr = days[d_start:]
    k_tr    = k_obs[d_start:]
    n_tr    = n_obs[d_start:]
    mu_tr   = mu_d_full[d_start:]
    D_tr    = len(days_tr)
    print(f"  Burn-in: {d_start} days, fitting on D={D_tr} days")

    print("Fitting GP to observed sequence...")
    beta_obs = estimate_beta_t(k_tr, n_tr, mu_tr, days_tr,
                               time_mode=time_mode,
                               n_samples=gp_samples, tune=gp_tune,
                               chains=gp_chains, seed=seed)

    print(f"Fitting GP to {n_permutations} permuted sequences "
          f"(shared mu_d and d_start)...")
    perm_means = []
    for i in range(n_permutations):
        labels_perm       = rng.permutation(labels)
        _, k_perm, n_perm = daily_novelty_counts(labels_perm, dates)
        k_perm_tr         = k_perm[d_start:]
        n_perm_tr         = n_perm[d_start:]

        beta_perm = estimate_beta_t(k_perm_tr, n_perm_tr, mu_tr, days_tr,
                                    time_mode=time_mode,
                                    n_samples=gp_samples, tune=gp_tune,
                                    chains=gp_chains,
                                    seed=int(rng.integers(1e6)))
        perm_means.append(beta_perm['beta_mean'])
        print(f"  Permutation {i+1}/{n_permutations} done")

    perm_array = np.array(perm_means)
    perm_lo    = np.percentile(perm_array, 5,  axis=0)
    perm_hi    = np.percentile(perm_array, 95, axis=0)
    perm_med   = np.median(perm_array, axis=0)

    fig, ax = plt.subplots(figsize=(8, 4))

    calendar = time_mode == 'calendar'
    x_tr     = days_tr if calendar else np.arange(d_start, D)
    xlabel   = 'Date'  if calendar else 'Collection day'

    ax.axhline(0, color='black', lw=0.8, ls='--')
    ax.fill_between(x_tr, perm_lo, perm_hi, alpha=0.2, color='grey',
                    label='Permutation 5-95% envelope')
    ax.plot(x_tr, perm_med, color='grey', lw=1.2, ls='--',
            label='Permutation median')
    for pm_trace in perm_array:
        ax.plot(x_tr, pm_trace, color='grey', lw=0.4, alpha=0.4)
    ax.fill_between(x_tr, beta_obs['beta_hdi'][0],
                    beta_obs['beta_hdi'][1],
                    alpha=0.3, color='#0072B2', label='Observed 94% HDI')
    ax.plot(x_tr, beta_obs['beta_mean'], color='#0072B2', lw=2,
            label='Observed posterior mean')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r'$\hat{\beta}_d$')
    ax.set_title(name, fontsize=9)
    ax.legend(fontsize=8)
    if calendar:
        ax.tick_params(axis='x', rotation=30)

    plt.tight_layout()
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 10. Chao1 bias simulation
# ---------------------------------------------------------------------------

def chao1(labels: np.ndarray) -> dict:
    """
    Compute Chao1 species richness estimate from a label sequence.

    Chao1 = S_obs + f1^2 / (2*f2)
    where f1 = number of types seen exactly once (singletons)
          f2 = number of types seen exactly twice (doubletons)

    Uses the bias-corrected form S_obs + f1*(f1-1)/2 when f2 = 0.
    """
    from collections import Counter
    counts = Counter(labels)
    s_obs  = len(counts)
    f1     = sum(1 for c in counts.values() if c == 1)
    f2     = sum(1 for c in counts.values() if c == 2)
    if f2 > 0:
        s_hat = s_obs + f1**2 / (2 * f2)
    elif f1 > 1:
        s_hat = s_obs + f1 * (f1 - 1) / 2
    else:
        s_hat = float(s_obs)
    return dict(s_obs=s_obs, f1=f1, f2=f2, s_hat=float(s_hat))


def _chao1_from_weighted_counts(s_obs, f1_tilde, f2_tilde):
    """Chao1 formula applied to (possibly non-integer) weighted counts."""
    if f2_tilde > 0:
        return s_obs + f1_tilde**2 / (2 * f2_tilde)
    elif f1_tilde > 1:
        return s_obs + f1_tilde * (f1_tilde - 1) / 2
    return float(s_obs)


def _is_weights(mu_clipped, p_d):
    """
    Compute asymmetric IS weights for f1 and f2.

    f1 weight: w1 = mu_d / p_d
        First encounters are more likely on exploratory days (p_d > mu_d).
        Downweight singletons from those days (w1 < 1) and upweight
        singletons from exploitative days (w1 > 1).

    f2 weight: w2 = (1 - mu_d) / (1 - p_d)
        Re-encounters are *less* likely on exploratory days because the
        collector is biased toward novel types. Upweight doubletons from
        those days (w2 > 1) and downweight from exploitative days (w2 < 1).

    Together these correct both sides of f1²/(2·f2), producing a correction
    factor of w1²/w2 — much stronger than the symmetric w1 alone.
    """
    w1 = mu_clipped / p_d
    w2 = (1 - mu_clipped) / np.clip(1 - p_d, 1e-4, 1 - 1e-4)
    return w1, w2


def chao1_corrected(result: dict,
                    labels: np.ndarray,
                    dates: np.ndarray) -> dict:
    """
    Importance-sampling corrected Chao1 using GP bias estimates.

    Uses asymmetric IS weights for f1 and f2:

        w1_d = mu_d / p_d                  (f1: first-encounter weight)
        w2_d = (1 - mu_d) / (1 - p_d)     (f2: re-encounter weight)

    where mu_d is the neutral novelty rate and
    p_d = expit(logit(mu_d) + beta_d) is the collector's actual novelty
    probability (from the GP posterior mean).

    Explorer days (p_d > mu_d): w1 < 1 (downweight f1), w2 > 1 (upweight f2)
    Exploiter days (p_d < mu_d): w1 > 1 (upweight f1), w2 < 1 (downweight f2)
    Neutral days (p_d = mu_d): w1 = w2 = 1 (no correction)

    Days before the burn-in cutoff receive w1 = w2 = 1.

    Parameters
    ----------
    result : output of analyze_collector
    labels : item-level type labels, shape (N,)
    dates  : item-level collection dates, shape (N,)

    Returns
    -------
    dict with s_obs, f1, f2, f1_tilde, f2_tilde, s_raw, s_corrected, weights.
    """
    from collections import defaultdict
    from scipy.special import logit as sp_logit

    dates  = np.asarray(dates,  dtype='datetime64[D]')
    labels = np.asarray(labels)

    days_tr   = result['days_trimmed']
    mu_tr     = result['mu_d_trimmed']
    beta_mean = result['beta']['beta_mean']

    mu_clipped = np.clip(mu_tr, 1e-4, 1 - 1e-4)
    p_d        = expit(sp_logit(mu_clipped) + beta_mean)
    w1_d, w2_d = _is_weights(mu_clipped, p_d)

    day_to_w1 = {day: float(w) for day, w in zip(days_tr, w1_d)}
    day_to_w2 = {day: float(w) for day, w in zip(days_tr, w2_d)}

    type_dates = defaultdict(list)
    for label, date in zip(labels, dates):
        type_dates[label].append(date)
    for t in type_dates:
        type_dates[t].sort()

    s_obs = len(type_dates)
    f1, f2 = 0, 0
    f1_tilde, f2_tilde = 0.0, 0.0

    for tdates in type_dates.values():
        n = len(tdates)
        if n == 1:
            f1 += 1
            f1_tilde += day_to_w1.get(tdates[0], 1.0)
        elif n == 2:
            f2 += 1
            f2_tilde += day_to_w2.get(tdates[1], 1.0)

    s_raw       = _chao1_from_weighted_counts(s_obs, f1,       f2)
    s_corrected = _chao1_from_weighted_counts(s_obs, f1_tilde, f2_tilde)

    return dict(s_obs=s_obs,
                f1=f1,          f2=f2,
                f1_tilde=f1_tilde, f2_tilde=f2_tilde,
                s_raw=float(s_raw), s_corrected=float(s_corrected),
                w1=w1_d, w2=w2_d, days_trimmed=days_tr)


def chao1_corrected_with_covariates(result: dict,
                                    labels: np.ndarray,
                                    dates: np.ndarray,
                                    days_trimmed: np.ndarray,
                                    mu_d_trimmed: np.ndarray,
                                    covariates: dict | None = None) -> dict:
    """
    IS-corrected Chao1 using a covariate model's linear predictor.

    Extends chao1_corrected to include covariate contributions when present:

        linear_d = logit(μ_d) + β_d + Σ_name γ_name_mean · s_name_d
        p_d      = expit(linear_d)

    Falls back to the base-GP predictor (logit(μ_d) + β_d) when no
    covariates are supplied.

    Parameters
    ----------
    result       : output of estimate_beta_t (contains beta_mean and gammas)
    labels       : item-level type labels, shape (N,)
    dates        : item-level collection dates, shape (N,)
    days_trimmed : collection days in the trimmed range, shape (D_tr,)
                   — use comparison['days_trimmed']
    mu_d_trimmed : null novelty rate for trimmed days, shape (D_tr,)
                   — use comparison['mu_d_trimmed']
    covariates   : optional dict {name: s_d_array} — the same trimmed arrays
                   that were passed to estimate_beta_t during fitting

    Returns
    -------
    Same keys as chao1_corrected: s_obs, f1, f2, f1_tilde, f2_tilde,
    s_raw, s_corrected, w1, w2, days_trimmed.
    """
    from collections import defaultdict
    from scipy.special import logit as sp_logit

    dates  = np.asarray(dates,  dtype='datetime64[D]')
    labels = np.asarray(labels)

    beta_mean  = result['beta_mean']
    mu_clipped = np.clip(mu_d_trimmed, 1e-4, 1 - 1e-4)

    linear_d = sp_logit(mu_clipped) + beta_mean

    gammas = result.get('gammas') or {}
    if covariates:
        for cov_name, s_d in covariates.items():
            if cov_name in gammas:
                linear_d = linear_d + gammas[cov_name]['mean'] * s_d

    p_d        = expit(linear_d)
    w1_d, w2_d = _is_weights(mu_clipped, p_d)

    day_to_w1 = {day: float(w) for day, w in zip(days_trimmed, w1_d)}
    day_to_w2 = {day: float(w) for day, w in zip(days_trimmed, w2_d)}

    type_dates = defaultdict(list)
    for label, date in zip(labels, dates):
        type_dates[label].append(date)
    for t in type_dates:
        type_dates[t].sort()

    s_obs = len(type_dates)
    f1, f2 = 0, 0
    f1_tilde, f2_tilde = 0.0, 0.0

    for tdates in type_dates.values():
        n = len(tdates)
        if n == 1:
            f1 += 1
            f1_tilde += day_to_w1.get(tdates[0], 1.0)
        elif n == 2:
            f2 += 1
            f2_tilde += day_to_w2.get(tdates[1], 1.0)

    s_raw       = _chao1_from_weighted_counts(s_obs, f1,       f2)
    s_corrected = _chao1_from_weighted_counts(s_obs, f1_tilde, f2_tilde)

    return dict(s_obs=s_obs,
                f1=f1,             f2=f2,
                f1_tilde=f1_tilde, f2_tilde=f2_tilde,
                s_raw=float(s_raw), s_corrected=float(s_corrected),
                w1=w1_d, w2=w2_d, days_trimmed=days_trimmed)


def compare_chao1_estimates(name: str,
                             labels: np.ndarray,
                             dates: np.ndarray,
                             comparison: dict) -> dict:
    """
    Three-way Chao1 comparison: raw, GP-corrected (M0), best-model-corrected.

    Uses already-fitted results from compare_models — no refitting.

    Parameters
    ----------
    name       : collector name (for display)
    labels     : item-level type labels, shape (N,)
    dates      : item-level collection dates, shape (N,)
    comparison : output of compare_models (must contain days_trimmed,
                 mu_d_trimmed, models, model_ids, compare_df)

    Returns
    -------
    dict with:
        name, s_obs
        raw          : raw Chao1 (no correction)
        gp           : IS-corrected using M0 (base GP only)
        best         : IS-corrected using best LOO model
        best_model   : model id used for 'best' ('M0' when M0 wins)
    """
    labels = np.asarray(labels)
    dates  = np.asarray(dates, dtype='datetime64[D]')

    days_tr  = comparison['days_trimmed']
    mu_d_tr  = comparison['mu_d_trimmed']
    models   = comparison['models']
    comp_df  = comparison.get('compare_df')

    # Raw Chao1
    ch_raw = chao1(labels)

    # GP-corrected (M0)
    m0 = models['M0']
    ch_gp = chao1_corrected_with_covariates(
        m0, labels, dates, days_tr, mu_d_tr, covariates=None)

    # Best-model-corrected
    if comp_df is not None:
        best_mid = comp_df.index[0]
    else:
        best_mid = 'M0'

    best_m = models[best_mid]
    best_covs = {}
    if 'spatial'   in (best_m.get('gammas') or {}):
        best_covs['spatial']   = comparison['s_spatial']
    if 'informant' in (best_m.get('gammas') or {}):
        best_covs['informant'] = comparison['s_informant']

    ch_best = chao1_corrected_with_covariates(
        best_m, labels, dates, days_tr, mu_d_tr,
        covariates=best_covs if best_covs else None)

    return dict(
        name        = name,
        s_obs       = ch_raw['s_obs'],
        raw         = ch_raw['s_hat'],
        gp          = ch_gp['s_corrected'],
        best        = ch_best['s_corrected'],
        best_model  = best_mid,
    )


def print_chao1_comparison_table(rows: list[dict]) -> None:
    """
    Print a formatted three-way Chao1 comparison table.

    Parameters
    ----------
    rows : list of dicts returned by compare_chao1_estimates, one per collector
    """
    header = (f"{'Collector':<12}  {'S_obs':>6}  {'Chao1_raw':>10}  "
              f"{'Chao1_GP':>10}  {'Chao1_best':>11}  {'Best model'}")
    print(header)
    print('-' * len(header))
    for r in rows:
        print(f"{r['name']:<12}  {r['s_obs']:>6d}  {r['raw']:>10.1f}  "
              f"{r['gp']:>10.1f}  {r['best']:>11.1f}  {r['best_model']}")


def chao1_corrected_oracle(labels: np.ndarray,
                           dates: np.ndarray,
                           beta_true,
                           n_permutations: int = 500,
                           seed: int = 42) -> dict:
    """
    IS-corrected Chao1 using the known (oracle) beta for simulation validation.

    Uses the true strategy beta instead of the GP estimate, avoiding
    the need to fit the GP model at every effort level. Suitable only for
    simulation studies where beta is known.

    Parameters
    ----------
    labels       : item-level type labels, shape (N,)
    dates        : item-level collection dates, shape (N,)
    beta_true    : known collector strategy bias — either a scalar (constant
                   strategy) or a 1-D array of shape (D,) with one value per
                   unique collection day in chronological order. When passing
                   a trajectory, use items_per_day=(1,1) so that D == N and
                   each trajectory step maps to exactly one day.
    n_permutations: permutations for mu_d estimation

    Returns
    -------
    dict with s_obs, f1, f2, f1_tilde, f2_tilde, s_raw, s_corrected.
    """
    from collections import defaultdict
    from scipy.special import logit as sp_logit

    dates  = np.asarray(dates,  dtype='datetime64[D]')
    labels = np.asarray(labels)

    days, k, n = daily_novelty_counts(labels, dates)
    mu_d, _    = compute_permutation_null(labels, dates,
                                          n_permutations=n_permutations,
                                          seed=seed)
    d_start  = find_burnin(mu_d)
    days_tr  = days[d_start:]
    mu_tr    = mu_d[d_start:]

    # Support scalar or per-day trajectory; trim burn-in for arrays
    beta_tr = (np.asarray(beta_true)[d_start:]
               if np.ndim(beta_true) > 0
               else float(beta_true))

    mu_clipped   = np.clip(mu_tr, 1e-4, 1 - 1e-4)
    p_d          = expit(sp_logit(mu_clipped) + beta_tr)
    w1_d, w2_d   = _is_weights(mu_clipped, p_d)

    day_to_w1 = {day: float(w) for day, w in zip(days_tr, w1_d)}
    day_to_w2 = {day: float(w) for day, w in zip(days_tr, w2_d)}

    type_dates = defaultdict(list)
    for label, date in zip(labels, dates):
        type_dates[label].append(date)
    for t in type_dates:
        type_dates[t].sort()

    s_obs = len(type_dates)
    f1, f2 = 0, 0
    f1_tilde, f2_tilde = 0.0, 0.0

    for tdates in type_dates.values():
        n_occ = len(tdates)
        if n_occ == 1:
            f1 += 1
            f1_tilde += day_to_w1.get(tdates[0], 1.0)
        elif n_occ == 2:
            f2 += 1
            f2_tilde += day_to_w2.get(tdates[1], 1.0)

    s_raw       = _chao1_from_weighted_counts(s_obs, f1,       f2)
    s_corrected = _chao1_from_weighted_counts(s_obs, f1_tilde, f2_tilde)

    return dict(s_obs=s_obs,
                f1=f1,          f2=f2,
                f1_tilde=f1_tilde, f2_tilde=f2_tilde,
                s_raw=float(s_raw), s_corrected=float(s_corrected))


def simulate_collector_zipf(n_items: int, beta: float,
                             universe_size: int = 200,
                             zipf_alpha: float = 1.0,
                             seed: int = None) -> np.ndarray:
    """
    Simulate item-level collection from a Zipf-distributed repertoire.

    Sampling model:
      1. Draw a candidate item from the true Zipf distribution (baseline).
      2. With prob sigmoid(beta), *override* the candidate:
           beta > 0 : override toward an unseen type  (exploration)
           beta < 0 : override toward an already-seen type (exploitation)
         With prob 1-sigmoid(|beta|), keep the Zipf candidate.

    beta = 0  pure Zipf sampling — the i.i.d. assumption Chao1 requires;
              f1 reflects genuine rarity, Chao1 ≈ S_true.
    beta > 0  explorer — f1 artificially inflated, Chao1 overestimates.
    beta < 0  exploiter — f1 artificially suppressed, Chao1 underestimates.

    Parameters
    ----------
    n_items      : total items to simulate
    beta         : constant strategy bias
    universe_size: S_true (total types in the repertoire)
    zipf_alpha   : Zipf exponent (1.0 canonical; higher = more skewed)

    Returns
    -------
    labels : array of type labels, shape (n_items,)
    """
    rng        = np.random.default_rng(seed)
    types      = np.arange(universe_size)
    zipf_probs = 1.0 / np.arange(1, universe_size + 1, dtype=float) ** zipf_alpha
    zipf_probs /= zipf_probs.sum()
    p_override = float(expit(abs(beta))) - 0.5  # 0 when beta=0, grows with |beta|

    labels, seen = [], set()
    for _ in range(n_items):
        # Baseline: sample from Zipf
        item = int(rng.choice(types, p=zipf_probs))
        if rng.random() < p_override:
            if beta > 0:
                # Explorer: override toward an unseen type
                unseen = [t for t in types if t not in seen]
                if unseen:
                    item = int(rng.choice(unseen))
            else:
                # Exploiter: override toward an already-seen type
                if seen:
                    item = int(rng.choice(list(seen)))
        labels.append(item)
        seen.add(item)
    return np.array(labels)


def run_chao1_simulation(universe_size: int = 200,
                         zipf_alpha: float = 1.0,
                         effort_levels: list = None,
                         n_scatter: int = 40,
                         scatter_effort: int = 300,
                         max_items: int = 2000,
                         n_reps: int = 50,
                         seed: int = 42) -> dict:
    """
    Run the Chao1 bias simulation.

    Left-panel data : mean Chao1 over n_reps realisations for four strategy
                      profiles across increasing effort levels.
    Right-panel data: mean Chao1 bias vs true beta across n_scatter collectors,
                      each averaged over n_reps realisations.

    Averaging over n_reps is essential: Chao1 = S_obs + f1²/(2*f2) has very
    high variance in the sparse regime (small f2 → extreme single runs).

    Returns
    -------
    dict with keys:
      'effort_curves' : {name: {'effort', 'chao1_mean', 'chao1_sd', 'bias_mean'}}
      'scatter'       : {'beta', 'bias_mean', 'bias_sd'}
      's_true'        : universe_size
    """
    if effort_levels is None:
        effort_levels = [100, 200, 400, 600, 800, 1000, 1500, 2000]

    rng = np.random.default_rng(seed)

    def _mean_chao1_at_efforts(beta, osc=False):
        """Average Chao1 over n_reps realisations for each effort level."""
        runs = np.full((n_reps, len(effort_levels)), np.nan)
        for r in range(n_reps):
            s = int(rng.integers(1e9))
            if osc:
                labels = _simulate_oscillator(max_items, universe_size,
                                              zipf_alpha, seed=s)
            else:
                labels = simulate_collector_zipf(max_items, beta,
                                                 universe_size, zipf_alpha,
                                                 seed=s)
            for j, n in enumerate(effort_levels):
                if n <= len(labels):
                    runs[r, j] = chao1(labels[:n])['s_hat']
        return np.nanmean(runs, axis=0), np.nanstd(runs, axis=0)

    def _simulate_oscillator(n_items, universe_size, zipf_alpha, seed=None):
        traj     = simulate_beta_trajectory(n_items, mean_beta=0.0, sd_beta=1.0,
                                            seed=seed)
        rng_o    = np.random.default_rng(seed)
        types    = np.arange(universe_size)
        zp       = 1.0 / np.arange(1, universe_size + 1, dtype=float) ** zipf_alpha
        zp      /= zp.sum()
        labels, seen = [], set()
        seen_arr = np.zeros(universe_size, dtype=bool)
        for i in range(n_items):
            b          = float(traj[i])
            p_override = float(expit(abs(b))) - 0.5
            item       = int(rng_o.choice(types, p=zp))
            if rng_o.random() < p_override:
                if b > 0:
                    unseen_idx = np.where(~seen_arr)[0]
                    if len(unseen_idx) > 0:
                        item = int(rng_o.choice(unseen_idx))
                else:
                    if seen:
                        item = int(rng_o.choice(list(seen)))
            labels.append(item)
            seen.add(item)
            seen_arr[item] = True
        return np.array(labels)

    # Four fixed strategy profiles
    strategies = {
        'Exploiter (β=−1.5)': -1.5,
        'Neutral (β=0)':       0.0,
        'Explorer (β=+1.5)': +1.5,
    }
    effort_curves = {}
    for name, beta in strategies.items():
        mean, sd = _mean_chao1_at_efforts(beta)
        effort_curves[name] = dict(effort=effort_levels,
                                   chao1_mean=mean, chao1_sd=sd,
                                   bias_mean=mean - universe_size)
    mean, sd = _mean_chao1_at_efforts(None, osc=True)
    effort_curves['Oscillator'] = dict(effort=effort_levels,
                                       chao1_mean=mean, chao1_sd=sd,
                                       bias_mean=mean - universe_size)

    # Scatter: n_scatter collectors with beta uniformly in [-2, 2],
    # each averaged over n_reps realisations at scatter_effort items
    betas = np.linspace(-2.0, 2.0, n_scatter)
    bias_means, bias_sds = [], []
    for beta in betas:
        vals = [chao1(simulate_collector_zipf(scatter_effort, beta,
                                              universe_size, zipf_alpha,
                                              seed=int(rng.integers(1e9))))['s_hat']
                - universe_size
                for _ in range(n_reps)]
        bias_means.append(np.mean(vals))
        bias_sds.append(np.std(vals))

    return dict(effort_curves=effort_curves,
                scatter=dict(beta=betas,
                             bias_mean=np.array(bias_means),
                             bias_sd=np.array(bias_sds)),
                s_true=universe_size)


def plot_chao1_simulation(sim: dict, show: bool = True) -> plt.Figure:
    """
    Single-panel figure from run_chao1_simulation output.

    Chao1 estimate vs collection effort for four strategy profiles.
    """
    effort_curves = sim['effort_curves']
    s_true        = sim['s_true']

    palette = {
        'Exploiter (β=−1.5)':            '#E69F00',
        'Neutral (β=0)':                  'black',
        'Explorer (β=+1.5)':             '#0072B2',
        'Oscillator (mean β=0, SD=1.0)': '#009E73',
    }
    # Rename key for display
    effort_curves = {
        ('Oscillator (mean β=0, SD=1.0)' if k == 'Oscillator' else k): v
        for k, v in effort_curves.items()
    }

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.axhline(s_true, color='black', lw=1.5, ls='--',
               label=f'$S_{{true}} = {s_true}$')
    for name, data in effort_curves.items():
        c  = palette.get(name, 'grey')
        mn = data['chao1_mean']
        sd = data['chao1_sd']
        ax.plot(data['effort'], mn, color=c, lw=2, label=name)
        ax.fill_between(data['effort'], np.maximum(mn - sd, 0), mn + sd,
                        color=c, alpha=0.15)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('Collection effort (items)')
    ax.set_ylabel(r'$\hat{S}_{\mathrm{Chao1}}$')
    ax.set_title('Chao1 estimate vs effort (mean ± 1 SD)')
    ax.legend(fontsize=8)

    plt.tight_layout()
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 11. Chao1 calibration heatmap (strategy mean × SD)
# ---------------------------------------------------------------------------

def simulate_beta_trajectory(n_days: int,
                              mean_beta: float,
                              sd_beta: float,
                              lengthscale: float = 0.3,
                              seed=None) -> np.ndarray:
    """
    Generate a smooth beta trajectory with exact sample SD = sd_beta.

    Draws from a GP with squared-exponential covariance, then standardises
    the realisation so its sample SD equals sd_beta exactly.  This makes
    sd_beta directly interpretable as the temporal variability of beta —
    i.e. how much the strategy trajectory swings — and is the quantity
    labelled SD(beta) on the heatmap y-axis.

    To place an empirical collector on the heatmap use posterior_sd_beta(),
    which computes SD(beta) directly from the posterior trajectory draws.

    Parameters
    ----------
    n_days      : number of time steps
    mean_beta   : target mean of the trajectory
    sd_beta     : target sample SD (0 = constant strategy)
    lengthscale : GP length-scale as fraction of total duration
    seed        : random seed

    Returns
    -------
    trajectory : shape (n_days,)
    """
    rng = np.random.default_rng(seed)
    if n_days == 1:
        return np.array([mean_beta])
    t = np.linspace(0, 1, n_days)
    K = np.exp(-0.5 * ((t[:, None] - t[None, :]) / lengthscale) ** 2)
    K += 1e-6 * np.eye(n_days)
    raw = rng.multivariate_normal(np.zeros(n_days), K)
    raw = (raw - raw.mean()) / (raw.std() + 1e-8)
    return mean_beta + sd_beta * raw


def posterior_sd_beta(beta_result: dict, hdi_prob: float = 0.94) -> dict:
    """
    Compute SD(beta) directly from posterior trajectory draws.

    For each posterior draw the full beta(t) trajectory is available in the
    trace.  Computing the sample SD of each draw gives a distribution over
    SD(beta) values that is directly comparable to the heatmap y-axis.

    Individual draws are full GP realisations; unlike the posterior mean they
    are not shrunk toward zero, so their sample SD estimates the true
    trajectory variability more faithfully than either SD(beta_hat) or the
    eta_gp-based correction.

    Parameters
    ----------
    beta_result : dict returned by estimate_beta_t (must contain 'trace')
    hdi_prob    : HDI probability, default 0.94

    Returns
    -------
    dict with keys:
        mean   : float  — posterior mean of SD(beta)
        hdi    : (2,) array — lower, upper HDI bounds
        draws  : (n_draws,) array — SD value for every posterior draw
    """
    trace     = beta_result['trace']
    beta_post = trace.posterior['beta'].values          # (chains, draws, D)
    beta_flat = beta_post.reshape(-1, beta_post.shape[-1])  # (n_draws, D)
    sd_draws  = beta_flat.std(axis=1)                   # (n_draws,)
    return dict(
        mean  = float(sd_draws.mean()),
        hdi   = az.hdi(sd_draws, hdi_prob=hdi_prob),
        draws = sd_draws,
    )


def simulate_collector_from_trajectory(beta_trajectory: np.ndarray,
                                        universe_size: int = 500,
                                        items_per_day: tuple = (3, 8),
                                        zipf_alpha: float = 1.0,
                                        seed=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate an item-level archive from a day-by-day beta trajectory.

    Uses the same Zipf + override sampling model as simulate_collector_zipf
    but with a per-day beta value.

    Parameters
    ----------
    beta_trajectory : shape (n_days,), beta value for each day
    universe_size   : S_true — total types in the repertoire
    items_per_day   : (min, max) items collected per day (uniform draw)
    zipf_alpha      : Zipf exponent (1.5 canonical; higher = more skewed)
    seed            : random seed

    Returns
    -------
    labels : item-level type labels, shape (N,)
    dates  : item-level dates as datetime64[D], shape (N,)
    """
    rng = np.random.default_rng(seed)
    n_days = len(beta_trajectory)
    types = np.arange(universe_size)
    zipf_probs = 1.0 / np.arange(1, universe_size + 1, dtype=float) ** zipf_alpha
    zipf_probs /= zipf_probs.sum()

    base_date = np.datetime64('2000-01-01', 'D')
    labels, dates = [], []
    seen = set()
    seen_arr = np.zeros(universe_size, dtype=bool)  # fast mask for unseen lookup

    for d in range(n_days):
        beta = float(beta_trajectory[d])
        p_override = float(expit(abs(beta))) - 0.5
        n_items = int(rng.integers(items_per_day[0], items_per_day[1] + 1))
        for _ in range(n_items):
            item = int(rng.choice(types, p=zipf_probs))
            if rng.random() < p_override:
                if beta > 0:
                    unseen_idx = np.where(~seen_arr)[0]
                    if len(unseen_idx) > 0:
                        item = int(rng.choice(unseen_idx))
                else:
                    if seen:
                        item = int(rng.choice(list(seen)))
            labels.append(item)
            dates.append(base_date + d)
            seen.add(item)
            seen_arr[item] = True

    return np.array(labels), np.array(dates, dtype='datetime64[D]')


def _heatmap_one_rep(bm: float, bs: float, n_days: int,
                     universe_size: int, items_per_day: tuple,
                     seed: int, zipf_alpha: float = 1.0) -> float:
    """Single replicate for the heatmap grid (importable for joblib)."""
    traj = simulate_beta_trajectory(n_days, bm, bs, seed=seed)
    labels, _ = simulate_collector_from_trajectory(
        traj, universe_size, items_per_day, zipf_alpha=zipf_alpha, seed=seed + 1
    )
    s_hat = chao1(labels)['s_hat']
    return (s_hat - universe_size) / universe_size



def run_chao1_heatmap(beta_means: np.ndarray = None,
                      beta_sds: np.ndarray = None,
                      n_days: int = 300,
                      universe_size: int = 500,
                      items_per_day: tuple = (3, 8),
                      zipf_alpha: float = 1.0,
                      n_reps: int = 20,
                      seed: int = 42) -> dict:
    """
    Simulate Chao1 relative bias on a (mean_beta, sd_beta) grid.

    For each grid point, generates R smooth beta trajectories, simulates
    a collector, and computes raw Chao1 bias.

    Parameters
    ----------
    beta_means   : x-axis values, default linspace(-2, 2, 15)
    beta_sds     : y-axis values, default linspace(0, 1.5, 10)
    n_days       : collection days per simulated collector
    universe_size: S_true
    items_per_day: (min, max) items per day
    zipf_alpha   : Zipf exponent for the type-frequency distribution (default 1.0)
    n_reps       : replicates per grid point
    seed         : master random seed

    Returns
    -------
    dict with keys:
      'bias_grid'    : (n_sds, n_means) mean raw relative bias
      'bias_sd_grid' : (n_sds, n_means) SD of raw bias
      'bias_raw'     : (n_sds, n_means, n_reps) all raw replicates
      'beta_means', 'beta_sds', 'universe_size', 'zipf_alpha'
    """
    if beta_means is None:
        beta_means = np.linspace(-2.0, 2.0, 15)
    if beta_sds is None:
        beta_sds = np.linspace(0.0, 1.5, 10)

    beta_means = np.asarray(beta_means)
    beta_sds   = np.asarray(beta_sds)
    n_bm, n_bs = len(beta_means), len(beta_sds)
    total      = n_bm * n_bs

    rng = np.random.default_rng(seed)
    all_seeds = rng.integers(0, 2**31, size=(n_bs, n_bm, n_reps))

    bias_raw = np.full((n_bs, n_bm, n_reps), np.nan)

    # ── Parallel execution ────────────────────────────────────────────────
    try:
        from joblib import Parallel, delayed

        def _cell(i, j):
            return np.array([
                _heatmap_one_rep(beta_means[j], beta_sds[i], n_days,
                                 universe_size, items_per_day,
                                 int(all_seeds[i, j, r]), zipf_alpha)
                for r in range(n_reps)
            ])

        flat = Parallel(n_jobs=-1, verbose=1)(
            _cell(i, j)
            for i in range(n_bs)
            for j in range(n_bm)
        )
        for idx, (i, j) in enumerate(
            (i, j) for i in range(n_bs) for j in range(n_bm)
        ):
            bias_raw[i, j] = flat[idx]

    # ── Sequential fallback ───────────────────────────────────────────────
    except ImportError:
        try:
            from tqdm import tqdm
            pbar = tqdm(total=total, desc='Heatmap grid')
        except ImportError:
            pbar = None
            print(f'Running {total} grid points × {n_reps} reps...')

        done = 0
        for i in range(n_bs):
            for j in range(n_bm):
                for r in range(n_reps):
                    s = int(all_seeds[i, j, r])
                    bias_raw[i, j, r] = _heatmap_one_rep(
                        beta_means[j], beta_sds[i], n_days,
                        universe_size, items_per_day, s, zipf_alpha
                    )
                done += 1
                if pbar is not None:
                    pbar.update(1)
                elif done % 10 == 0:
                    print(f'  {done}/{total}', end='\r', flush=True)

        if pbar is not None:
            pbar.close()
        else:
            print(f'  {total}/{total}')

    return dict(
        bias_grid    = np.nanmean(bias_raw, axis=2),
        bias_sd_grid = np.nanstd(bias_raw,  axis=2),
        bias_raw     = bias_raw,
        beta_means   = beta_means,
        beta_sds     = beta_sds,
        universe_size= universe_size,
        zipf_alpha   = zipf_alpha,
    )


def plot_chao1_heatmap(heatmap: dict, show: bool = True):
    """
    Single calibration figure from run_chao1_heatmap output.

    Layout: left column — two slice plots stacked (constant-strategy top,
    zero-mean oscillator bottom); right column — full heatmap.

    Returns the figure.
    """
    import matplotlib.patches as mpatches

    FS = 12   # base font size; increase to scale the whole figure

    bias_grid    = heatmap['bias_grid']
    bias_sd_grid = heatmap['bias_sd_grid']
    beta_means   = heatmap['beta_means']
    beta_sds     = heatmap['beta_sds']

    X, Y = np.meshgrid(beta_means, beta_sds)
    contour_levels = [-0.5, -0.25, 0.0, 0.25, 0.50]
    n_reps = heatmap['bias_raw'].shape[2]
    vmax   = float(np.nanpercentile(np.abs(bias_grid.ravel()), 95))
    vmax   = max(vmax, 0.1)

    # ── layout: left col (slices) + right col (heatmap) ─────────────────
    # constrained_layout aligns axes tops regardless of title line count,
    # which keeps the A/B/C labels at a consistent height in figure space.
    fig = plt.figure(figsize=(14, 7.2), layout='constrained')
    gs  = fig.add_gridspec(2, 2, width_ratios=[1, 1.2])
    ax_top  = fig.add_subplot(gs[0, 0])   # slice SD ≈ 0
    ax_bot  = fig.add_subplot(gs[1, 0])   # slice mean ≈ 0
    ax_heat = fig.add_subplot(gs[:, 1])   # heatmap (spans both rows)

    # ── shared slice helpers ──────────────────────────────────────────────
    def _add_reference_lines(ax):
        ax.axhline(0, color='black', lw=1.0, ls='--', zorder=2)
        for lv, ls in [( 0.25, ':'), (-0.25, ':'), ( 0.50, '--'), (-0.50, '--')]:
            ax.axhline(lv, color='#333333', lw=0.8, ls=ls, zorder=2)

    def _fill_bands(ax):
        ylo, yhi = ax.get_ylim()
        ax.axhspan( 0.25, min( 0.50, yhi), color='#AAAAAA', alpha=0.25, zorder=1)
        ax.axhspan(max(-0.50, ylo), -0.25, color='#AAAAAA', alpha=0.25, zorder=1)
        for y0, y1 in [( 0.50, yhi), (ylo, -0.50)]:
            if y0 < y1:
                ax.axhspan(y0, y1, facecolor='none', edgecolor='#555555',
                           hatch='////', alpha=0.5, zorder=1)

    def _set_ylim(ax, *band_arrays):
        lo = float(np.nanmin([a.min() for a in band_arrays]))
        hi = float(np.nanmax([a.max() for a in band_arrays]))
        pad = max(abs(hi - lo) * 0.25, 0.15)
        ax.set_ylim(lo - pad, hi + pad)

    def _slice_legend(ax, color):
        handles = [
            plt.Line2D([0], [0], color=color, lw=2, label='Mean bias'),
            mpatches.Patch(color='#AAAAAA', alpha=0.40, label='±25–50 % caution'),
            mpatches.Patch(facecolor='none', edgecolor='#333333',
                           hatch='////', label='>50 % bias'),
        ]
        ax.legend(handles=handles, fontsize=FS - 2, loc='upper left')

    bias_ylabel = r'Relative Chao1 bias  $(\hat{S}-S)/S$'

    # ── top-left: slice at SD ≈ 0 ────────────────────────────────────────
    i0   = int(np.argmin(np.abs(beta_sds)))
    b_mn = bias_grid[i0, :]
    b_sd = bias_sd_grid[i0, :]
    ax_top.plot(beta_means, b_mn, 'o-', color='#0072B2', lw=2, ms=4, zorder=3)
    ax_top.fill_between(beta_means, b_mn - b_sd, b_mn + b_sd,
                        color='#0072B2', alpha=0.20, zorder=3)
    _set_ylim(ax_top, b_mn - b_sd, b_mn + b_sd)
    ax_top.set_xlim(beta_means[[0, -1]])
    _add_reference_lines(ax_top)
    _fill_bands(ax_top)
    ax_top.set_xlabel(r'Mean $\hat{\beta}$', fontsize=FS)
    ax_top.set_ylabel(bias_ylabel, fontsize=FS)
    ax_top.set_title(
        fr'Constant strategy  (SD$\hat{{\beta}}$ ≈ {beta_sds[i0]:.2f})',
        fontsize=FS)
    ax_top.tick_params(labelsize=FS - 1)
    _slice_legend(ax_top, '#0072B2')

    # ── bottom-left: slice at mean ≈ 0 ───────────────────────────────────
    j0    = int(np.argmin(np.abs(beta_means)))
    b_mn3 = bias_grid[:, j0]
    b_sd3 = bias_sd_grid[:, j0]
    ax_bot.plot(beta_sds, b_mn3, 'o-', color='#009E73', lw=2, ms=4, zorder=3)
    ax_bot.fill_between(beta_sds, b_mn3 - b_sd3, b_mn3 + b_sd3,
                        color='#009E73', alpha=0.20, zorder=3)
    _set_ylim(ax_bot, b_mn3 - b_sd3, b_mn3 + b_sd3)
    ax_bot.set_xlim(beta_sds[[0, -1]])
    _add_reference_lines(ax_bot)
    _fill_bands(ax_bot)
    ax_bot.set_xlabel(r'SD($\hat{\beta}$)  (temporal variability)', fontsize=FS)
    ax_bot.set_ylabel(bias_ylabel, fontsize=FS)
    ax_bot.set_title(
        fr'Zero-mean oscillator  (mean$\hat{{\beta}}$ ≈ {beta_means[j0]:.2f})',
        fontsize=FS)
    ax_bot.tick_params(labelsize=FS - 1)
    _slice_legend(ax_bot, '#009E73')

    # ── right: heatmap ────────────────────────────────────────────────────
    im = ax_heat.pcolormesh(X, Y, bias_grid, cmap='RdBu_r',
                            vmin=-vmax, vmax=vmax, shading='auto')
    z_min, z_max = float(np.nanmin(bias_grid)), float(np.nanmax(bias_grid))
    lvls = [lv for lv in contour_levels if z_min <= lv <= z_max]
    if lvls:
        cs = ax_heat.contour(X, Y, bias_grid, levels=lvls,
                             colors='black', linewidths=0.7, alpha=0.6)
        ax_heat.clabel(cs, fmt='%+.2f', fontsize=FS - 3, inline=True)
    archetypes = [('Exploiter', -1.5, 0.1), ('Neutral', 0.0, 0.1),
                  ('Explorer', +1.5, 0.1), ('Oscillator', 0.0, 1.0)]
    for lbl, bm, bs in archetypes:
        ax_heat.scatter(bm, bs, s=80, color='black', zorder=6)
        va     = 'bottom' if bs < beta_sds.max() - 0.15 else 'top'
        offset = 0.04 if va == 'bottom' else -0.04
        ax_heat.text(bm, bs + offset, lbl, ha='center', va=va, fontsize=FS - 1,
                     fontweight='bold',
                     bbox=dict(fc='white', ec='none', alpha=0.7, pad=1))
    ax_heat.set_xlabel(r'Mean $\hat{\beta}$', fontsize=FS)
    ax_heat.set_ylabel(r'SD($\hat{\beta}$)  (temporal variability)', fontsize=FS)
    ax_heat.tick_params(labelsize=FS - 1)
    cbar = fig.colorbar(im, ax=ax_heat, shrink=0.85)
    cbar.set_label(r'Relative bias  $(\hat{S}-S_\mathrm{true})/S_\mathrm{true}$',
                   fontsize=FS)
    cbar.ax.tick_params(labelsize=FS - 1)
    ax_heat.set_title(
        'Chao1 calibration heatmap\n'
        r'$S_\mathrm{true}=' + str(heatmap['universe_size']) + r'$, '
        f'zipf α={heatmap.get("zipf_alpha", 1.0)}, {n_reps} reps/cell',
        fontsize=FS)

    # ── subplot labels ────────────────────────────────────────────────────
    # Use a fixed point-space offset from each axis top-left corner so that
    # labels on axes of different heights stay at the same absolute distance.
    from matplotlib.transforms import ScaledTranslation
    offset = ScaledTranslation(-8 / 72, 5 / 72, fig.dpi_scale_trans)
    for ax, label in [(ax_top, 'A'), (ax_bot, 'B'), (ax_heat, 'C')]:
        ax.text(0, 1, label, transform=ax.transAxes + offset,
                fontsize=FS + 3, fontweight='bold', va='bottom', ha='right')

    if show:
        plt.show()

    return fig


# ---------------------------------------------------------------------------
# 13. Creator / informant name standardization
# ---------------------------------------------------------------------------

import re as _re

_TUSSENVOEGSELS = {
    'van', 'de', 'den', 'der', 'ten', 'ter', 'op', 'het', "'t",
    'van de', 'van den', 'van der', 'van het', "van 't",
    'op de', 'op den', 'uit de', 'in de', 'uit den',
}

_NUMBERING_RE  = _re.compile(r'\s*\(\d+\)\s*')       # (1), (2), …
_BRACKET_NOTE_RE = _re.compile(r'\s*\[[^\]]*\]\s*')  # [anything in square brackets]
_EQUIV_RE     = _re.compile(r'\(\s*=\s*([^)]+?)(\?)?\s*\)')


def _extract_equiv_hint(name: str) -> tuple[str, 'str | None', bool]:
    """Extract an equivalence cross-reference from a name string.

    "Sytsema, Simon A. (= Sietsema, Simon)"   → ("Sytsema, Simon A.",  "Sietsema, Simon",   True)
    "Sietsema, Simon (= Sytsema, Simon A.?)"  → ("Sietsema, Simon",    "Sytsema, Simon A.", False)
    "Bakker, Jan"                             → ("Bakker, Jan",         None,                False)

    Returns (clean_name, referenced_name_or_None, is_certain).
    is_certain is True when no '?' is present in the annotation.
    """
    m = _EQUIV_RE.search(name)
    if not m:
        return (name, None, False)
    clean   = _EQUIV_RE.sub('', name).strip().strip(',').strip()
    ref     = m.group(1).strip().rstrip('?').strip()
    certain = m.group(2) is None   # no trailing '?' → certain
    return (clean, ref if ref else None, certain)


def _compact_dotted(s: str) -> str:
    """Collapse spaces within single-letter dotted sequences.

    "A. N."   → "A.N."
    "v. d."   → "v.d."
    "J.v. d." → "J.v.d."
    """
    prev = None
    while prev != s:
        prev = s
        s = _re.sub(r'(?<!\w)([A-Za-z])\.\s+([A-Za-z])\.', r'\1.\2.', s)
    return s


def _split_cap_lower(s: str) -> str:
    """Insert space where a capital initial runs directly into a lowercase letter.

    "J.v.d." → "J. v.d."
    """
    return _re.sub(r'([A-Z])\.([a-z])', r'\1. \2', s)


def _parse_name_parts(normed: str) -> tuple[str, str, str]:
    """Parse a name → (last_lower, tv_lower, first_str).

    Handles both:
    - Canonical "Last, First [tv]" form (comma present): last = everything
      before the first comma (may contain hyphens / spaces for double surnames).
    - Intermediate "First [tv] Last" form (no comma): last = final token.
    """
    if ',' in normed:
        last, _, rest = normed.partition(',')
        rest = rest.strip()
        tokens = rest.split()
        tv = ''
        if len(tokens) >= 2 and ' '.join(tokens[-2:]).lower() in _TUSSENVOEGSELS:
            tv, tokens = ' '.join(tokens[-2:]).lower(), tokens[:-2]
        elif tokens and tokens[-1].lower() in _TUSSENVOEGSELS:
            tv, tokens = tokens[-1].lower(), tokens[:-1]
        return (last.strip().lower(), tv, ' '.join(tokens))

    tokens = normed.split()
    if not tokens:
        return ('', '', '')
    if len(tokens) == 1:
        return (tokens[0].lower(), '', '')
    last = tokens[-1]
    rest = tokens[:-1]
    tv = ''
    if len(rest) >= 2 and ' '.join(rest[-2:]).lower() in _TUSSENVOEGSELS:
        tv, rest = ' '.join(rest[-2:]).lower(), rest[:-2]
    elif rest and rest[-1].lower() in _TUSSENVOEGSELS:
        tv, rest = rest[-1].lower(), rest[:-1]
    return (last.lower(), tv, ' '.join(rest))


def _first_key(first: str) -> str:
    """Comparison key for first-name part: strip periods/spaces, lowercase.

    "A.N." and "A. N." both → "an"
    """
    return _re.sub(r'[\.\s]', '', first).lower()


def _initials_key(first: str) -> str:
    """Uppercase initials extracted from a first-name string (tv tokens skipped).

    "Wim"      → "W"
    "A.N."     → "AN"
    "Gerardus Hubertus" → "GH"
    """
    return ''.join(
        t[0].upper()
        for t in first.split()
        if t and t[0].isalpha() and t.lower() not in _TUSSENVOEGSELS
    )


def _is_initial_only(first: str) -> bool:
    """True if every non-tv token is a bare initial (single letter ± period)."""
    tokens = [t for t in first.split() if t.lower() not in _TUSSENVOEGSELS]
    return bool(tokens) and all(_re.fullmatch(r'[A-Za-z]\.?', t) for t in tokens)


def _to_lastname_first(name: str) -> str:
    """Reformat intermediate "First [tv] Last" → canonical "Last, First [tv]".

    "Jan Bakker"                       → "Bakker, Jan"
    "A.N. van Wijk"                    → "Wijk, A.N. van"
    "T.G. van der Meulen"              → "Meulen, T.G. van der"
    "Gerardus Hubertus Joseph Nijssen" → "Nijssen, Gerardus Hubertus Joseph"

    Names that cannot be parsed (single token, already contain a comma,
    or empty) are returned unchanged.
    """
    if not name or ',' in name:
        return name
    tokens = name.split()
    if len(tokens) < 2:
        return name
    last = tokens[-1]
    rest = tokens[:-1]
    tv = ''
    if len(rest) >= 2 and ' '.join(rest[-2:]).lower() in _TUSSENVOEGSELS:
        tv, rest = ' '.join(rest[-2:]), rest[:-2]
    elif rest and rest[-1].lower() in _TUSSENVOEGSELS:
        tv, rest = rest[-1], rest[:-1]
    first  = ' '.join(rest)
    suffix = f'{first} {tv}'.strip() if tv else first
    return f'{last}, {suffix}' if suffix else last


def standardize_creator_name(name: str) -> str:
    """Normalise a single creator name to intermediate "First [tv] Last" form.

    Steps
    -----
    1. Remove trailing (1) / (2) … numbering.
    2. Collapse dotted sequences: "A. N." → "A.N.", "v. d." → "v.d."
    3. Split capital initial run-on with lowercase: "J.v.d." → "J. v.d."
    4. Handle comma format:
         - Three or more comma-parts whose last is a complete name → use last
           part directly (handles "Meulen, …, T.G. van der Meulen").
         - Two-part "Last, First [tv]" → "First [tv] Last".
    5. Collapse internal whitespace.
    """
    if not isinstance(name, str) or not name.strip():
        return name
    name, _, _ = _extract_equiv_hint(name)     # strip (= ...) annotation first
    name = _BRACKET_NOTE_RE.sub('', name).strip()  # strip [any note in brackets]
    name = _NUMBERING_RE.sub('', name).strip()     # strip (1), (2), …
    name = _compact_dotted(name)
    name = _split_cap_lower(name)
    name = ' '.join(name.split())

    if ',' not in name:
        return name

    parts = [p.strip() for p in name.split(',')]

    def _looks_complete(s: str) -> bool:
        toks = s.split()
        return (len(toks) >= 2) or (bool(toks) and '.' in toks[0])

    # Three or more parts where the last is a complete standalone name:
    # "Meulen, Tjibbe Gearts van der, T.G. van der Meulen"
    # → extract last name from parts[0], first from parts[-1]
    if len(parts) >= 3 and _looks_complete(parts[-1]):
        # parts[-1] may itself be "First [tv] Last" — convert and re-parse
        # to get a clean "OriginalLast, First [tv]" canonical form.
        candidate = _to_lastname_first(parts[-1])
        # If _to_lastname_first changed it, trust it; otherwise use parts[0]+parts[-1]
        if ',' in candidate:
            return candidate
        return f'{parts[0]}, {parts[-1]}'

    # Standard "Last, First [tv]" — return as-is (already canonical form).
    # parts[0] is the full last name (may be hyphenated, e.g. "Jansma - Boskma").
    last, rest = parts[0], ' '.join(parts[1:])
    return f'{last}, {rest}'.strip(',')


def deduplicate_creators(
    creators: 'np.ndarray | list',
    verbose: bool = False,
) -> dict:
    """Build original_name → canonical_name mapping for one collector's data.

    Strategy
    --------
    1. Normalise every name with ``standardize_creator_name`` (strips
       numbering and ``(= ...)`` equivalence annotations).
    2. Collect explicit equivalence hints: certain ``(= Name)`` annotations
       (no ``?``) create forced merge pairs regardless of last-name differences.
       Uncertain ``(= Name?)`` annotations are printed as warnings.
    3. Group by (last_name, tussenvoegsel) — **exact match only**.
       "Veenstra" ≠ "Feenstra", "Wijk" ≠ "Dijk" — never merged automatically.
    4. Within each last-name group merge entries whose first-name parts are
       compatible:
         a. Identical after stripping periods/spaces ("A.N." = "A. N.").
         b. One is initial-only AND its initials match the start of the full
            form AND there is no other full-name member whose initials start
            the same way (ambiguity guard: "W. Mulder" is not merged when
            both "Wim Mulder" and "Wouter Mulder" are present).
    5. Apply forced merges from step 2, then assign canonical names.
    6. Canonical = ``_to_lastname_first`` of the most common non-initial
       variant (falling back to most common variant when all are initials).

    Parameters
    ----------
    creators : raw creator array for a *single* collector.
    verbose  : print every merge made.

    Returns
    -------
    dict mapping each original name to its canonical form.
    """
    from collections import Counter

    creators = list(creators)
    counts   = Counter(creators)
    unique   = list(dict.fromkeys(creators))
    normed   = [standardize_creator_name(n) for n in unique]

    # Collect equivalence hints from raw names (before normalisation strips them)
    # forced_merges: list of (idx_a, idx_b) pairs that must be merged
    # normed_to_idx: map normalised name → index for hint resolution
    normed_to_idx: dict[str, int] = {nm: i for i, nm in enumerate(normed)}
    forced_merges: list[tuple[int, int]] = []
    for i, raw in enumerate(unique):
        clean, ref, certain = _extract_equiv_hint(raw)
        if ref is None:
            continue
        ref_normed = standardize_creator_name(ref)
        if ref_normed in normed_to_idx:
            j = normed_to_idx[ref_normed]
            if certain:
                forced_merges.append((i, j))
            elif verbose:
                print(f'  uncertain equivalence: "{normed[i]}" ≈? "{normed[j]}" '
                      f'(from annotation — review manually)')

    # Group indices by (last_lower, tv_lower) — exact match
    lt_groups: dict[tuple, list[int]] = {}
    for i, nm in enumerate(normed):
        last, tv, _ = _parse_name_parts(nm)
        lt_groups.setdefault((last, tv), []).append(i)

    mapping: dict[str, str] = {}

    for members in lt_groups.values():
        if len(members) == 1:
            mapping[unique[members[0]]] = _to_lastname_first(normed[members[0]])
            continue

        firsts = [_parse_name_parts(normed[i])[2] for i in members]

        # Sub-group by first-key (handles punctuation variants: "A.N." = "A. N.")
        key_to_idxs: dict[str, list[int]] = {}
        for idx, fi in zip(members, firsts):
            key_to_idxs.setdefault(_first_key(fi), []).append(idx)

        # Separate initial-only sub-groups from full-name sub-groups
        full_groups = {k: v for k, v in key_to_idxs.items()
                       if not _is_initial_only(_parse_name_parts(normed[v[0]])[2])}
        init_groups = {k: v for k, v in key_to_idxs.items()
                       if _is_initial_only(_parse_name_parts(normed[v[0]])[2])}

        # Try to absorb each initial group into an unambiguous full-name group
        for ik, i_idxs in init_groups.items():
            ini = _initials_key(_parse_name_parts(normed[i_idxs[0]])[2])
            matches = [fk for fk in full_groups
                       if _initials_key(
                           _parse_name_parts(normed[full_groups[fk][0]])[2]
                       ).startswith(ini)]
            if len(matches) == 1:
                full_groups[matches[0]].extend(i_idxs)   # unambiguous → absorb
            else:
                full_groups[ik] = i_idxs                 # ambiguous → keep separate

        # Assign canonical for each final sub-group
        for sub_idxs in full_groups.values():
            best = max(sub_idxs, key=lambda i: (
                counts[unique[i]],
                not _is_initial_only(_parse_name_parts(normed[i])[2]),
                -len(normed[i]),
            ))
            canonical = _to_lastname_first(normed[best])
            for i in sub_idxs:
                mapping[unique[i]] = canonical
                if verbose and _to_lastname_first(normed[i]) != canonical:
                    print(f'  merge: "{unique[i]}"  →  "{canonical}"')

    # Apply forced merges from (= ...) equivalence annotations.
    # Redirect every entry that maps to the same canonical as idx_b to idx_a's canonical,
    # choosing the most-common variant as the final canonical.
    for ia, ib in forced_merges:
        canon_a = mapping.get(unique[ia])
        canon_b = mapping.get(unique[ib])
        if canon_a is None or canon_b is None or canon_a == canon_b:
            continue
        # Pick canonical from whichever side has higher total count
        count_a = sum(counts[u] for u, c in mapping.items() if c == canon_a)
        count_b = sum(counts[u] for u, c in mapping.items() if c == canon_b)
        winner, loser = (canon_a, canon_b) if count_a >= count_b else (canon_b, canon_a)
        for orig, canon in list(mapping.items()):
            if canon == loser:
                mapping[orig] = winner
                if verbose:
                    print(f'  equiv-merge: "{orig}"  →  "{winner}"')

    return mapping


def apply_creator_standardization(
    creators: 'np.ndarray',
    verbose: bool = False,
) -> 'np.ndarray':
    """Standardise and deduplicate creator names for one collector's data.

    Returns an array of canonical "Last, First [tv]" strings, same shape as
    input.  Pass ``verbose=True`` to print every merge made.
    """
    mapping = deduplicate_creators(creators, verbose=verbose)
    return np.array([
        mapping.get(c, _to_lastname_first(standardize_creator_name(c))
                    if isinstance(c, str) else c)
        for c in creators
    ])


# ---------------------------------------------------------------------------
# 14. Informant-level analysis
# ---------------------------------------------------------------------------

def daily_novelty_decomposition(labels: np.ndarray,
                                 dates: np.ndarray,
                                 creators: np.ndarray) -> pd.DataFrame:
    """
    Decompose daily new-type counts by informant (creator) status.

    For each collection day, splits k_d into types contributed by informants
    the collector visits for the first time on that day (k_from_new) vs
    informants previously visited (k_from_return).

    Within-day priority rule: if a type is new and appears from both a new
    and a returning informant on the same day, it is assigned to the new
    informant.

    Parameters
    ----------
    labels   : type-label sequence, shape (N,)
    dates    : np.datetime64 array, shape (N,), sorted ascending
    creators : informant/creator identifiers, shape (N,)

    Returns
    -------
    pd.DataFrame indexed by collection day with columns:
        day                 : collection day (datetime64)
        k_total             : total new types on this day
        k_from_new          : new types contributed by first-visit informants
        k_from_return       : new types contributed by returning informants
        n_informants        : distinct informants on this day
        n_new_informants    : informants seen for the first time
        n_return_informants : informants seen on a prior day
    """
    labels   = np.asarray(labels)
    creators = np.asarray(creators)
    dates    = np.asarray(dates, dtype='datetime64[D]')

    unique_days = np.unique(dates)

    seen_types:    set = set()
    seen_creators: set = set()

    rows = []
    for day in unique_days:
        mask = dates == day

        day_labels   = labels[mask]
        day_creators = creators[mask]

        today_creators = set(day_creators)
        new_creators   = today_creators - seen_creators
        return_creators = today_creators & seen_creators

        n_new_informants    = len(new_creators)
        n_return_informants = len(return_creators)
        n_informants        = len(today_creators)

        # For each new type today, identify whether it was seen from a
        # new informant or a returning informant.
        # New-informant priority: if a type appears from both, assign to new.
        new_types_from_new    = set()
        new_types_from_return = set()

        for lbl, cre in zip(day_labels, day_creators):
            if lbl in seen_types:
                continue  # type already known before today
            if cre in new_creators:
                new_types_from_new.add(lbl)
            else:
                # Returning informant — only record if not already claimed by new
                if lbl not in new_types_from_new:
                    new_types_from_return.add(lbl)

        # A type may have been tentatively put in return but later appear
        # from a new informant — the loop above handles priority correctly
        # because we add to new_types_from_new unconditionally and to
        # return only when not already in new_types_from_new.
        # However items are visited sequentially so we need a second pass
        # to remove any type from return that was later seen from a new
        # informant on the same day.
        new_types_from_return -= new_types_from_new

        k_from_new    = len(new_types_from_new)
        k_from_return = len(new_types_from_return)
        k_total       = k_from_new + k_from_return

        rows.append(dict(
            day=day,
            k_total=k_total,
            k_from_new=k_from_new,
            k_from_return=k_from_return,
            n_informants=n_informants,
            n_new_informants=n_new_informants,
            n_return_informants=n_return_informants,
        ))

        seen_types    |= set(day_labels)
        seen_creators |= today_creators

    df = pd.DataFrame(rows)
    df['day'] = df['day'].astype('datetime64[ns]')
    return df.reset_index(drop=True)


def plot_novelty_decomposition(decomp_df: pd.DataFrame,
                                name: str,
                                window: int = 30,
                                show: bool = True) -> plt.Figure:
    """
    Stacked area plot decomposing daily new types by informant status.

    Shows rolling-mean smoothed contributions from first-visit informants
    (k_from_new, green) and returning informants (k_from_return, blue) as
    stacked areas, with the total k_total overlaid as a thin black line.

    Parameters
    ----------
    decomp_df : output of daily_novelty_decomposition
    name      : collector name (used in title)
    window    : rolling mean window in days
    show      : whether to call plt.show()

    Returns
    -------
    matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(10, 4))

    x    = np.arange(len(decomp_df))
    roll = lambda col: decomp_df[col].rolling(window, center=True,
                                               min_periods=1).mean().values

    k_new    = roll('k_from_new')
    k_return = roll('k_from_return')
    k_total  = roll('k_total')

    ax.stackplot(x, k_new, k_return,
                 labels=['From new informants', 'From returning informants'],
                 colors=['#009E73', '#0072B2'],
                 alpha=0.6)
    ax.plot(x, k_total, color='black', lw=1.5, label='Total (k_total)')

    ax.set_xlabel('Collection day')
    ax.set_ylabel('New types per day (rolling mean)')
    ax.set_title(f'{name} \u2014 novelty decomposition by informant status')
    ax.legend(fontsize=9)

    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_beta_vs_return_proportion(type_result: dict,
                                   decomp_df: pd.DataFrame,
                                   name: str,
                                   show: bool = True) -> plt.Figure:
    """
    Scatter plot of β_d (tale-type bias) vs the proportion of daily novelty
    contributed by returning informants.

    Each point is one collection day in the trimmed range (days with k_total=0
    are excluded — proportion undefined).  A linear fit and Pearson correlation
    are overlaid.

    A negative correlation indicates that exploitation phases (β_d < 0)
    coincide with days where returning informants supply more of the new tale
    types — consistent with the hypothesis that social deepening drives
    tale-type repetition.

    Parameters
    ----------
    type_result : output of analyze_collector (contains d_start, D,
                  beta['beta_mean'])
    decomp_df   : output of daily_novelty_decomposition for the same collector
                  and dates; must have the same number of rows as type_result['D']
    name        : collector name (used in title)
    show        : whether to call plt.show()

    Returns
    -------
    matplotlib Figure
    """
    d_start   = type_result['d_start']
    D         = type_result['D']
    beta_mean = type_result['beta']['beta_mean']   # shape (D - d_start,)

    # Slice decomp to trimmed range (aligned by day rank)
    decomp_tr = decomp_df.iloc[d_start:D].reset_index(drop=True)

    k_total  = decomp_tr['k_total'].values.astype(float)
    k_return = decomp_tr['k_from_return'].values.astype(float)

    # Exclude days with no new types
    valid       = k_total > 0
    beta_v      = beta_mean[valid]
    prop_return = k_return[valid] / k_total[valid]

    # Pearson correlation
    r, p = pearsonr(beta_v, prop_return)

    # Linear fit
    slope, intercept = np.polyfit(beta_v, prop_return, 1)
    x_fit = np.linspace(beta_v.min(), beta_v.max(), 200)
    y_fit = slope * x_fit + intercept

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.scatter(beta_v, prop_return, alpha=0.45, s=18,
               color='#0072B2', edgecolors='none', label='Collection day')
    ax.plot(x_fit, y_fit, color='#D55E00', lw=1.8, label='Linear fit')
    ax.axvline(0, color='grey', lw=1.0, ls='--')

    p_str = f'{p:.3f}' if p >= 0.001 else f'{p:.2e}'
    ax.annotate(f'r = {r:+.3f},  p = {p_str}  (n = {int(valid.sum())})',
                xy=(0.05, 0.93), xycoords='axes fraction', fontsize=9)

    ax.set_xlabel(r'$\beta_d$ (posterior mean)')
    ax.set_ylabel('Proportion of novelty from returning informants')
    ax.set_title(f'{name} \u2014 \u03b2\u2084 vs return-informant share')
    ax.legend(fontsize=9)

    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_novelty_rates_by_informant(labels: np.ndarray,
                                    dates: np.ndarray,
                                    creators: np.ndarray,
                                    type_result: dict,
                                    name: str,
                                    window: int = 30,
                                    show: bool = True) -> plt.Figure:
    """
    Two-panel plot comparing tale-type novelty rates for new vs returning
    informants, alongside the β_d trajectory.

    Top panel:
        Rolling P(new type | new informant) [green] and
        rolling P(new type | returning informant) [blue] over observation
        days.  The gap between the two lines is shaded.  Rates are computed
        as rolling sums of new-type items divided by rolling sums of total
        items, so days with few items of a given informant type contribute
        proportionally rather than dominating.

    Bottom panel:
        β_d posterior mean and 94% HDI (same as plot_collector bottom panel).

    Both panels share the x-axis (observation day rank 0 … D-1).

    Parameters
    ----------
    labels      : type-label sequence, shape (N,), sorted by date
    dates       : np.datetime64 array, shape (N,), sorted ascending
    creators    : informant identifiers, shape (N,)
    type_result : output of analyze_collector (provides d_start, D,
                  beta['beta_mean'], beta['beta_hdi'])
    name        : collector name (used in title)
    window      : rolling window width in collection days
    show        : whether to call plt.show()

    Returns
    -------
    matplotlib Figure
    """
    labels   = np.asarray(labels)
    creators = np.asarray(creators)
    dates    = np.asarray(dates, dtype='datetime64[D]')

    unique_days = np.unique(dates)
    D           = len(unique_days)
    day_rank    = {d: i for i, d in enumerate(unique_days)}

    # Day-level counts: items and new-type introductions, split by informant type
    items_new_inf   = np.zeros(D)   # total items from new informants
    items_ret_inf   = np.zeros(D)   # total items from returning informants
    novel_new_inf   = np.zeros(D)   # new-type introductions via new informants
    novel_ret_inf   = np.zeros(D)   # new-type introductions via returning informants

    seen_types:    set = set()
    seen_creators: set = set()

    for day in unique_days:
        d    = day_rank[day]
        mask = dates == day

        day_labels   = labels[mask]
        day_creators = creators[mask]

        today_new_inf = set(day_creators) - seen_creators
        day_new_types: set = set()   # types first seen today (to avoid double-count)

        for lbl, cre in zip(day_labels, day_creators):
            is_new_inf  = cre in today_new_inf
            is_new_type = (lbl not in seen_types) and (lbl not in day_new_types)

            if is_new_inf:
                items_new_inf[d] += 1
                if is_new_type:
                    novel_new_inf[d] += 1
                    day_new_types.add(lbl)
            else:
                items_ret_inf[d] += 1
                if is_new_type:
                    novel_ret_inf[d] += 1
                    day_new_types.add(lbl)

        seen_types    |= set(day_labels)
        seen_creators |= set(day_creators)

    # Rolling rates: sum numerator and denominator separately, then divide.
    # Use a wider window to reduce noise; adapt to career length.
    eff_window = max(window, D // 12)
    ser = pd.DataFrame({
        'novel_new':  novel_new_inf,
        'items_new':  items_new_inf,
        'novel_ret':  novel_ret_inf,
        'items_ret':  items_ret_inf,
    })
    roll = ser.rolling(eff_window, center=True, min_periods=1).sum()

    # Rates — NaN where a category has no items in the window
    with np.errstate(invalid='ignore'):
        rate_new = np.where(roll['items_new'] > 0,
                            roll['novel_new'] / roll['items_new'], np.nan)
        rate_ret = np.where(roll['items_ret'] > 0,
                            roll['novel_ret'] / roll['items_ret'], np.nan)

    # Single signal: excess novelty of new informants over returning ones.
    # Positive  → new informants bring more new types per item than returning.
    # Negative  → returning informants are the more productive novelty source.
    both = ~np.isnan(rate_new) & ~np.isnan(rate_ret)
    gap  = np.full(D, np.nan)
    gap[both] = rate_new[both] - rate_ret[both]

    x = np.arange(D)

    # β_d arrays
    d_start   = type_result['d_start']
    beta_mean = type_result['beta']['beta_mean']
    beta_hdi  = type_result['beta']['beta_hdi']
    x_tr      = np.arange(d_start, D)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(12, 6), sharex=True,
        gridspec_kw={'height_ratios': [1.2, 1]})

    # --- Top panel: excess novelty rate (new inf − returning inf) ---
    c_new = '#009E73'
    c_ret = '#0072B2'

    ax_top.axhline(0, color='grey', lw=1.0, ls='--')
    ax_top.fill_between(x, gap, 0,
                        where=np.nan_to_num(gap) >= 0,
                        alpha=0.35, color=c_new,
                        label='New inf more novel per item')
    ax_top.fill_between(x, gap, 0,
                        where=np.nan_to_num(gap) < 0,
                        alpha=0.35, color=c_ret,
                        label='Returning inf more novel per item')
    ax_top.plot(x, gap, color='black', lw=1.2)

    ax_top.set_ylabel('P(new type | new inf) − P(new type | returning inf)')
    ax_top.set_title(f'{name} \u2014 excess novelty: new vs returning informants'
                     f'  (rolling {eff_window}-day window)')
    ax_top.legend(fontsize=8, loc='upper right')

    # --- Bottom panel: β_d ---
    ax_bot.axhline(0, color='grey', lw=1.0, ls='--')
    ax_bot.fill_between(x_tr, beta_hdi[0], beta_hdi[1],
                        alpha=0.2, color='#0072B2')
    ax_bot.plot(x_tr, beta_mean, color='#0072B2', lw=1.8)
    if d_start > 0:
        ax_bot.axvline(d_start, color='red', lw=1.2, ls=':',
                       label=f'Burn-in cutoff (day {d_start})')
        ax_bot.legend(fontsize=8)
    ax_bot.set_ylabel(r'$\beta_d$')
    ax_bot.set_xlabel('Collection day')

    plt.tight_layout()
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 14. Model comparison — LOO-CV across covariate models
# ---------------------------------------------------------------------------

def compare_models(name: str,
                   labels: np.ndarray,
                   dates: np.ndarray,
                   creators: np.ndarray = None,
                   latitudes: np.ndarray = None,
                   longitudes: np.ndarray = None,
                   n_permutations: int = 1000,
                   coverage_threshold: float = 0.5,
                   time_mode: str = 'observation',
                   gp_samples: int = 1000,
                   gp_tune: int = 1000,
                   gp_chains: int = 2,
                   null_correct_covariates: bool = False,
                   seed: int = 42) -> dict | None:
    """
    Fit and compare four GP models for a single collector using LOO-CV.

    Models
    ------
    M0 : base GP only
    M1 : GP + spatial novelty covariate (requires latitudes/longitudes)
    M2 : GP + informant-switching covariate (requires creators)
    M3 : GP + both covariates (requires both)

    The permutation null (μ_d) and burn-in are computed once and shared
    across all models.  Each model is fitted with log-likelihoods enabled
    so that az.loo() / az.compare() can be used.

    Parameters
    ----------
    name          : collector name (for display)
    labels        : type-label sequence, shape (N,)
    dates         : np.datetime64 array, shape (N,), sorted ascending
    creators      : informant identifiers, shape (N,), or None
    latitudes     : float array, shape (N,), or None
    longitudes    : float array, shape (N,), or None
    n_permutations: permutations for null baseline
    coverage_threshold : burn-in threshold (same as analyze_collector)
    time_mode     : 'calendar' or 'observation'
    gp_samples, gp_tune, gp_chains : MCMC parameters (same for all models)
    null_correct_covariates : if True, subtract permutation null from each
                              covariate before z-scoring
    seed          : random seed

    Returns
    -------
    dict with:
        name         : collector name
        d_start      : burn-in cutoff
        D            : total collection days
        compare_df   : az.compare() DataFrame (loo ranking of fitted models)
        models       : dict of model_id → estimate_beta_t result dict
        model_ids    : list of model ids that were fitted
    Returns None if D < 30.
    """
    labels = np.asarray(labels)
    dates  = np.asarray(dates, dtype='datetime64[D]')
    N      = len(labels)

    days, k, n = daily_novelty_counts(labels, dates)
    D = len(days)
    if D < 30:
        print(f"  Skipping {name}: D={D} days below threshold 30")
        return None

    has_spatial   = latitudes is not None and longitudes is not None
    has_informant = creators  is not None

    print(f"  compare_models: {name}  (N={N}, D={D}, "
          f"spatial={'yes' if has_spatial else 'no'}, "
          f"informant={'yes' if has_informant else 'no'})")

    n_models = 1 + has_spatial + has_informant + (has_spatial and has_informant)
    print(f"    Will fit {n_models} model(s): "
          f"M0{'  M1' if has_spatial else ''}{'  M2' if has_informant else ''}"
          f"{'  M3' if has_spatial and has_informant else ''}")

    # --- Shared null and burn-in ---
    print(f"    [1/4] Computing permutation null ({n_permutations} permutations)...")
    mu_d_full, sigma_d_full = compute_permutation_null(
        labels, dates, n_permutations=n_permutations, seed=seed)
    d_start = find_burnin(mu_d_full, coverage_threshold)
    D_tr = D - d_start
    print(f"    Burn-in: {d_start} days ({100*d_start/D:.1f}%)  →  {D_tr} days for GP")

    k_tr      = k[d_start:]
    n_tr      = n[d_start:]
    days_tr   = days[d_start:]
    mu_d_tr   = mu_d_full[d_start:]

    # --- Covariates (full length, then sliced) ---
    s_spatial   = None
    s_informant = None

    if has_spatial:
        nc_str = ' + null correction' if null_correct_covariates else ''
        print(f"    [2/4] Computing spatial covariate (min-dist-to-prior{nc_str})...")
        lats = np.asarray(latitudes,  dtype=float)
        lons = np.asarray(longitudes, dtype=float)
        n_with_loc = (~np.isnan(lats)).sum()
        print(f"          {n_with_loc}/{N} items have location data")
        s_spatial_full = compute_daily_displacement_nearest(
            labels, dates, lats, lons,
            null_correct=null_correct_covariates,
            n_permutations=n_permutations, seed=seed)
        s_spatial = s_spatial_full[d_start:]
        print(f"          spatial covariate range: "
              f"[{s_spatial.min():.2f}, {s_spatial.max():.2f}]  "
              f"mean={s_spatial.mean():.2f}")
    else:
        print(f"    [2/4] Spatial covariate: skipped (no lat/lon)")

    if has_informant:
        nc_str = ' + null correction' if null_correct_covariates else ''
        print(f"    [3/4] Computing informant covariate (new-inf proportion{nc_str})...")
        cre = np.asarray(creators)
        n_unique_cre = len(set(cre))
        print(f"          {n_unique_cre} unique informants across {N} items")
        s_informant_full = compute_daily_informant_covariate(
            labels, dates, cre,
            null_correct=null_correct_covariates,
            n_permutations=n_permutations, seed=seed)
        s_informant = s_informant_full[d_start:]
        print(f"          informant covariate range: "
              f"[{s_informant.min():.2f}, {s_informant.max():.2f}]  "
              f"mean={s_informant.mean():.2f}")
    else:
        print(f"    [3/4] Informant covariate: skipped (no creator data)")

    shared_kwargs = dict(time_mode=time_mode, compute_log_likelihood=True,
                         n_samples=gp_samples, tune=gp_tune,
                         chains=gp_chains, seed=seed)

    models    = {}
    model_ids = []
    model_num = 0

    def _fit(mid, label, **kwargs):
        nonlocal model_num
        model_num += 1
        print(f"    [4/4 — model {model_num}/{n_models}] Fitting {mid}: {label}  "
              f"({gp_samples} draws × {gp_chains} chains, {D_tr} days)...")
        result = estimate_beta_t(k_tr, n_tr, mu_d_tr, days_tr, **kwargs,
                                 **shared_kwargs)
        div = result['trace'].sample_stats.get('diverging')
        n_div = int(div.values.sum()) if div is not None else 0
        loo = result.get('loo')
        loo_str = f"  elpd_loo={loo.elpd_loo:.1f}" if loo is not None else ""
        print(f"          done — divergences: {n_div}{loo_str}")
        return result

    # M0: base GP
    models['M0'] = _fit('M0', 'base GP')
    model_ids.append('M0')

    # M1: GP + spatial
    if has_spatial:
        models['M1'] = _fit('M1', 'GP + spatial',
                            covariates={'spatial': s_spatial})
        model_ids.append('M1')

    # M2: GP + informant
    if has_informant:
        models['M2'] = _fit('M2', 'GP + informant',
                            covariates={'informant': s_informant})
        model_ids.append('M2')

    # M3: GP + both
    if has_spatial and has_informant:
        models['M3'] = _fit('M3', 'GP + spatial + informant',
                            covariates={'spatial': s_spatial,
                                        'informant': s_informant})
        model_ids.append('M3')

    # --- LOO comparison ---
    compare_df = None
    print(f"    Computing LOO comparison across {len(model_ids)} models...")
    if len(model_ids) > 1:
        traces = {mid: models[mid]['trace'] for mid in model_ids
                  if models[mid].get('loo') is not None}
        if len(traces) > 1:
            try:
                compare_df = az.compare(traces, ic='loo')
                best = compare_df.index[0]
                print(f"    Best model: {best}  "
                      f"(elpd_loo={compare_df.loc[best, 'elpd_loo']:.1f})")
            except Exception as e:
                print(f"    az.compare failed: {e}")
        else:
            print(f"    LOO comparison skipped (fewer than 2 models with LOO)")

    return dict(name=name, d_start=d_start, D=D,
                compare_df=compare_df, models=models, model_ids=model_ids,
                s_spatial=s_spatial, s_informant=s_informant,
                days_trimmed=days_tr, mu_d_trimmed=mu_d_tr)


def print_model_comparison(comparison: dict) -> None:
    """
    Print a human-readable summary of compare_models output.

    Shows the LOO ranking table and the γ posterior (mean and 94% HDI)
    for each covariate in each fitted model.

    Parameters
    ----------
    comparison : output of compare_models
    """
    name       = comparison['name']
    model_ids  = comparison['model_ids']
    models     = comparison['models']
    compare_df = comparison['compare_df']

    print(f"\n{'='*60}")
    print(f"  Model comparison: {name}")
    print(f"  D={comparison['D']} days, burn-in={comparison['d_start']}")
    print(f"{'='*60}")

    if compare_df is not None:
        print("\nLOO ranking (higher elpd_loo = better):")
        cols = [c for c in ['elpd_loo', 'p_loo', 'elpd_diff', 'se_diff', 'warning']
                if c in compare_df.columns]
        print(compare_df[cols].to_string())
    else:
        print("  (LOO comparison not available — only one model fitted)")

    print("\nCovariate posteriors (mean, 94% HDI):")
    for mid in model_ids:
        r      = models[mid]
        gammas = r.get('gammas')
        loo    = r.get('loo')
        loo_str = f"  elpd={loo.elpd_loo:.1f}" if loo is not None else ""
        if not gammas:
            print(f"  {mid}: no covariates{loo_str}")
        else:
            for cov_name, g in gammas.items():
                lo, hi = g['hdi']
                print(f"  {mid} γ_{cov_name}: "
                      f"mean={g['mean']:+.3f}  "
                      f"94% HDI [{lo:.3f}, {hi:.3f}]{loo_str}")


def plot_model_comparison(comparison: dict,
                          best_only: bool = False, include_m0=True,
                          show: bool = True) -> plt.Figure:
    """
    Visualise compare_models output for one collector.

    Layout
    ------
    Three panels:
        Top-left  : LOO ELPD ± SE for each model (dot + error bar, ranked).
        Top-right : γ posterior HDIs (forest plot), one row per model × covariate.
        Bottom    : β_d trajectories for all models overlaid, with covariates
                    on a secondary axis (dashed lines).

    Parameters
    ----------
    comparison : output of compare_models
    best_only  : if True, draw only the best-LOO model's β_d in the bottom
                 panel instead of all fitted models
    show       : whether to call plt.show()

    Returns
    -------
    matplotlib Figure
    """
    name      = comparison['name']
    model_ids = comparison['model_ids']
    models    = comparison['models']
    d_start   = comparison['d_start']
    D         = comparison['D']

    # ── colour palette ────────────────────────────────────────────────────────
    c_m = {'M0': '#999999', 'M1': '#E69F00', 'M2': '#0072B2', 'M3': '#009E73'}
    c_spatial   = '#E69F00'
    c_informant = '#0072B2'

    fig = plt.figure(figsize=(13, 8))
    gs  = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], hspace=0.45,
                           wspace=0.35)
    ax_loo    = fig.add_subplot(gs[0, 0])
    ax_forest = fig.add_subplot(gs[0, 1])
    ax_ts     = fig.add_subplot(gs[1, :])

    # ── Left: LOO ELPD ± SE ───────────────────────────────────────────────────
    loo_vals, loo_ses, labels_, colours = [], [], [], []
    for mid in model_ids:
        loo = models[mid].get('loo')
        if loo is None:
            continue
        loo_vals.append(loo.elpd_loo)
        loo_ses.append(loo.se)
        labels_.append(mid)
        colours.append(c_m.get(mid, 'grey'))

    order  = np.argsort(loo_vals)[::-1]   # best first (highest ELPD)
    y_pos  = np.arange(len(order))
    best_elpd = max(loo_vals)

    for rank, idx in enumerate(order):
        ax_loo.errorbar(loo_vals[idx], rank,
                        xerr=loo_ses[idx],
                        fmt='o', color=colours[idx], capsize=4,
                        markersize=7, lw=1.5)
        delta = loo_vals[idx] - best_elpd
        ax_loo.annotate(f'Δ={delta:.1f}' if delta < 0 else 'best',
                        xy=(loo_vals[idx], rank - 0.1),
                        xytext=(6, 0), textcoords='offset points',
                        fontsize=8, va='center', color=colours[idx])

    ax_loo.set_yticks(y_pos)
    ax_loo.set_yticklabels([labels_[i] for i in order])
    ax_loo.set_xlabel('ELPD (LOO)')
    # ax_loo.set_title(f'{name} — model comparison')
    ax_loo.axvline(best_elpd, color='grey', lw=0.8, ls='--')
    ax_loo.invert_yaxis()
    ax_loo.spines[['right', 'top']].set_visible(False)

    # ── Right: γ forest plot ─────────────────────────────────────────────────
    rows      = []   # (label, mean, lo, hi, color)
    for mid in model_ids:
        gammas = models[mid].get('gammas')
        if not gammas:
            continue
        for cov_name, g in gammas.items():
            lo, hi = g['hdi']
            col    = c_spatial if cov_name == 'spatial' else c_informant
            rows.append((f'{mid}  γ_{cov_name}', g['mean'], lo, hi, col))

    if rows:
        r_labels, means, los, his, r_cols = zip(*rows)
        y_f = np.arange(len(rows))
        for i, (m, lo, hi, col) in enumerate(zip(means, los, his, r_cols)):
            ax_forest.plot([lo, hi], [i, i], color=col, lw=2.5, alpha=0.6)
            ax_forest.plot(m, i, 'o', color=col, markersize=7)
        ax_forest.set_yticks(y_f)
        ax_forest.set_yticklabels(r_labels, fontsize=9)
        ax_forest.axvline(0, color='black', lw=1.0, ls='--')
        ax_forest.set_xlabel('γ (posterior mean + 94% HDI)')
        ax_forest.spines[['right', 'top']].set_visible(False)
        # ax_forest.set_title('Covariate posteriors')
        ax_forest.invert_yaxis()

        # legend patches
        from matplotlib.lines import Line2D
        ax_forest.legend(handles=[
            Line2D([0], [0], color=c_spatial,   lw=2.5, label='spatial'),
            Line2D([0], [0], color=c_informant, lw=2.5, label='informant'),
        ], fontsize=8, loc='upper center', frameon=False, ncol=2, bbox_to_anchor=(0.5, 1.15))

    # ── Bottom: β_d per model + covariates over time ─────────────────────────
    if True:
        ax2 = ax_ts.twinx()
        ax_ts.axhline(0, color='grey', lw=0.8, ls='--')

        # determine which models to draw
        compare_df = comparison.get('compare_df')
        if best_only and compare_df is not None:
            draw_ids = [compare_df.index[0]]
        else:
            draw_ids = model_ids
        if include_m0 and "M0" not in draw_ids:
            draw_ids.append("M0")

        # β_d for selected models
        for mid in draw_ids:
            m     = models[mid]
            bm    = m['beta_mean']
            bh    = m['beta_hdi']
            x_tr  = np.arange(d_start, d_start + len(bm))
            col   = c_m.get(mid, 'grey')
            lw    = 2.0 if mid == 'M0' else 1.5
            ax_ts.fill_between(x_tr, bh[0], bh[1], alpha=0.10, color=col)
            ax_ts.plot(x_tr, bm, color=col, lw=lw, label=mid)

        ax_ts.set_ylabel(r'$\beta_d$')
        ax_ts.set_xlabel('Collection day')
        ax2.set_visible(False)
        ax_ts.legend(fontsize=8, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.1))
        ax_ts.spines[['right', 'top']].set_visible(False)
        # ax_ts.set_title(f'{name} — β_d across models')

    # plt.suptitle(f'{name}  (D={D}, burn-in={d_start})', fontsize=11, y=1.01)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 12. Demo with synthetic data
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    rng = np.random.default_rng(0)

    def simulate_collector(n_days, bias_schedule, universe_size=200,
                           items_per_day=(1, 8)):
        """
        Simulate daily collection data with a time-varying bias.
        Returns (labels, dates) for use with analyze_collector.

        bias_schedule : list of (end_day, beta) tuples
          beta > 0 = exploration, beta < 0 = exploitation
        """
        labels, dates = [], []
        seen      = set()
        universe  = np.arange(universe_size)
        base_date = np.datetime64('2000-01-01', 'D')
        for day in range(n_days):
            beta   = next(b for end, b in bias_schedule if day < end)
            p_exp  = expit(beta)
            n_items = rng.integers(items_per_day[0], items_per_day[1] + 1)
            for _ in range(n_items):
                if rng.random() < p_exp:
                    unseen = [x for x in universe if x not in seen]
                    item   = rng.choice(unseen) if unseen else rng.choice(universe)
                else:
                    item = rng.choice(universe)
                labels.append(item)
                dates.append(base_date + day)
                seen.add(item)
        return np.array(labels), np.array(dates, dtype='datetime64[D]')

    collections = {
        'Keuning':   simulate_collector(300, [(100, -1.0), (300,  1.5)]),
        'Wever':     simulate_collector(400, [(400, -1.2)]),
        'Jaarsma':   simulate_collector(200, [(100, -0.8), (200,  0.5)]),
        'Kooijman':  simulate_collector(80,  [(80,   0.3)]),
        'Dinnissen': simulate_collector(200, [(200,  0.0)]),
    }

    print("Running collector bias analysis...")
    results = analyze_collectors(collections, n_permutations=500,
                                 gp_samples=500, gp_tune=500, gp_chains=2)

    print("\nPlotting individual collector (Keuning)...")
    fig1 = plot_collector(results['Keuning'], show=False)
    fig1.savefig('/mnt/user-data/outputs/keuning_analysis.png',
                 dpi=150, bbox_inches='tight')

    print("Plotting all collectors...")
    fig2 = plot_all_collectors(results, show=False)
    fig2.savefig('/mnt/user-data/outputs/all_collectors.png',
                 dpi=150, bbox_inches='tight')

    print("\nRunning artifact diagnostic on Keuning...")
    labels_k, dates_k = collections['Keuning']
    fig3 = diagnose_artifact('Keuning', labels_k, dates_k,
                             n_permutations=10, gp_samples=300,
                             gp_tune=300, gp_chains=2, show=False)
    fig3.savefig('/mnt/user-data/outputs/artifact_diagnostic.png',
                 dpi=150, bbox_inches='tight')

    print("\nSummary:")
    for name, r in results.items():
        mean_beta = r['beta']['beta_mean'].mean()
        direction = 'exploration' if mean_beta > 0 else 'exploitation'
        print(f"  {name:12s}  N={r['N']:5d}  D={r['D']:4d}  "
              f"mean beta={mean_beta:+.2f}  ({direction})")
