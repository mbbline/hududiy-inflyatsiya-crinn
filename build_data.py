"""
Build the datasets used in the interval forecasting articles (CPI: regional monthly inflation).

Three data tiers (column `tier` in every output file):
  real      - values taken directly from official open sources
  anchored  - synthetic values constrained to pass through official anchor points
  extrap    - synthetic values outside the anchor range (trend extrapolation)

Sources (all open):
  * Regional monthly CPI, Jan 2024 - Oct 2026: National Statistics Committee, siat.stat.uz dataset 4690 (CC BY 4.0)
  * Annual Dec/Dec CPI 2010-2025: siat.stat.uz datasets 1289, 1290
  * National monthly CPI 2024-12 .. 2026-10: stat.uz CPI press releases, cbu.uz inflation indicators
  * Official UZS/USD anchor rates: Central Bank data as reported by kun.uz, daryo.uz, zamin.uz, FocusEconomics
  * Potato min/max prices in central dehkan markets: stat.uz min-max bulletins, kun.uz; Oct wholesale levels: EastFruit via kun.uz
"""
import json
import numpy as np
import pandas as pd

A = json.load(open("data/anchors.json"))


# --------------------------------------------------------------- exchange rate
def exchange_rate(seed=12):
    g = np.random.default_rng(seed)
    d = pd.bdate_range("2018-01-01", "2026-11-13")
    n = len(d)
    anc = {pd.Timestamp(k): np.log(v) for k, v in A["fx_official"].items()}
    akeys = sorted(anc)
    ax = np.array([d.get_indexer([k], method="nearest")[0] for k in akeys])
    ay = np.array([anc[k] for k in akeys])
    # piecewise log-linear path through anchors (flat extrapolation of last slope)
    base = np.interp(np.arange(n), ax, ay)
    pre = np.arange(n) < ax[0]
    base[pre] = ay[0] - (ay[1] - ay[0]) / (ax[1] - ax[0]) * (ax[0] - np.arange(n)[pre])
    post = np.arange(n) > ax[-1]
    base[post] = ay[-1]
    # GARCH(1,1) Student-t noise, then Brownian-bridge correction so the path hits every anchor
    omega, a, b = 4e-8, 0.08, 0.90
    h = np.empty(n); e = np.empty(n)
    h[0] = omega / (1 - a - b)
    t = np.arange(n) / 252
    shock = np.zeros(n)
    for s0, s1, amp in [(2.2, 2.35, 1.5e-6), (4.2, 4.35, 3e-6), (7.25, 7.4, 1.0e-6)]:
        shock[(t >= s0) & (t < s1)] = amp
    for i in range(n):
        if i:
            h[i] = omega + a * e[i - 1] ** 2 + b * h[i - 1] + shock[i]
        e[i] = np.sqrt(h[i]) * g.standard_t(5) / np.sqrt(5 / 3)
    noise = np.cumsum(e)
    corr = np.interp(np.arange(n), ax, noise[ax])
    corr[pre] = noise[ax[0]]
    corr[post] = noise[ax[-1]]
    rate = np.exp(base + noise - corr)
    df = pd.DataFrame({"date": d, "rate": rate})
    w = df.set_index("date").resample("W-FRI").agg(L=("rate", "min"), U=("rate", "max"), close=("rate", "last"))
    w = w.dropna().reset_index()
    first, last = d[ax[0]], d[ax[-1]]
    w["tier"] = np.where((w.date < first) | (w.date > last), "extrap", "anchored")
    return w


# --------------------------------------------------------------- inflation
def inflation(seed=11):
    g = np.random.default_rng(seed)
    real = pd.read_csv("data/cpi_regions_2024_2026.csv").set_index("region") - 100.0
    real_months = pd.to_datetime(real.columns)
    nat_real = real.mean(axis=0).values               # unweighted regional mean ~ national (checked vs official)
    # seasonal profile from the real months (deviation of each calendar month from the mean)
    s = pd.Series(nat_real, index=real_months.month).groupby(level=0).mean()
    s = s - s.mean()
    # dispersion model calibrated on real data: width = a + c*|nat - median|
    width_real = (real.max(axis=0) - real.min(axis=0)).values
    X = np.column_stack([np.ones(len(nat_real)), np.abs(nat_real - np.median(nat_real))])
    a_, c_ = np.linalg.lstsq(X, width_real, rcond=None)[0]
    reg_sd_share = real.sub(real.mean(axis=0), axis=1).std(axis=1).values   # relative regional volatility
    reg_sd_share = reg_sd_share / reg_sd_share.mean()
    # synthetic national 2010-01..2023-12
    d = pd.date_range("2010-01-01", "2023-12-01", freq="MS")
    n = len(d)
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.4 * ar[i - 1] + g.normal(0, 0.18)
    shocks = np.zeros(n)
    for when, amp in [("2017-10-01", 2.2), ("2019-01-01", 1.0), ("2023-05-01", 0.6), ("2023-10-01", 1.2)]:
        k = d.get_loc(pd.Timestamp(when))
        shocks[k:k + 3] += amp * np.array([1.0, 0.4, 0.15])
    nat = np.array([s[m] for m in d.month]) + ar + shocks
    # shift each calendar year so that the Dec/Dec cumulative equals the official annual figure
    for y in range(2010, 2024):
        idx = np.where(d.year == y)[0]
        target = A["cpi_dec_dec"][str(y)]
        lo, hi = -5.0, 5.0
        for _ in range(60):
            mid = (lo + hi) / 2
            cum = (np.prod(1 + (nat[idx] + mid) / 100) - 1) * 100
            lo, hi = (mid, hi) if cum < target else (lo, mid)
        nat[idx] += (lo + hi) / 2
    R = real.shape[0]
    sens = g.normal(1.0, 0.08, R)
    width_t = a_ + c_ * np.abs(nat - np.median(nat_real))
    z = g.normal(0, 1, (n, R)) * reg_sd_share[None, :]
    z = z - z.mean(1, keepdims=True)
    rng = z.max(1) - z.min(1)
    regions = nat[:, None] * sens[None, :] + z / rng[:, None] * width_t[:, None]
    regions = regions - (regions.mean(1) - nat)[:, None]
    syn = pd.DataFrame({"date": d, "L": regions.min(1), "U": regions.max(1), "national": nat, "tier": "anchored"})
    rl = pd.DataFrame({"date": real_months, "L": real.min(axis=0).values, "U": real.max(axis=0).values,
                       "national": nat_real, "tier": "real"})
    out = pd.concat([syn, rl], ignore_index=True)
    out.attrs["calib"] = {"a": float(a_), "c": float(c_)}
    return out


# --------------------------------------------------------------- potato prices
def potato(seed=23):
    g = np.random.default_rng(seed)
    d = pd.date_range("2018-01-05", "2026-11-13", freq="W-FRI")
    n = len(d)
    R = 14
    # cross-market anchors: level = geometric mean of min and max, log-spread = log(max/min)
    mm = {pd.Timestamp(k): v for k, v in A["potato_minmax"].items()}
    lvl_anchor = {k: np.log(np.sqrt(v[0] * v[1])) for k, v in mm.items()}
    spr_anchor = {k: np.log(v[1] / v[0]) for k, v in mm.items()}
    # October average wholesale levels as additional level anchors (scaled to the min-max centre)
    ratio = np.mean([np.exp(lvl_anchor[k]) for k in lvl_anchor]) / np.mean(list(A["potato_avg_wholesale_oct"].values()))
    for y, v in A["potato_avg_wholesale_oct"].items():
        lvl_anchor[pd.Timestamp(f"{y}-10-15")] = np.log(v * ratio)
    ks = sorted(lvl_anchor)
    ix = np.array([d.get_indexer([k], method="nearest")[0] for k in ks])
    lv = np.array([lvl_anchor[k] for k in ks])
    doy = d.dayofyear.values / 365.25
    # potato seasonality: dear in late spring before the new harvest, cheap Sep-Nov
    seas = 0.22 * np.sin(2 * np.pi * (doy - 0.12)) + 0.06 * np.sin(4 * np.pi * (doy - 0.05))
    # deseasonalised anchor levels -> trend through anchors; extrapolate with 10 %/yr outside
    trend_pts = lv - seas[ix]
    trend = np.interp(np.arange(n), ix, trend_pts)
    slope = np.log(1.10) / 52.18
    trend[: ix[0]] = trend_pts[0] - slope * (ix[0] - np.arange(ix[0]))
    trend[ix[-1]:] = trend_pts[-1] + slope * (np.arange(ix[-1], n) - ix[-1])
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.85 * ar[i - 1] + g.normal(0, 0.025)
    # bridge the AR noise to zero at anchors so anchors are reproduced
    arc = np.interp(np.arange(n), ix, ar[ix]); arc[: ix[0]] = ar[ix[0]]; arc[ix[-1]:] = ar[ix[-1]]
    level = trend + seas + ar - arc
    # 2026 shock consistent with the +18.9 % y/y potato price in April 2026 (stat.uz)
    level += np.where(d.year == 2026, 0.12 * np.exp(-((doy - 0.3) / 0.15) ** 2), 0.0)
    # spread: anchor mean, higher in lean season
    spread_mean = np.mean(list(spr_anchor.values()))
    spread = spread_mean * (1 + 0.6 * (seas - seas.mean()) / (seas.max() - seas.min())) * np.exp(g.normal(0, 0.08, n))
    prem = np.sort(g.normal(0, 1, R))
    z = prem[None, :] * 0.7 + g.normal(0, 0.7, (n, R))
    z = (z - z.min(1, keepdims=True)) / (z.max(1, keepdims=True) - z.min(1, keepdims=True)) - 0.5
    logp = level[:, None] + spread[:, None] * z
    p = np.exp(logp)
    first, last = d[ix.min()], d[ix.max()]
    tier = np.where((d < first) | (d > last), "extrap", "anchored")
    return pd.DataFrame({"date": d, "L": p.min(1), "U": p.max(1), "mean": p.mean(1), "tier": tier})


if __name__ == "__main__":
    fx = exchange_rate(); cpi = inflation(); pot = potato()
    fx.to_csv("data/fx_weekly.csv", index=False)
    cpi.to_csv("data/cpi_monthly.csv", index=False)
    pot.to_csv("data/potato_weekly.csv", index=False)
    print("FX", len(fx), fx.tier.value_counts().to_dict())
    print(fx.set_index("date").close.resample("YE").last().round(0).to_dict())
    print("CPI", len(cpi), cpi.tier.value_counts().to_dict(), cpi.attrs["calib"])
    c = cpi.set_index("date")
    print(" mean width synthetic", round((c.U - c.L)[c.tier == "anchored"].mean(), 2), "real", round((c.U - c.L)[c.tier == "real"].mean(), 2))
    print(" annual check", {y: round((np.prod(1 + c.national[c.index.year == y] / 100) - 1) * 100, 1) for y in [2015, 2017, 2019, 2022, 2023, 2024, 2025]})
    print("POT", len(pot), pot.tier.value_counts().to_dict())
    pp = pot.set_index("date")
    for k, v in A["potato_minmax"].items():
        r = pp.iloc[pp.index.get_indexer([pd.Timestamp(k)], method="nearest")[0]]
        print("  ", k, "anchor", v, "synthetic", int(r.L), int(r.U))
