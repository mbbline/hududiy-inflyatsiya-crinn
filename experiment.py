"""Comparative experiment for one dataset: rolling-origin evaluation with
expanding-window re-estimation, adaptive conformal calibration, DM tests.
Writes out_<name>.json with metrics and chart rows."""
import json, sys
import numpy as np
import pandas as pd
from crinn import (relative, build_xy, CRINN, CRMAR, HoltInterval, IMLP,
                   naive_rw, interval_metrics, dm_test, adaptive_conformal)

ALPHA = 0.10
SEEDS = [0, 1, 2, 3, 4]


def run(name, df, point_col, mode, p, exog_fn=None, refit=13, n_test=None, n_val=None):
    L, U, y = df["L"].values, df["U"].values, df[point_col].values
    if mode == "relative":
        rc, rr, c = relative(L, U)
        yp, Lr, Ur, prev_c = y[1:], L[1:], U[1:], c[:-1]
    else:
        rc, rr = (L + U) / 2, (U - L) / 2
        yp, Lr, Ur, prev_c = y, L, U, None
    exog = exog_fn(df, mode) if exog_fn else None
    Xc, Xr, yc, yr = build_xy(rc, rr, p, exog)
    Lt, Ut, yt = Lr[p:], Ur[p:], yp[p:]
    pc = prev_c[p:] if prev_c is not None else None
    dates = df["date"].values[(1 if mode == "relative" else 0) + p:]
    n = len(yc)
    if n_test is None:
        n_tr, n_va = int(0.60 * n), int(0.15 * n)
    else:
        n_va = n_val; n_tr = n - n_test - n_va
    t0 = n_tr + n_va
    te = slice(t0, n)

    def back(cc, rr_, idx):
        if mode == "relative":
            cl = pc[idx] * (1 + cc); rl = rr_ * pc[idx]
        else:
            cl, rl = cc, rr_
        return cl - rl, cl + rl

    tr, va = slice(0, n_tr), slice(n_tr, t0)
    best = (np.inf, None)
    for Hh in [4, 8, 12, 16]:
        for lam in [1e-4, 1e-3, 1e-2, 3e-2]:
            net = CRINN(n_hidden=Hh, lam=lam, seed=0).fit(Xc[tr], Xr[tr], yc[tr], yr[tr],
                                                         Xc[va], Xr[va], yc[va], yr[va])
            a, b = back(*net.predict(Xc[va], Xr[va]), np.arange(n_tr, t0))
            v = np.mean(np.maximum(np.abs(Lt[va] - a), np.abs(Ut[va] - b)))
            if v < best[0]:
                best = (v, (Hh, lam))
    H, LAM = best[1]

    origins = list(range(n_tr, n, refit))
    F = {"CRM-AR": [np.full(n, np.nan), np.full(n, np.nan)]}
    FS = {k: [[np.full(n, np.nan), np.full(n, np.nan)] for _ in SEEDS] for k in ["iMLP", "CR-INN"]}
    cross = []
    for o in origins:
        blk = np.arange(o, min(o + refit, n))
        m = CRMAR().fit(Xc[:o], Xr[:o], yc[:o], yr[:o])
        a, b = back(*m.predict(Xc[blk], Xr[blk]), blk)
        F["CRM-AR"][0][blk], F["CRM-AR"][1][blk] = a, b
        nv = max(int(0.15 * o), 10)
        for j, s in enumerate(SEEDS):
            im = IMLP(H, s).fit(Xc[:o], Xr[:o], yc[:o], yr[:o])
            a, b = back(*im.predict(Xc[blk], Xr[blk]), blk); cross.append(im.crossing_rate)
            FS["iMLP"][j][0][blk], FS["iMLP"][j][1][blk] = a, b
            net = CRINN(n_hidden=H, lam=LAM, seed=s).fit(
                Xc[:o - nv], Xr[:o - nv], yc[:o - nv], yr[:o - nv],
                Xc[o - nv:o], Xr[o - nv:o], yc[o - nv:o], yr[o - nv:o])
            a, b = back(*net.predict(Xc[blk], Xr[blk]), blk)
            FS["CR-INN"][j][0][blk], FS["CR-INN"][j][1][blk] = a, b
    for k in ["iMLP", "CR-INN"]:
        F[k] = [np.mean([FS[k][j][0] for j in range(len(SEEDS))], 0),
                np.mean([FS[k][j][1] for j in range(len(SEEDS))], 0)]

    cc, rr_ = naive_rw(Xc, Xr)
    F["Random walk"] = list(back(cc, rr_, np.arange(n)))
    lo_s, up_s = rc - rr, rc + rr
    hm = HoltInterval().tune(lo_s, up_s, n_tr + p)
    hc_, hr_ = hm.run(lo_s, up_s)
    F["Holt-I"] = list(back(hc_[p:], hr_[p:], np.arange(n)))

    # CR-INN-C: centre = w*CR-INN + (1-w)*random walk, radius from CR-INN; w chosen on validation block only
    cI = (F["CR-INN"][0] + F["CR-INN"][1]) / 2; rI = (F["CR-INN"][1] - F["CR-INN"][0]) / 2
    cR = (F["Random walk"][0] + F["Random walk"][1]) / 2
    best_w = (np.inf, 1.0)
    for wgt in np.linspace(0, 1, 11):
        cc_ = wgt * cI + (1 - wgt) * cR
        v = np.mean(np.maximum(np.abs(Lt[va] - (cc_ - rI)[va]), np.abs(Ut[va] - (cc_ + rI)[va])))
        if v < best_w[0]:
            best_w = (v, wgt)
    W_COMB = best_w[1]
    cc_ = W_COMB * cI + (1 - W_COMB) * cR
    F["CR-INN-C"] = [cc_ - rI, cc_ + rI]
    calib = np.arange(n_tr, t0)
    for k in ["Random walk", "CRM-AR", "CR-INN", "CR-INN-C"]:
        a, b = adaptive_conformal(F[k][0], F[k][1], yt, t0, calib, ALPHA)
        F[k + " + ACP"] = [a, b]
    res, sd = {}, {}
    order = ["Random walk", "Random walk + ACP", "CRM-AR", "CRM-AR + ACP", "Holt-I",
             "iMLP", "CR-INN", "CR-INN + ACP", "CR-INN-C", "CR-INN-C + ACP"]
    for k in order:
        res[k] = interval_metrics(Lt[te], Ut[te], F[k][0][te], F[k][1][te], yt[te], ALPHA)
    for k in ["iMLP", "CR-INN"]:
        ms = [interval_metrics(Lt[te], Ut[te], FS[k][j][0][te], FS[k][j][1][te], yt[te], ALPHA)
              for j in range(len(SEEDS))]
        sd[k] = {mm: float(np.std([d[mm] for d in ms])) for mm in ms[0]}

    def hloss(k):
        a, b = F[k]
        return np.maximum(np.abs(Lt[te] - a[te]), np.abs(Ut[te] - b[te]))

    def wloss(k):
        a, b = F[k][0][te], F[k][1][te]
        return b - a + (2 / ALPHA) * (np.maximum(a - yt[te], 0) + np.maximum(yt[te] - b, 0))
    dm = {}
    for k in ["Random walk", "CRM-AR", "Holt-I", "iMLP"]:
        st, pv = dm_test(hloss(k), hloss("CR-INN-C"))
        dm[k] = {"DM": float(st), "p": float(pv)}
    st, pv = dm_test(hloss("CR-INN"), hloss("CR-INN-C")); dm["CR-INN"] = {"DM": float(st), "p": float(pv)}
    dmw = {}
    for k in ["Random walk + ACP", "CRM-AR + ACP", "Holt-I", "iMLP", "CR-INN + ACP", "CR-INN-C"]:
        st, pv = dm_test(wloss(k), wloss("CR-INN-C + ACP"))
        dmw[k] = {"DM": float(st), "p": float(pv)}
    out = {
        "name": name, "n_obs": int(len(df)), "n_train": n_tr, "n_val": n_va,
        "n_test": int(n - t0), "test_start": str(pd.Timestamp(dates[t0]).date()),
        "test_end": str(pd.Timestamp(dates[-1]).date()), "refit_every": refit,
        "imlp_crossing_rate": float(np.mean(cross)), "selected_H": int(H), "selected_lambda": float(LAM), "w_comb": float(W_COMB),
        "metrics": {k: {mm: float(v) for mm, v in d.items()} for k, d in res.items()},
        "sd": sd, "dm_hausdorff_vs_crinn": dm, "dm_winkler_vs_crinn_acp": dmw,
    }
    rows = []
    for i in range(t0, n):
        rows.append({"date": str(pd.Timestamp(dates[i]).date()),
                     "L": float(Lt[i]), "U": float(Ut[i]), "y": float(yt[i]),
                     **{f"{k}|L": float(F[k][0][i]) for k in order},
                     **{f"{k}|U": float(F[k][1][i]) for k in order}})
    out["test_rows"] = rows
    full = df.copy(); full["date"] = full["date"].dt.strftime("%Y-%m-%d")
    out["data_rows"] = full.to_dict("records")
    return out


def seasonal_monthly(df, mode):
    m = df["date"].dt.month.values
    E = np.column_stack([np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)])
    return E if mode == "absolute" else E[1:]


def seasonal_weekly(df, mode):
    w = df["date"].dt.isocalendar().week.values.astype(float)
    E = np.column_stack([np.sin(2 * np.pi * w / 52.18), np.cos(2 * np.pi * w / 52.18),
                         np.sin(4 * np.pi * w / 52.18), np.cos(4 * np.pi * w / 52.18)])
    return E[1:] if mode == "relative" else E


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "fx":
        df = pd.read_csv("data/fx_weekly.csv", parse_dates=["date"])
        out = run("UZS/USD weekly", df, "close", "relative", p=4, refit=13)
    elif which == "cpi":
        df = pd.read_csv("data/cpi_monthly.csv", parse_dates=["date"])
        out = run("CPI m/m regional", df, "national", "absolute", p=3, exog_fn=seasonal_monthly,
                  refit=3, n_test=16, n_val=12)
    else:
        df = pd.read_csv("data/potato_weekly.csv", parse_dates=["date"])
        out = run("Potato weekly", df, "mean", "relative", p=4, exog_fn=seasonal_weekly, refit=13)
    json.dump(out, open(f"out_{which}.json", "w"), indent=1, default=float)
    d = out
    print(d['name'], 'H=', d['selected_H'], 'lam=', d['selected_lambda'], 'w=', d['w_comb'], d['test_start'], d['test_end'],
          d['n_train'], d['n_val'], d['n_test'])
    for k, v in d['metrics'].items():
        print(f"  {k:18s} RL={v['RMSE_L']:.3f} RU={v['RMSE_U']:.3f} H={v['Hausdorff']:.3f} AR={v['AR']:.3f} "
              f"PICP={v['PICP']:.3f} MPIW={v['MPIW']:.3f} W={v['Winkler']:.3f}")
    print('  DM-H vs CR-INN-C', {k: (round(x['DM'], 2), round(x['p'], 3)) for k, x in d['dm_hausdorff_vs_crinn'].items()})
    print('  DM-W vs CR-INN-C+ACP', {k: (round(x['DM'], 2), round(x['p'], 3)) for k, x in d['dm_winkler_vs_crinn_acp'].items()})
