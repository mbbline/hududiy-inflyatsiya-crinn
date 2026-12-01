"""
Center-Radius Interval Neural Network (CR-INN) and benchmark models for
interval-valued time-series forecasting.

Interval y_t = [L_t, U_t] is represented as (c_t, r_t) = ((L+U)/2, (U-L)/2).
All models forecast the next interval in RELATIVE form with respect to the
previous center: c~ = c_t / c_{t-1} - 1, r~ = r_t / c_{t-1}.

Authors: B.B. Mo'minov (TSUE), N.H. Begmatova (Karshi State University).
Dependencies: numpy, scikit-learn (for iMLP benchmark).
"""
import numpy as np
from sklearn.neural_network import MLPRegressor


# ----------------------------------------------------------------- utilities
def to_cr(L, U):
    return (L + U) / 2.0, (U - L) / 2.0


def relative(L, U):
    """relative center change and relative radius w.r.t previous center"""
    c, r = to_cr(L, U)
    rc = c[1:] / c[:-1] - 1.0
    rr = r[1:] / c[:-1]
    return rc, rr, c


def lag_matrix(x, p):
    n = len(x)
    return np.column_stack([x[p - k - 1:n - k - 1] for k in range(p)])


def build_xy(rc, rr, p, exog=None):
    """features: p lags of (rc, rr) as interval inputs (center, radius)."""
    Xc = lag_matrix(rc, p)
    Xr = lag_matrix(rr, p)
    yc = rc[p:]
    yr = rr[p:]
    if exog is not None:  # point-valued exogenous regressors (radius 0)
        E = exog[p:]
        Xc = np.column_stack([Xc, E])
        Xr = np.column_stack([Xr, np.zeros_like(E)])
    return Xc, Xr, yc, yr


# ------------------------------------------------------------------- CR-INN
class CRINN:
    """One-hidden-layer center-radius interval network.

    hidden : c_h = Xc W1 + b1 ,  r_h = Xr |W1|           (exact for linear map)
             [lo, hi] = tanh([c_h - r_h, c_h + r_h])      (exact, monotone)
    output : c_o = h_c w2 + b2
             r_o = h_r |w2| + softplus(h_c v + beta)      (epistemic radius)
    loss   : mean (c_o - c)^2 + (r_o - r)^2 + lam ||W||^2
    The output radius is non-negative by construction, so L <= U always.
    """

    def __init__(self, n_hidden=12, lam=1e-4, lr=3e-3, epochs=3000,
                 seed=0, patience=300):
        self.H, self.lam, self.lr, self.epochs = n_hidden, lam, lr, epochs
        self.seed, self.patience = seed, patience

    def _init(self, d):
        g = np.random.default_rng(self.seed)
        s = 1.0 / np.sqrt(d)
        self.p = {
            "W1": g.normal(0, s, (d, self.H)), "b1": np.zeros(self.H),
            "w2": g.normal(0, 1 / np.sqrt(self.H), self.H), "b2": 0.0,
            "v": np.zeros(self.H), "beta": -3.0,
        }

    def _forward(self, Xc, Xr, p=None):
        p = p or self.p
        ch = Xc @ p["W1"] + p["b1"]
        rh = Xr @ np.abs(p["W1"])
        lo, hi = np.tanh(ch - rh), np.tanh(ch + rh)
        hc, hr = (lo + hi) / 2, (hi - lo) / 2
        co = hc @ p["w2"] + p["b2"]
        z = hc @ p["v"] + p["beta"]
        sp = np.logaddexp(0, z)
        ro = hr @ np.abs(p["w2"]) + sp
        return co, ro, (ch, rh, lo, hi, hc, hr, z)

    def _grads(self, Xc, Xr, yc, yr):
        p = self.p
        n = len(yc)
        co, ro, (ch, rh, lo, hi, hc, hr, z) = self._forward(Xc, Xr)
        dco = 2 * (co - yc) / n
        dro = 2 * (ro - yr) / n
        g = {}
        g["w2"] = hc.T @ dco + (hr.T @ dro) * np.sign(p["w2"]) + 2 * self.lam * p["w2"]
        g["b2"] = dco.sum()
        dz = dro / (1 + np.exp(-z))
        g["v"] = hc.T @ dz
        g["beta"] = dz.sum()
        dhc = np.outer(dco, p["w2"]) + np.outer(dz, p["v"])
        dhr = np.outer(dro, np.abs(p["w2"]))
        dlo = dhc / 2 - dhr / 2
        dhi = dhc / 2 + dhr / 2
        a = dlo * (1 - lo ** 2)
        b = dhi * (1 - hi ** 2)
        dch, drh = a + b, b - a
        g["W1"] = Xc.T @ dch + (Xr.T @ drh) * np.sign(p["W1"]) + 2 * self.lam * p["W1"]
        g["b1"] = dch.sum(0)
        loss = np.mean((co - yc) ** 2 + (ro - yr) ** 2)
        return loss, g

    def fit(self, Xc, Xr, yc, yr, Xc_val=None, Xr_val=None, yc_val=None, yr_val=None):
        # standardize inputs; scale targets
        self.mu = Xc.mean(0)
        self.sd = Xc.std(0) + 1e-12
        self.ys = np.std(yc) + np.mean(yr) + 1e-12
        f = lambda A, B: ((A - self.mu) / self.sd, B / self.sd)
        Xc_, Xr_ = f(Xc, Xr)
        yc_, yr_ = yc / self.ys, yr / self.ys
        self._init(Xc.shape[1])
        m = {k: np.zeros_like(v, dtype=float) for k, v in self.p.items()}
        s = {k: np.zeros_like(v, dtype=float) for k, v in self.p.items()}
        best, best_p, wait = np.inf, None, 0
        use_val = Xc_val is not None
        if use_val:
            Xcv, Xrv = f(Xc_val, Xr_val)
        for t in range(1, self.epochs + 1):
            loss, g = self._grads(Xc_, Xr_, yc_, yr_)
            for k in self.p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
                mh, sh = m[k] / (1 - 0.9 ** t), s[k] / (1 - 0.999 ** t)
                self.p[k] = self.p[k] - self.lr * mh / (np.sqrt(sh) + 1e-8)
            if use_val:
                co, ro, _ = self._forward(Xcv, Xrv)
                vl = np.mean((co - yc_val / self.ys) ** 2 + (ro - yr_val / self.ys) ** 2)
                if vl < best - 1e-7:
                    best, wait = vl, 0
                    best_p = {k: np.copy(v) for k, v in self.p.items()}
                else:
                    wait += 1
                    if wait > self.patience:
                        break
        if best_p is not None:
            self.p = best_p
        return self

    def predict(self, Xc, Xr):
        Xc_, Xr_ = (Xc - self.mu) / self.sd, Xr / self.sd
        co, ro, _ = self._forward(Xc_, Xr_)
        return co * self.ys, ro * self.ys


# --------------------------------------------------------------- benchmarks
def naive_rw(Xc, Xr):
    """random-walk interval: next relative interval = last one (center 0)."""
    return np.zeros(len(Xc)), Xr[:, 0]


class CRMAR:
    """Center-and-range linear autoregression (Neto & de Carvalho, 2008)."""

    def fit(self, Xc, Xr, yc, yr):
        A = np.column_stack([np.ones(len(Xc)), Xc, Xr])
        self.bc = np.linalg.lstsq(A, yc, rcond=None)[0]
        self.br = np.linalg.lstsq(A, yr, rcond=None)[0]
        return self

    def predict(self, Xc, Xr):
        A = np.column_stack([np.ones(len(Xc)), Xc, Xr])
        return A @ self.bc, np.maximum(A @ self.br, 0)


class HoltInterval:
    """Holt exponential smoothing applied to lower and upper relative bounds
    (Maia & de Carvalho, 2011, simplified: separate smoothing of bounds)."""

    def __init__(self, alpha=0.3, beta=0.05):
        self.a, self.b = alpha, beta

    def run(self, lo, up):
        def holt(x):
            lvl, tr = x[0], 0.0
            out = np.empty_like(x)
            for t in range(len(x)):
                out[t] = lvl + tr  # forecast for t made at t-1
                new = self.a * x[t] + (1 - self.a) * (lvl + tr)
                tr = self.b * (new - lvl) + (1 - self.b) * tr
                lvl = new
            return out
        fl, fu = holt(lo), holt(up)
        fl, fu = np.minimum(fl, fu), np.maximum(fl, fu)
        return (fl + fu) / 2, (fu - fl) / 2

    def tune(self, lo, up, n_fit):
        best = (np.inf, None)
        for a in [0.1, 0.2, 0.3, 0.5, 0.7]:
            for b in [0.0, 0.05, 0.1]:
                self.a, self.b = a, b
                c, r = self.run(lo, up)
                cc, rr = (lo + up) / 2, (up - lo) / 2
                e = np.mean((c[1:n_fit] - cc[1:n_fit]) ** 2 + (r[1:n_fit] - rr[1:n_fit]) ** 2)
                if e < best[0]:
                    best = (e, (a, b))
        self.a, self.b = best[1]
        return self


class IMLP:
    """iMLP (Roque et al., 2007): ordinary MLP on lower and upper bounds."""

    def __init__(self, n_hidden=12, seed=0):
        self.m = MLPRegressor(hidden_layer_sizes=(n_hidden,), activation="tanh",
                              alpha=1e-4, max_iter=4000, early_stopping=True,
                              validation_fraction=0.15, random_state=seed)

    def fit(self, Xc, Xr, yc, yr):
        X = np.column_stack([Xc - Xr, Xc + Xr])
        Y = np.column_stack([yc - yr, yc + yr])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        self.ys = Y.std() + 1e-12
        self.m.fit((X - self.mu) / self.sd, Y / self.ys)
        return self

    def predict(self, Xc, Xr):
        X = np.column_stack([Xc - Xr, Xc + Xr])
        Y = self.m.predict((X - self.mu) / self.sd) * self.ys
        lo, up = Y[:, 0], Y[:, 1]
        crossing = np.mean(lo > up)
        lo2, up2 = np.minimum(lo, up), np.maximum(lo, up)
        self.crossing_rate = crossing
        return (lo2 + up2) / 2, (up2 - lo2) / 2


# ------------------------------------------------------------- conformal
def conformal_q(Lhat, Uhat, y, alpha=0.1):
    """split-conformal inflation for point coverage: s = max(L-y, y-U)."""
    s = np.maximum(Lhat - y, y - Uhat)
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(max(k, 1), n)
    return np.sort(s)[k - 1]


# --------------------------------------------------------------- metrics
def interval_metrics(L, U, Lh, Uh, y=None, alpha=0.1):
    out = {}
    out["RMSE_L"] = np.sqrt(np.mean((L - Lh) ** 2))
    out["RMSE_U"] = np.sqrt(np.mean((U - Uh) ** 2))
    out["Hausdorff"] = np.mean(np.maximum(np.abs(L - Lh), np.abs(U - Uh)))
    inter = np.maximum(0, np.minimum(U, Uh) - np.maximum(L, Lh))
    union = np.maximum(U, Uh) - np.minimum(L, Lh)
    out["AR"] = np.mean(np.where(union > 0, inter / union, 1.0))
    if y is not None:
        inside = (y >= Lh) & (y <= Uh)
        out["PICP"] = inside.mean()
        out["MPIW"] = np.mean(Uh - Lh)
        w = Uh - Lh + (2 / alpha) * (np.maximum(Lh - y, 0) + np.maximum(y - Uh, 0))
        out["Winkler"] = w.mean()
    return out


def dm_test(e1, e2, h=1):
    """Diebold-Mariano test on loss series e1, e2 (positive = model 2 better)."""
    from scipy import stats
    d = e1 - e2
    n = len(d)
    dbar = d.mean()
    gamma0 = np.var(d, ddof=0)
    var = gamma0
    for k in range(1, h):
        var += 2 * np.cov(d[k:], d[:-k])[0, 1]
    stat = dbar / np.sqrt(var / n)
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return stat, p


def adaptive_conformal(Lh, Uh, y, start, calib_idx, alpha=0.1, gamma=0.02, window=78):
    """Rolling-window adaptive conformal inference (after Gibbs & Candes, 2021).
    For each t >= start the inflation q_t uses only scores observed before t:
    the calibration block plus realized test scores, last `window` values.
    The working miscoverage level alpha_t is updated online:
        alpha_{t+1} = alpha_t + gamma * (alpha - err_t)."""
    s_all = np.maximum(Lh - y, y - Uh)
    pool = list(s_all[calib_idx])
    a_t = alpha
    L2, U2 = Lh.copy(), Uh.copy()
    for t in range(start, len(y)):
        S = np.array(pool[-window:])
        lev = np.clip(1 - a_t, 0.0, 1.0)
        k = int(np.ceil((len(S) + 1) * lev))
        q = np.inf if k > len(S) else np.sort(S)[max(k, 1) - 1]
        if not np.isfinite(q):
            q = S.max()
        L2[t], U2[t] = Lh[t] - q, Uh[t] + q
        err = float(not (L2[t] <= y[t] <= U2[t]))
        a_t = a_t + gamma * (alpha - err)
        pool.append(s_all[t])
    return L2, U2
