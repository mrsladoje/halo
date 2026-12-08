"""Fit the keeper prior of the answer key: where the defending goalkeeper stands, given where the ball is.

The answer key draws the hidden state of every listed player inside his stated uncertainty radius (PRD §6.2). For
the opposing goalkeeper a uniform draw on the disc is not realistic: keepers stand close to the line between the
ball and the goal centre, and the shot ``P`` falls steeply as he moves off it, so the uniform disc inflates the
shot ``P``. ``decision.scene_from_noise`` therefore draws him from this prior restricted to the stated disc (the
posterior of a uniform perception error), and reads only shown data: the passer's position (the ball) and the shown
keeper position and radius.

Coordinates (``keeper_coords``): with ``G`` the goal centre ``(105, 34)``, ``D = |ball - G|`` and ``u`` the unit
vector from ``G`` to the ball, ``along = (keeper - G) . u`` (how far out he stands towards the ball) and ``lat = s
cross(u, keeper - G)`` (his offset from the ball-goal line), where ``s = +1`` when the ball is at ``y >= 34`` and
``-1`` otherwise, so the model is the same in the mirrored frame. These axes are orthogonal for every ball position
(the distance from the goal line is not: it degenerates with ``lat`` when the ball is on the goal line).

Model: ``(along, lat)`` is a bivariate Student t with ``nu`` degrees of freedom (chosen by likelihood from a grid;
heavier tails than a Gaussian keep a sweeping keeper possible). Its location, log scales and correlation are linear
in a smooth basis of ``D`` (piecewise linear, knots at 20, 35 and 55 m) and ``cos(angle)``, where ``angle`` is the
ball's angle off the goal's centre line. The lateral location and the correlation are multiplied by
``sin(angle)``: both change sign under the mirror, so they are 0 on the centre line and the density is continuous
as the ball crosses ``y = 34``.

Data: the decision moments of the 18 calibration matches only (``generate_dataset.moments``: every real pass and
shot and the carry frames before it), the ball at the passer, keepers the provider detected (SkillCorner
extrapolates off-camera players; IDSSE sees every player). Run: ``python -m halo_sport.fit_keeper_prior``.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from halo_sport import tracking_data as td
from halo_sport.kscev import PITCH_X

GOAL = (105.0, 34.0)
KNOTS = (20.0, 35.0, 55.0)
D_SCALE = 50.0
D_MAX = 100.0
NU_GRID = (2.5, 3.0, 4.0, 6.0, 10.0, 30.0, math.inf)
PARAMS = ("along_mean", "lat_mean", "along_log_scale", "lat_log_scale", "atanh_rho")
FITTED = Path(__file__).parent / "fitted" / "keeper_prior.json"
CODE = ("fit_keeper_prior.py", "generate_dataset.py", "gate1a_movement.py", "tracking_data.py")


def ball_geometry(ball) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(D, u, s, |sin|, |cos|)`` of ball positions ``(..., 2)``: distance to the goal centre, the unit vector from
    the goal centre to the ball (``(-1, 0)`` at the centre itself), the mirror sign and the angle's sine and cosine
    (``|cos|`` keeps balls behind the goal line on the same scale)."""
    b = np.asarray(ball, float)
    rel = b - np.asarray(GOAL)
    d = np.hypot(rel[..., 0], rel[..., 1])
    safe = np.where(d > 1e-9, d, 1.0)
    u = np.where((d > 1e-9)[..., None], rel / safe[..., None], np.array([-1.0, 0.0]))
    s = np.where(b[..., 1] >= GOAL[1], 1.0, -1.0)
    return d, u, s, np.abs(u[..., 1]), np.abs(u[..., 0])


def keeper_coords(ball, keeper) -> np.ndarray:
    """``(along, lat)`` of keeper positions given ball positions (both ``(..., 2)``)."""
    _, u, s, _, _ = ball_geometry(ball)
    k = np.asarray(keeper, float) - np.asarray(GOAL)
    along = (k * u).sum(-1)
    lat = s * (u[..., 0] * k[..., 1] - u[..., 1] * k[..., 0])
    return np.stack([along, lat], -1)


def basis(ball) -> tuple[np.ndarray, np.ndarray]:
    """The smooth basis ``(..., 7)`` of ``D`` and ``cos(angle)``, and ``sin(angle)`` (``(...)``)."""
    d, _, _, sin, cos = ball_geometry(ball)
    d = np.minimum(d, D_MAX)
    cols = [np.ones_like(d), d / D_SCALE] + [np.maximum(d - k, 0.0) / D_SCALE for k in KNOTS]
    cols += [cos, cos * d / D_SCALE]
    return np.stack(cols, -1), sin


def distribution(weights: np.ndarray, ball) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Location ``(..., 2)``, scales ``(..., 2)`` and correlation ``(...)`` of ``(along, lat)`` at ``ball``."""
    phi, sin = basis(ball)
    lin = phi @ np.asarray(weights, float).T  # (..., 5)
    loc = np.stack([lin[..., 0], sin * lin[..., 1]], -1)
    scale = np.exp(np.stack([lin[..., 2], lin[..., 3]], -1))
    rho = np.tanh(sin * lin[..., 4]) * 0.98
    return loc, scale, rho


def log_density(weights: np.ndarray, nu: float, ball, coords) -> np.ndarray:
    """Log density of ``(along, lat)`` coordinates under the prior at ``ball`` (broadcast together)."""
    loc, scale, rho = distribution(weights, ball)
    z = (np.asarray(coords, float) - loc) / scale
    one = 1.0 - rho**2
    m2 = (z[..., 0] ** 2 - 2 * rho * z[..., 0] * z[..., 1] + z[..., 1] ** 2) / one
    norm = -math.log(2 * math.pi) - np.log(scale).sum(-1) - 0.5 * np.log(one)
    if math.isinf(nu):
        return norm - 0.5 * m2
    return norm - (nu + 2) / 2 * np.log1p(m2 / nu)


def mahalanobis2(weights: np.ndarray, ball, coords) -> np.ndarray:
    loc, scale, rho = distribution(weights, ball)
    z = (np.asarray(coords, float) - loc) / scale
    return (z[..., 0] ** 2 - 2 * rho * z[..., 0] * z[..., 1] + z[..., 1] ** 2) / (1 - rho**2)


# ---------------------------------------------------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------------------------------------------------


def _bfgs(f, x0: np.ndarray, iters: int = 400, tol: float = 1e-7) -> np.ndarray:
    """Minimise ``f`` by BFGS with central-difference gradients and a backtracking line search (NumPy only)."""

    def grad(x):
        g = np.empty_like(x)
        for i in range(len(x)):
            e = np.zeros_like(x)
            e[i] = 1e-5
            g[i] = (f(x + e) - f(x - e)) / 2e-5
        return g

    x, fx, g = x0.copy(), f(x0), grad(x0)
    h = np.eye(len(x))
    for _ in range(iters):
        step = -h @ g
        if g @ step >= 0:
            h, step = np.eye(len(x)), -g
        t = 1.0
        while t > 1e-10:
            fn = f(x + t * step)
            if fn <= fx + 1e-4 * t * (g @ step):
                break
            t /= 2
        else:
            break
        xn = x + t * step
        gn = grad(xn)
        sv, yv = xn - x, gn - g
        if sv @ yv > 1e-12:
            r = 1.0 / (yv @ sv)
            eye = np.eye(len(x))
            h = (eye - r * np.outer(sv, yv)) @ h @ (eye - r * np.outer(yv, sv)) + r * np.outer(sv, sv)
        done = abs(fx - fn) < tol * max(1.0, abs(fx))
        x, fx, g = xn, fn, gn
        if done:
            break
    return x


def _start(ball: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Least-squares start: locations by OLS, log scales by OLS on log |residual| (+0.635, the mean of
    ``-log |z|`` for a standard normal), no correlation."""
    phi, sin = basis(ball)
    w = np.zeros((5, phi.shape[1]))
    w[0] = np.linalg.lstsq(phi, coords[:, 0], rcond=None)[0]
    w[1] = np.linalg.lstsq(phi * sin[:, None], coords[:, 1], rcond=None)[0]
    res = coords - np.stack([phi @ w[0], sin * (phi @ w[1])], -1)
    for k in (0, 1):
        w[2 + k] = np.linalg.lstsq(phi, np.log(np.abs(res[:, k]) + 1e-3) + 0.635, rcond=None)[0]
    return w


def fit(ball: np.ndarray, coords: np.ndarray, nu_grid=NU_GRID) -> tuple[np.ndarray, float, dict]:
    """Maximum-likelihood weights ``(5, 7)`` and ``nu`` (best on ``nu_grid``), and the mean log likelihood per
    ``nu``."""
    w0 = _start(ball, coords)
    shape = w0.shape
    best, scores = None, {}
    for nu in nu_grid:
        x = _bfgs(lambda x, nu=nu: -float(log_density(x.reshape(shape), nu, ball, coords).mean()), w0.ravel())
        ll = float(log_density(x.reshape(shape), nu, ball, coords).mean())
        scores[str(nu)] = ll
        if best is None or ll > best[2]:
            best = (x.reshape(shape), nu, ll)
    return best[0], best[1], scores


def calibration_points(matches=None) -> dict[str, np.ndarray]:
    """Ball (the passer) and detected defending-keeper positions at every decision moment of ``matches`` (default:
    the 18 calibration matches), in the frame where the passer's team attacks towards ``x = 105``."""
    from halo_sport import generate_dataset as gd  # noqa: PLC0415 (it imports decision, which imports this module)
    from halo_sport.gate1a_movement import query_at  # noqa: PLC0415 (same)

    matches = tuple(matches or td.IDSSE_MATCHES + td.SC_CALIBRATION)
    forbidden = set(td.SC_DEVELOPMENT) | set(td.SC_HELD_OUT)
    if forbidden & set(matches):
        raise ValueError(f"development or held-out matches in the keeper fit: {sorted(forbidden & set(matches))}")
    ball, keeper, match, kind = [], [], [], []
    for m in gd.moments(matches):
        q = query_at(m.match, m.frame, m.kicker, m.sign)
        is_gk = q.scene.defenders.is_gk
        gk = int(np.argmax(is_gk)) if is_gk.any() else None
        if gk is None or not q.track.detected[m.frame, q.def_cols[gk]]:
            continue
        b, k = q.scene.attackers.pos[q.scene.passer], q.scene.defenders.pos[gk]
        if np.isfinite(b).all() and np.isfinite(k).all():
            ball.append(b)
            keeper.append(k)
            match.append(m.match)
            kind.append(m.kind)
    return {"ball": np.array(ball, float), "keeper": np.array(keeper, float), "match": np.array(match),
            "kind": np.array(kind)}  # fmt: skip


CHI2_2 = {"0.50": 1.386, "0.80": 3.219, "0.95": 5.991, "0.99": 9.210}


def coverage(weights: np.ndarray, nu: float, ball: np.ndarray, coords: np.ndarray) -> dict[str, float]:
    """Share of keepers inside the prior's central ellipses (nominal 50/80/95/99%)."""
    m2 = mahalanobis2(weights, ball, coords)
    out = {}
    for p in CHI2_2:
        q = float(p)
        # The t's Mahalanobis^2 / 2 is F(2, nu): its quantile is nu ((1-q)^(-2/nu) - 1).
        cut = -2 * math.log(1 - q) if math.isinf(nu) else nu * ((1 - q) ** (-2 / nu) - 1)
        out[p] = round(float((m2 <= cut).mean()), 4)
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _revision() -> str:
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--",
                                *(f"halo_sport/{n}" for n in CODE)], cwd=root, capture_output=True, text=True,
                               check=True)  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def provenance(matches) -> dict:
    from halo_sport.generate_dataset import RELEASES  # noqa: PLC0415 (it imports decision, which imports this module)

    inputs = {}
    for m in sorted(matches):
        name = f"idsse_{m}.npz" if m in td.IDSSE_MATCHES else f"skillcorner_{m}_{PITCH_X:g}x{td.PITCH_Y:g}.npz"
        for path in (td.CACHE / name, RELEASES / f"{m}.json"):
            if path.exists():
                inputs[str(path.relative_to(td.CACHE))] = _sha256(path)
    here = Path(__file__).parent
    return {"revision": _revision(), "sha256": {"inputs": inputs, "code": {n: _sha256(here / n) for n in CODE}}}


def main() -> None:
    pts = calibration_points()
    coords = keeper_coords(pts["ball"], pts["keeper"])
    weights, nu, scores = fit(pts["ball"], coords)
    d = ball_geometry(pts["ball"])[0]
    check = {"all": coverage(weights, nu, pts["ball"], coords)}
    for lo, hi in ((0, 20), (20, 35), (35, 55), (55, 200)):
        sel = (d >= lo) & (d < hi)
        check[f"D {lo}-{hi} m (n={int(sel.sum())})"] = coverage(weights, nu, pts["ball"][sel], coords[sel])
    # Two-fold by source: fit on one provider, mean log likelihood on the other, against the pooled fit.
    two_fold = {}
    for src, sel in (("idsse", np.isin(pts["match"], td.IDSSE_MATCHES)),
                     ("skillcorner", ~np.isin(pts["match"], td.IDSSE_MATCHES))):  # fmt: skip
        w, n, _ = fit(pts["ball"][~sel], coords[~sel], nu_grid=(nu,))
        two_fold[src] = {"n": int(sel.sum()),
                         "loglik_other_fit": round(float(log_density(w, n, pts["ball"][sel], coords[sel]).mean()), 4),
                         "loglik_pooled_fit": round(float(log_density(weights, nu, pts["ball"][sel], coords[sel]).mean()),
                                                    4)}  # fmt: skip
    matches = sorted(set(pts["match"].tolist()))
    out = {
        "model": "bivariate Student t of (along, lat) given the ball; see halo_sport/fit_keeper_prior.py",
        "goal": list(GOAL),
        "knots": list(KNOTS),
        "d_scale": D_SCALE,
        "d_max": D_MAX,
        "params": list(PARAMS),
        "weights": [[round(float(v), 6) for v in row] for row in weights],
        "nu": None if math.isinf(nu) else nu,
        "mean_loglik_by_nu": {k: round(v, 5) for k, v in scores.items()},
        "points": int(len(coords)),
        "kicks": int((pts["kind"] == "kick").sum()),
        "matches": matches,
        "check": {"coverage": check, "two_fold_by_source": two_fold},
        "provenance": provenance(matches),
    }
    FITTED.write_text(json.dumps(out, indent=1) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in out.items() if k != "provenance"}, indent=1) + "\n")


if __name__ == "__main__":
    main()
