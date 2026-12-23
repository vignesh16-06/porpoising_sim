"""Heave model of a ground-effect car.

State per car: ride height h [m], heave velocity v [m/s], floor downforce D [N],
stall flag. Equation of motion (h measured at the floor, positive up):

    m v' = k (h_free - h) - c v - m g - D + F_plank(h, v)
    tau D' = D_qs(h, stalled) - D          (flow takes ~L/V to respond)
    D_qs = q * ClA(h),  q = 0.5 rho V^2

ClA(h) rises steeply as the floor gets closer to the ground (attached flow).
Below h_stall the flow under the floor separates and ClA drops by `drop`;
it only re-attaches once the car rises back above h_reattach (hysteresis).
Below h = 0 the plank is on the ground (very stiff contact).

All runs are vectorised: pass arrays of parameters and every car is simulated
in one time loop.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np

RHO, G = 1.20, 9.81


@dataclass(frozen=True)
class Floor:
    name: str
    A: float           # m^2, ClA far from ground
    B: float           # m^2, extra ClA from ground effect at h = 0
    lam: float         # m, decay height of ground effect
    h_stall: float     # m, flow separates below this
    h_reattach: float  # m, flow re-attaches above this
    drop: float        # fraction of ClA lost when stalled

    @property
    def cla_stalled(self):
        """Separated flow: ground effect is lost, so ClA stops growing as h falls."""
        return (self.A + self.B * np.exp(-self.h_stall / self.lam)) * (1 - self.drop)

    def cla(self, h, stalled):
        h = np.maximum(h, 0.0)
        att = self.A + self.B * np.exp(-h / self.lam)
        return np.where(stalled, self.cla_stalled, att)

    def dcla_dh(self, h):
        """Slope of the attached curve (negative: lower = more downforce)."""
        return -self.B / self.lam * np.exp(-np.maximum(h, 0) / self.lam)


@dataclass(frozen=True)
class Setup:
    name: str
    floor: Floor
    k: float = 350e3        # N/m, heave stiffness (suspension + tyre)
    c: float = 6.0e3        # N s/m, heave damping
    h_static: float = 0.045 # m, ride height at rest (no aero)
    m: float = 800.0        # kg, car + driver
    floor_len: float = 3.6  # m, used for flow lag tau = L / V

    @property
    def h_free(self):
        return self.h_static + self.m * G / self.k

    def with_(self, **kw):
        return replace(self, **kw)


FLOOR_2022 = Floor("2022 floor", A=1.6, B=4.5, lam=0.020, h_stall=0.008,
                   h_reattach=0.015, drop=0.50)
# 2023 rules (floor edges +15 mm, diffuser throat +10 mm, after TD39/22): less ride-height
# sensitivity, later and softer stall. Representative, not team data.
FLOOR_2023 = Floor("2023 floor-edge rule", A=1.6, B=2.8, lam=0.035, h_stall=0.005,
                   h_reattach=0.010, drop=0.30)


# Road: sum of sines, wavelengths 1.5-25 m, ~2 mm RMS (smooth circuit tarmac + seams)
_rng = np.random.default_rng(3)
ROAD_WL = np.geomspace(1.5, 25.0, 12)
ROAD_AMP = 0.0012 * (ROAD_WL / 25.0) ** 0.5
ROAD_PH = _rng.uniform(0, 2 * np.pi, ROAD_WL.size)


def simulate(setups: list[Setup], speed_kph, t_end=4.0, dt=2.5e-4, t_settle=1.5,
             record=False, road=False):
    """Simulate every (setup, speed) pair. `speed_kph` is broadcast against setups.

    Returns dict of metrics (arrays) and optionally time histories.
    """
    setups = list(setups)
    n = max(len(setups), np.size(speed_kph))
    if len(setups) == 1:
        setups = setups * n
    V = np.broadcast_to(np.asarray(speed_kph, float) / 3.6, (n,)).copy()
    P = lambda f: np.array([f(s) for s in setups], float)
    m, k, c, hf, L = P(lambda s: s.m), P(lambda s: s.k), P(lambda s: s.c), P(lambda s: s.h_free), P(lambda s: s.floor_len)
    A, B, lam = P(lambda s: s.floor.A), P(lambda s: s.floor.B), P(lambda s: s.floor.lam)
    hs, hr = P(lambda s: s.floor.h_stall), P(lambda s: s.floor.h_reattach)
    cla_st = P(lambda s: s.floor.cla_stalled)
    q = 0.5 * RHO * V**2
    tau = L / V
    k_plank, c_plank = 8e6, 4e4

    h = P(lambda s: s.h_static)
    v = np.zeros(n)
    D = np.zeros(n)
    stalled = np.zeros(n, bool)

    steps = int(t_end / dt)
    i0 = int(t_settle / dt)
    keep = steps - i0
    h_hist = np.empty((keep, n)); a_hist = np.empty((keep, n)); D_hist = np.empty((keep, n))
    st_hist = np.empty((keep, n), bool)
    F_hist = np.empty((keep, n))
    for i in range(steps):
        if road:
            ph = 2 * np.pi * np.outer(V * i * dt, 1 / ROAD_WL) + ROAD_PH
            z = (ROAD_AMP * np.sin(ph)).sum(1)
            zd = (ROAD_AMP * 2 * np.pi * V[:, None] / ROAD_WL * np.cos(ph)).sum(1)
        else:
            z = zd = 0.0
        stalled = np.where(h < hs, True, np.where(h > hr, False, stalled))
        hc = np.maximum(h, 0.0)
        cla = np.where(stalled, cla_st, A + B * np.exp(-hc / lam))
        D += dt / tau * (q * cla - D)
        plank = np.where(h < 0, -k_plank * h - c_plank * np.minimum(v, 0), 0.0)
        F_susp = k * (hf - h + z) - c * (v - zd)   # vertical load through suspension/tyres
        acc = (F_susp - m * G - D + plank) / m
        v += dt * acc
        h += dt * v
        if i >= i0:
            j = i - i0
            h_hist[j], a_hist[j], D_hist[j], st_hist[j] = h, acc, D, stalled
            F_hist[j] = F_susp + plank

    amp = (h_hist.max(0) - h_hist.min(0)) / 2
    # dominant frequency from upward mean-crossings
    hc = h_hist - h_hist.mean(0)
    crossings = ((hc[:-1] < 0) & (hc[1:] >= 0)).sum(0)
    freq = np.where(amp > 5e-4, crossings / (keep * dt), 0.0)
    out = {
        "amp_mm": amp * 1e3,
        "freq_hz": freq,
        "mean_h_mm": h_hist.mean(0) * 1e3,
        "mean_D_kN": D_hist.mean(0) / 1e3,
        "rms_g": np.sqrt((a_hist**2).mean(0)) / G,
        "stall_frac": st_hist.mean(0),
        "plank_frac": (h_hist < 0).mean(0),
        # tyre load variation: std / mean of vertical load (higher = less mechanical grip)
        "load_var_pct": F_hist.std(0) / F_hist.mean(0) * 100,
    }
    if record:
        out["t"] = np.arange(keep) * dt + t_settle
        out["h"], out["acc_g"], out["D"] = h_hist, a_hist / G, D_hist
    return out


def critical_speed_kph(s: Setup, h_eval: float | None = None) -> float:
    """Speed where aero 'negative stiffness' q*|dClA/dh| equals the heave stiffness,
    evaluated at the stall height (the lowest attached point).
    Above it the attached equilibrium can no longer hold the car off the stall."""
    h = s.floor.h_stall if h_eval is None else h_eval
    slope = abs(float(s.floor.dcla_dh(h)))
    return float(np.sqrt(2 * s.k / (RHO * slope)) * 3.6)


def equilibrium(s: Setup, speed_kph: float, stalled: bool):
    """Static equilibria (attached or stalled branch) by scanning h. Returns list of
    (h, stable) for h >= 0."""
    q = 0.5 * RHO * (speed_kph / 3.6) ** 2
    h = np.linspace(0, 0.08, 8001)
    f = s.k * (s.h_free - h) - s.m * G - q * s.floor.cla(h, stalled)
    idx = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    res = []
    for i in idx:
        hh = h[i]
        dfdh = (f[i + 1] - f[i]) / (h[i + 1] - h[i])
        res.append((float(hh), bool(dfdh < 0)))
    return res


def onset_speed_kph(s: Setup, speeds=np.arange(100, 400.5, 0.5)) -> float:
    """Static stability analysis: lowest speed at which no stable ATTACHED equilibrium
    exists above the stall height. Above it the car must fall into the stall, and if the
    stalled equilibrium sits above the re-attach height it springs back up: porpoising
    (or it stays stalled). Returns inf if stable over the whole range."""
    for V in speeds:
        ok = any(st and h > s.floor.h_stall for h, st in equilibrium(s, V, stalled=False))
        if not ok:
            return float(V)
    return float("inf")
