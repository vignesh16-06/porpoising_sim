"""Find the setup that keeps the most high-speed-corner downforce without porpoising.

Search space: heave stiffness k and static ride height. Every grid point is
simulated (vectorised) at the top-speed check speeds and on a bumpy road at
corner speed.

  stable        : amplitude < 1 mm and no stall at every check speed up to v_max
  objective     : mean downforce at corner speed (250 km/h) on the bumpy road
  constraint    : tyre load variation <= limit (stiffer = less mechanical grip)
"""
from __future__ import annotations
import numpy as np
from .model import Setup, simulate

CHECK_SPEEDS = (260, 280, 300, 320, 335)


def grid_search(base: Setup, k_values, h_values, v_corner=250, load_var_limit=12.5,
                check_speeds=CHECK_SPEEDS):
    K, H = np.meshgrid(k_values, h_values, indexing="ij")
    setups = [base.with_(k=float(k), h_static=float(h)) for k, h in zip(K.ravel(), H.ravel())]
    stable = np.ones(len(setups), bool)
    for v in check_speeds:
        r = simulate(setups, np.full(len(setups), v), t_end=3.0)
        stable &= (r["amp_mm"] < 1.0) & (r["stall_frac"] < 0.01)
    rc = simulate(setups, np.full(len(setups), v_corner), road=True)
    downforce = rc["mean_D_kN"].reshape(K.shape)
    load_var = rc["load_var_pct"].reshape(K.shape)
    stable = stable.reshape(K.shape)
    feasible = stable & (load_var <= load_var_limit)
    score = np.where(feasible, downforce, -np.inf)
    i, j = np.unravel_index(np.argmax(score), score.shape)
    best = base.with_(name="Optimised setup", k=float(K[i, j]), h_static=float(H[i, j]))
    return {"K": K, "H": H, "stable": stable, "downforce": downforce, "load_var": load_var,
            "feasible": feasible, "best": best, "best_ij": (i, j)}
