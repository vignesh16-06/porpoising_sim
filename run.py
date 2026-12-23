"""Porpoising study: reproduce the problem, test the real-world fixes, find a better one."""
import json, os, sys
import numpy as np
sys.path.insert(0, "src")
from porpoising import (Setup, FLOOR_2022, FLOOR_2023, simulate, onset_speed_kph, grid_search)
from porpoising import plots

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
V_MAX, V_CORNER, LOAD_LIMIT = 335, 250, 12.5
SPEEDS = np.arange(150, 351, 2.5)


def sim_onset(amp):
    idx = np.where(amp > 1.0)[0]
    return float(SPEEDS[idx[0]]) if len(idx) else float("inf")


def main():
    base = Setup("2022 baseline", FLOOR_2022)
    k_grid, h_grid = np.arange(250e3, 801e3, 25e3), np.arange(0.020, 0.0701, 0.002)
    g22 = grid_search(base, k_grid, h_grid, V_CORNER, LOAD_LIMIT)
    g23 = grid_search(Setup("2023", FLOOR_2023), k_grid, h_grid, V_CORNER, LOAD_LIMIT)
    opt22 = g22["best"].with_(name="Optimised setup, 2022 floor")
    opt23 = g23["best"].with_(name="2023 floor + optimised setup")

    cases = [
        base,
        base.with_(name="3x heave damping", c=base.c * 3),
        base.with_(name="+10 mm ride height", h_static=base.h_static + 0.010),
        base.with_(name="+60% heave stiffness", k=base.k * 1.6),
        Setup("2023 floor-edge rule", FLOOR_2023),
        opt22,
        opt23,
    ]
    rows = []
    sweeps = {}
    for s in cases:
        sw = simulate([s], SPEEDS, t_end=3.5)
        sweeps[s.name] = (sw["amp_mm"], sw["stall_frac"])
        top = simulate([s], [300])
        corner = simulate([s], [V_CORNER], road=True)
        rows.append({
            "case": s.name, "k_kN_m": s.k / 1e3, "h_static_mm": s.h_static * 1e3, "c_kNs_m": s.c / 1e3,
            "onset_calc_kph": onset_speed_kph(s), "onset_sim_kph": sim_onset(sw["amp_mm"]),
            "amp_300_mm": float(top["amp_mm"][0]), "freq_300_hz": float(top["freq_hz"][0]),
            "rms_g_300": float(top["rms_g"][0]), "stall_frac_300": float(top["stall_frac"][0]),
            "downforce_250_kN": float(corner["mean_D_kN"][0]), "load_var_250_pct": float(corner["load_var_pct"][0]),
        })
        r = rows[-1]
        r["porpoise_free_to_vmax"] = bool(r["onset_sim_kph"] > V_MAX)

    json.dump(rows, open(f"{OUT}/results.json", "w"), indent=2, default=lambda x: None if x == float("inf") else x)

    # --- figures ------------------------------------------------------------
    plots.downforce_curve(f"{OUT}/01_downforce_vs_ride_height.png")
    th_b = simulate([base], [300], record=True, t_end=3.6)
    th_f = simulate([opt23], [300], record=True, t_end=3.6)
    plots.time_history(th_b["t"], th_b["h"][:, 0], th_b["acc_g"][:, 0], th_f["h"][:, 0], th_f["acc_g"][:, 0],
                       "proposed fix", f"{OUT}/02_time_history_300kph.png")
    plots.amplitude_vs_speed(SPEEDS, [
        ("2022 baseline", *sweeps[base.name], plots.RED, (262, 13.2)),
        ("3x damping (stalls for good above ~320)", *sweeps["3x heave damping"], plots.S2, (255, 5.4)),
        ("+60% stiffness", *sweeps["+60% heave stiffness"], plots.S3, (296, 8.6)),
        ("Proposed fix: no bounce up to 335 km/h", *sweeps[opt23.name], plots.S1, (165, 1.0)),
    ], f"{OUT}/03_amplitude_vs_speed.png")
    plots.onset_validation([r["case"] for r in rows], [min(r["onset_calc_kph"], 400) for r in rows],
                           [min(r["onset_sim_kph"], 400) for r in rows], f"{OUT}/04_calc_vs_sim_onset.png")
    plots.setup_map(g22, [("Baseline", base.k, base.h_static, "o"),
                          ("+10 mm", base.k, base.h_static + 0.010, "o"),
                          ("+60% k", base.k * 1.6, base.h_static, "o"),
                          ("Optimum", opt22.k, opt22.h_static, "*")], LOAD_LIMIT, f"{OUT}/05_setup_map_2022.png")
    plots.scorecard([r["case"] for r in rows], [r["downforce_250_kN"] for r in rows],
                    [min(r["onset_sim_kph"], 400) for r in rows],
                    [plots.S1 if r["porpoise_free_to_vmax"] else plots.RED for r in rows],
                    f"{OUT}/06_scorecard.png")

    # --- summary ------------------------------------------------------------
    print(f"{'case':32s} {'k':>5s} {'h0':>5s} {'calc':>6s} {'sim':>6s} {'amp300':>7s} {'Hz':>4s} {'rms g':>6s} {'D250':>6s} {'loadvar':>7s}  ok")
    for r in rows:
        f = lambda v: "  none" if v == float("inf") else f"{v:6.1f}"
        print(f"{r['case']:32s} {r['k_kN_m']:5.0f} {r['h_static_mm']:5.0f} {f(r['onset_calc_kph'])} {f(r['onset_sim_kph'])} "
              f"{r['amp_300_mm']:7.1f} {r['freq_300_hz']:4.1f} {r['rms_g_300']:6.2f} {r['downforce_250_kN']:6.2f} "
              f"{r['load_var_250_pct']:7.1f}  {'yes' if r['porpoise_free_to_vmax'] else 'NO'}")


if __name__ == "__main__":
    main()
