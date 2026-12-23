import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from porpoising import Setup, FLOOR_2022, FLOOR_2023, simulate, onset_speed_kph, equilibrium

BASE = Setup("base", FLOOR_2022)


def test_static_equilibrium_at_rest_matches_static_ride_height():
    eq = equilibrium(BASE, 1.0, stalled=False)
    assert any(abs(h - BASE.h_static) < 2e-4 and st for h, st in eq)


def test_no_porpoising_at_low_speed():
    r = simulate([BASE], [150])
    assert r["amp_mm"][0] < 0.1


def test_baseline_porpoises_at_300():
    r = simulate([BASE], [300])
    assert r["amp_mm"][0] > 5 and 2 < r["freq_hz"][0] < 8


def test_stiffer_car_porpoises_later():
    assert onset_speed_kph(BASE.with_(k=BASE.k * 1.6)) > onset_speed_kph(BASE) + 30


def test_calculation_matches_simulation_within_5kph():
    speeds = np.arange(200, 351, 2.5)
    for s in [BASE, BASE.with_(h_static=0.055), Setup("23", FLOOR_2023)]:
        amp = simulate([s], speeds, t_end=3.5)["amp_mm"]
        sim = speeds[np.argmax(amp > 1.0)]
        assert abs(sim - onset_speed_kph(s)) <= 5
