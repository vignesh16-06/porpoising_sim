# Porpoising: Problem, Fixes and a Better Setup 🏎️〰️

**Why did 2022 ground-effect F1 cars bounce down the straights, which of the real-world fixes actually worked, and what is the best porpoise-free setup?**

A heave simulation of a ground-effect car that:

1. **Reproduces porpoising**: floor stall → downforce collapses → car springs up → flow re-attaches → sucked back down, about 4 times a second.
2. **Predicts it with a calculation**: a static equilibrium analysis gives the onset speed. It matches the simulation within **2 km/h** in every case.
3. **Tests the fixes teams and the FIA actually used**: damping, ride height, stiffness, and the 2023 floor-edge rule.
4. **Finds a better answer**: a grid search over ~600 simulated setups for the most corner downforce that is porpoise-free to top speed and not too stiff for the bumps.

> Model parameters are representative, not team data. The physics and the trade-offs are the point; every number lives in one dataclass.

![Problem vs fix](outputs/02_time_history_300kph.png)

## Real-world background

F1's 2022 rules brought back ground-effect floors. Several cars porpoised violently on the straights, and drivers raised concerns about their health. The FIA responded with **Technical Directive 39/22** (an Aerodynamic Oscillation Metric with a limit on vertical oscillation) from the 2022 Belgian GP. For **2023** it raised the floor edges by **15 mm** and the diffuser throat by **10 mm**, and stiffened floor-edge deflection tests. Teams were expected to lose around half a second of lap time from this.

## Results

| Case | Onset: calc | Onset: sim | Bounce at 300 km/h | Vertical g RMS | Downforce at 250 km/h* | Tyre load variation | Porpoise-free to 335? |
|---|---|---|---|---|---|---|---|
| 2022 baseline | 248 | 250 | ±12.0 mm, 4 Hz | 0.56 g | 10.8 kN (bouncing) | 11.5% | ❌ |
| 3× heave damping | 248 | 250 | ±7.1 mm | 0.25 g | 10.5 kN | **14.8%** | ❌ |
| +10 mm ride height | 286 | 288 | ±12.3 mm | 0.26 g | 6.9 kN | 8.7% | ❌ |
| +60% heave stiffness | 314 | 315 | none | – | 7.3 kN | 12.0% | ❌ (bounces from 315) |
| 2023 floor-edge rule | 275 | 275 | ±7.9 mm | 0.40 g | 9.5 kN | 7.3% | ❌ |
| Optimised setup, 2022 floor | 336 | 338 | none | – | 6.4 kN | 12.3% | ✅ |
| **2023 floor + optimised setup** | **343** | **343** | **none** | – | **8.4 kN** | 12.4% | ✅ |

*Mean floor downforce at a 250 km/h high-speed corner, on a bumpy road.

### What this shows

- **Damping treats the symptom.** It cuts the bounce by about 40% and vertical g by about 55%, but onset speed doesn't change. It also makes tyre loads 29% less steady over bumps. Porpoising is a stall-driven cycle, not a lightly damped resonance.
- **Ride height and stiffness work, but they cost a lot.** Each only pushes the onset higher. Raising the car or stiffening it enough to be completely porpoise-free costs about 40% of corner downforce on the 2022 floor.
- **Setup alone wasn't enough, so the rules changed.** The 2023-style floor is less sensitive to ride height and stalls more gently. Combined with an optimised setup it is stable to 343 km/h and keeps **31% more corner downforce** than the best porpoise-free 2022 setup. That matches why the FIA changed the rules instead of leaving teams to fix it with setup.

![Scorecard](outputs/06_scorecard.png)

## The model

Heave (vertical) motion of an 800 kg car, ride height `h` measured at the floor:

```
m·ḧ = k·(h_free − h) − c·ḣ − m·g − D + F_plank          (suspension + tyres, plank contact below 0 mm)
τ·Ḋ = q·ClA(h, stalled) − D,    τ = L_floor / V           (flow takes L/V to respond)
ClA(h) = A + B·e^(−h/λ)  while attached                    (ground effect: lower = more downforce)
       = constant stalled level (−50%)  below h_stall      (separated flow loses ground effect)
re-attaches only above h_reattach > h_stall               (hysteresis)
```

![Downforce vs ride height](outputs/01_downforce_vs_ride_height.png)

### The calculation: static stability

For each speed, solve `k·(h_free − h) = m·g + q·ClA(h)` for the attached equilibria and check their slope. **Porpoising starts at the lowest speed where no stable attached equilibrium remains above the stall height.** At that point the car has to fall into the stall. If the stalled equilibrium sits above the re-attach height, it springs back up and the cycle repeats.

Two things can end the stable attached state. The equilibrium can sink to the stall height (the car runs out of ride height). Or aero "negative stiffness" `q·|dClA/dh|` can overpower the springs `k` (a fold). Both are captured.

![Calculation vs simulation](outputs/04_calc_vs_sim_onset.png)

### The simulation

The model is integrated with semi-implicit Euler at 0.25 ms, vectorised in NumPy so hundreds of cars run in one loop. The road input is a 12-wavelength sine sum (1.5–25 m) for the bumpy-road metrics.

### The optimiser

A grid over heave stiffness (250–800 kN/m) × static ride height (20–70 mm). Each cell is simulated at 260–335 km/h for stability and at 250 km/h on a bumpy road for downforce and tyre-load variation. The best cell is the one with the most corner downforce that is porpoise-free and has tyre-load variation ≤ 12.5%.

![Setup map](outputs/05_setup_map_2022.png)
![Amplitude vs speed](outputs/03_amplitude_vs_speed.png)

## Run it

```bash
pip install -r requirements.txt
python run.py          # all cases, optimiser, figures -> outputs/, results.json
pytest -q              # 5 tests incl. calculation vs simulation within 5 km/h
```

## Structure

```
src/porpoising/
  model.py      heave model, floor curves, static stability analysis
  optimise.py   setup grid search
  plots.py      figures
run.py          full study
tests/          sanity + validation tests
```

## Limitations and next steps

- 1-DOF heave only. Adding pitch (front/rear ride heights) is the next step, since real porpoising couples heave and pitch.
- Floor curves are representative shapes, not CFD. They could be fitted to published ride-height maps or to my own CFD.
- Implement the FIA Aerodynamic Oscillation Metric (AOM) and test each setup against the limit.
- Add the plank-wear and bottoming (low-frequency "bouncing") case that the stiff cars suffered from.

---
Built by **Vigneshwaran Sankar** · MSc Automotive & Motorsport Engineering, Brunel University of London · [LinkedIn](https://linkedin.com/in/vignesh-s-378904396)

Background sources: [The Race: 2023 technical rule changes explained](https://www.the-race.com/formula-1/2023-f1-technical-rule-changes/) · [Autosport: F1 2023 floor changes will cost teams half a second](https://www.autosport.com/f1/news/f1-2023-floor-changes-will-cost-teams-half-a-second-in-lap-time/10416827/)
