# Hermes

**Interplanetary mission planner for Kerbal Space Program with Real Solar System and Principia.**

*Steal orbital energy from planets, and transfer pure thermal energy to your room. 🔥*

---
Hermes finds low-Δv trajectories with planetary flybys (gravity assists), refines them in an
n-body model that follows Principia's physics, and turns the result into a step-by-step plan you can
enter in Principia's flight planner: dates, burn components, flyby periapsides and the reference frame
to check each number in.

![Cassini 1997 trajectory played in the 3D view](docs/wiki/images/cassini_1997.gif)

*Cassini 1997 (Earth → Venus → Venus → Earth → Jupiter → Saturn) as flown in the n-body model,
played in the *Trajectory* tab at 300 days per second (heliocentric ecliptic J2000).*

## Features

- **Finds gravity-assist routes**: name the planets to fly past and a launch window, and Hermes searches
  for the trajectory that needs the least Δv.
- **Checks them against Principia**: the route is flown again in a model with Principia's physics, and
  the burns are adjusted until every flyby really happens.
- **Gives you a flight plan to type in**: dates and burns in the form Principia's flight planner
  expects.
- **Corrects the flight as you go**: after each burn it reads where the probe really is (via kRPC) and
  recomputes the rest of the mission.
- **Shows the trajectory in 3D**, with close-ups of the departure and every flyby.
- **Keeps variants of a mission** and their results side by side.

## How it works

1. **Plan** the mission in the patched-conics model: choose the bodies, a launch window and flight time
   ranges, then optimize.
2. **Recalculate** the best result in the n-body model. Hermes corrects the burns so the probe
   actually hits every flyby as Principia flies it in your game (Real Solar System or Sol).
3. **Fly** it in KSP: enter the burns from the report in Principia's flight planner.
4. **Correct** after each burn: read the real state from the game and let Hermes recompute the rest of
   the mission.

## Requirements

- KSP with Principia and one of the supported planet packs: Real Solar System or Sol. You need them only to
  fly the result; Hermes itself runs without KSP.
- Optional: the [kRPC](https://krpc.github.io/krpc/) mod, or the Talaria mod (recommended, not public yet), to read the
  vessel state from the game for in-flight corrections.
- Many CPU cores, or patience. Ideally both.

## Installation

### Windows

1. Download the Windows ZIP (`Hermes-...-windows-x64.zip`) from the
   [latest release](https://github.com/OutOfControl64/Hermes-KSP-Mission-Planner/releases/latest).
2. Unpack the whole ZIP, for example to `C:\Hermes`, and start `Hermes.exe`.
3. Windows may show "Windows protected your PC", because the program is not signed. Click **More info**, then
   **Run anyway**.

### Running from source or building it yourself

Only for running Hermes from the source code or building the Windows application yourself; the packaged
application needs none of this. You need:

- Python 3.12 or newer (the packaged application uses 3.14).
- pykep 3, pygmo, heyoka.py, PySide6, matplotlib, numpy, scipy, spiceypy and numba, installed from
  [conda-forge](https://conda-forge.org/), since they ship native libraries. numba compiles the
  conic-model objective function; without it the optimization is many times slower and
  `--self-test` reports an error.

```bash
git clone https://github.com/OutOfControl64/Hermes-KSP-Mission-Planner.git
cd Hermes
conda env create -f environment.yml -n hermes
conda activate hermes
python -m hermes
```

`environment.yml` pins the library versions the packaged Windows application is built and tested with.
Without the pinned versions, `conda create -n hermes -c conda-forge python=3.12 pykep=3
pygmo heyoka.py pyside6 matplotlib numpy scipy spiceypy numba pyqtgraph pyopengl` works too, but multiple-shooting results
may differ slightly from the packaged application.

To read the vessel state with kRPC, also run `pip install krpc`.

On Windows, `build\build_exe.bat` builds a standalone `Hermes.exe` folder with PyInstaller (the
comments at the top of that file list the tested package versions). Run
`Hermes.exe --self-test report.txt` to check the whole computation chain without opening a window.

## Quick start

1. Start Hermes. On the first start, choose the work folder and the KSP folder.
2. Click **Load** in the top left corner and pick a ready-made mission, for example *MAVEN 2013*.
3. Press **Optimize (F5)**. The result appears in the *Trajectory* and *Report* tabs.
4. Click **2 N-body** at the top and press **Recalculate** to get burns corrected for Principia.
5. Click **3 Flight** to send the burns to the game and to correct them during the flight.

The [user guide](https://github.com/OutOfControl64/Hermes-KSP-Mission-Planner/wiki) goes through each step with screenshots.

## Where Hermes keeps its data

`Documents/Hermes` is the default work folder; you can choose another one at the first start or in
**Settings → Work folder…**.

| What | Where |
|---|---|
| Missions and results | `Documents/Hermes/missions/<mission>/` (`mission.json` and one folder per run in `runs/`) |
| Solar System states since 1950 (cache) | `Documents/Hermes/nbody_cache/` |
| Crash log | `Documents/Hermes/hermes_crash.log` |

## Reporting bugs

Found a bug, or something in the app is confusing? [Open an issue](https://github.com/OutOfControl64/Hermes-KSP-Mission-Planner/issues).
Ideas are welcome there too. For a bug, please include:

- what you did, what you expected and what happened instead; a screenshot helps a lot,
- the version of Hermes (**Help → About**) and whether you use Real Solar System or Sol,
- the mission: `mission.json` from its folder in `Documents/Hermes/missions/`,
- for a wrong result, also the folder of that run (**Open result folder** in the *Report* tab), packed into a ZIP,
- if Hermes crashed, `hermes_crash.log` from `Documents/Hermes`.

If you chose another work folder, look there instead of `Documents/Hermes`. The logs and results may contain folder paths
with your Windows user name; remove them first if you don't want to share it.

## Credits

- [pykep](https://github.com/esa/pykep), [pygmo](https://github.com/esa/pygmo2) and
  [heyoka](https://github.com/bluescarni/heyoka.py) by the European Space Agency and their authors.
- [Principia](https://github.com/mockingbirdnest/Principia) by mockingbirdnest: the bundled Real Solar
  System configuration files and several algorithms ported to Hermes (the QT12 integrator and
  geopotential damping) come from Principia, under the MIT licence
  (see `hermes/data/principia_rss/LICENSE_Principia.txt`).

## License

Hermes is released under the [MIT License](LICENSE). The bundled Principia files keep their own MIT
licence (`hermes/data/principia_rss/LICENSE_Principia.txt`).
