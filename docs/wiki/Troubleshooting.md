# Troubleshooting

**The first computation takes forever.** Hermes is computing the planet positions since 1950. It does this once
and saves them.

**The search finds nothing sensible.** Usually the flight time ranges or the launch window don't fit the route.
Load a ready-made mission with similar planets and compare the numbers.

**The n-body recalculation misses its targets.** Run the optimization again and try with the new route, or allow a
wider range of **Flyby periapsis** in the *Patched conics model* section of the Plan step.

**An old result suddenly shows a strange Δv.** Check **Settings → KSP folder**. A mission computed for Real Solar
System makes no sense with the planets of Sol, and the other way round. After changing the folder or updating
Hermes, optimize again.

**"This folder is not a KSP install with Principia".** Pick the main folder of the game, the one with
`GameData` in it, and check that Principia is installed there. If you use Sol, start KSP once up to the main menu
and try again.

**Load from Talaria doesn't answer.** KSP has to be in the flight scene. Check too that Hermes uses the same KSP
folder the game runs from (**Settings → KSP folder**).

**Recompute TCM does nothing.** Hermes has to be open with **Talaria link** ticked and the result you are flying
loaded. It waits if Hermes is busy computing something else.

**Reading over kRPC fails.** Check that the server is running in the game and that the address and ports match. If
Hermes runs in WSL, use the IP address of Windows instead of `127.0.0.1`.

**Hermes crashed.** Look for `hermes_crash.log` in the work folder and attach it when you
[report the problem](https://github.com/OutOfControl64/Hermes-KSP-Mission-Planner/issues).
