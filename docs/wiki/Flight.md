# Flight

Now you take the plan to the game. You go back and forth between Hermes and KSP here: fly a burn, check where
you really are, correct, repeat.

Click **3 Flight** at the top (it wakes up once you have an n-body result). Everything is in the left panel:

<img src="images/flight.png" width="480" alt="The panel of the Flight step">

1. **Send to KSP** hands the burns to the Talaria mod. Keep **Talaria link** ticked, so that Hermes also
   listens to the mod.
2. **Load from Talaria** reads where your probe is. **Enter manually…** lets you type it in.
3. **kRPC**: another way to read the probe, if you don't use Talaria.
4. **TCM after**: how long after the reading the correction burn should happen. Leave yourself enough time to
   set it up.
5. **Recalculate from the current state** recomputes the whole rest of the mission.
6. **Next manoeuvre only** fixes just the next burn. It takes seconds. The burns after it stay as they
   were planned, so recompute the whole rest every now and then.
7. **Corrections**: every correction you have computed. Click one to see it. **Send to KSP** sends the one that
   is selected.

Talaria is not public yet. Without it, read the probe with [kRPC](#using-krpc-instead) and type the burns in from
the report. Everything else works the same.

## Sending the burns to the game

With Talaria:

1. Press **Send to KSP** in Hermes.
2. In KSP, open the Talaria window and click **Reload plan**, then **Add all**.
3. The burns appear in a new Principia flight plan.

Without Talaria, type them in from the [report](N-body.md#reading-the-report).

The predicted flybys in the planner will not match Hermes exactly. Don't try to fix that before you leave: the
smallest error at departure grows into a huge one months later. Fly the escape and correct afterwards.

## A mission from launch to arrival

1. **Get to the parking orbit early.** The inclination and LAN are in the n-body report. You have to be up
   there *before* the time of the escape burn. Early is fine, late can ruin the whole plan. See the
   [tips](Flight-tips.md#getting-into-the-parking-orbit) for picking the launch window.
2. **Correct the escape burn.** Your orbit is never quite the planned one. Press **Load from Talaria**, then
   **Next manoeuvre only**, then **Send to KSP**, and add the burns in the game again.
3. **Fly the escape.**
4. **Wait a few days, then correct again.** Read the probe and press **Recalculate from the current state**.
   Hermes adds a small burn, a TCM, that puts you back on track. Done early, it costs very little.
5. **Do the same after every burn and every flyby.** Don't wave off a small correction before a
   flyby: the planet multiplies the error, and you pay for it on the other side.

Hermes can't tell whether you really flew a burn. If its time has passed, it assumes you did. If you skipped one,
the next correction makes up for it, which can be expensive.

Before your first flight, read [Tips from flying the missions](Flight-tips.md): launch windows, the planner's step
size, and why RCS can spoil a small burn.

## Asking for a correction from inside the game

You can also do it without leaving KSP: press **Recompute TCM** in the Talaria window. Hermes has to be open,
with your mission loaded and **Talaria link** ticked. The new burn comes back to the mod.

## Using kRPC instead

1. Install [kRPC](https://krpc.github.io/krpc/) in KSP and start its server in the game. If you run Hermes from
   source, it also needs `pip install krpc`.
2. In Hermes, open the **kRPC** section. The address and ports should match the kRPC window. The defaults
   usually work.
3. Press **Read from KSP (kRPC)** and carry on as above.

kRPC only reads the probe, so you have to type the burns into Principia yourself.
