# N-body

The plan from the first step pretends that only one body pulls on the probe at a time. In Principia they all
do, and if you flew the plan as it is, you would miss the planets by thousands of kilometres. This step fixes
that.

![The Hermes window in the N-body step](images/nbody.png)

1. Click **N-body** at the top.
2. Turn **Finite burns** on, if it isn't already. The burns then take real time, as they will in the game.
3. Type in the mass, thrust and Isp of your probe. If a rocket stage does the escape, fill in the stage as
   well. These numbers matter: a weak engine needs a long burn, and a long burn has to start earlier.
4. Press **Recalculate**.
5. When it's done, look for **all targets hit** in the report. That means every flyby and the arrival are
   within a kilometre of where they should be.

If the total Δv is close to the plan, you're good. If it's much higher, try another run from the Plan step.
Some routes look great in the simplified model and just don't survive the real one.

## Two settings worth knowing

**Multi shooting** (next to *Model (advanced)*) lowers the Δv after the first correction by adjusting all the
burns together. It takes longer. Turn it off for a quick check.

**Small manoeuvres with RCS** gives small corrections to the thrusters instead of the main engine. The report
says which ones, so you know to switch to RCS for them.

## Reading the report

The top of the report has the Δv budget and the timeline of the mission. Below them, every burn and every
flyby has its own section. This is a burn:

<img src="images/report_burn.png" width="720" alt="One burn in the report">

1. **When it starts**, how long it takes and how much Δv it needs. Hermes always gives the *start* of the
   burn, not its middle.
2. **The same time the way Principia's flight planner wants it**: set the *Time base* to the end of the
   previous manœuvre and type in this value as *t initial*.
3. **The reference frame** to select in the planner. Get this one right first. The same burn has completely
   different numbers in another frame.
4. **The three components** to type in: tangent, normal, binormal.
5. **Duration and engine**, to check that the game agrees with Hermes about your ship.

For the escape burn, the report also gives the parking orbit you need: altitude, inclination and LAN. Take
these from the n-body report, not from the plan, because they change a little.

Flyby sections give the altitude and time of the closest approach, so you can compare them with the markers on
Principia's map. Each table says which frame it uses and where to find the same value in Principia.

Next: [Flight](Flight.md).
