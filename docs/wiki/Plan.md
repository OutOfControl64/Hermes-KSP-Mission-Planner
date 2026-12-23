# Plan

This is where you describe the mission and let Hermes look for a route.

![The Hermes window in the Plan step](images/plan.png)

1. **Mission and variant.** **Load** opens your saved missions and the ready-made ones. The pen changes a
   name. A variant is a second set of settings in the same mission: press **+** to try another launch year or
   another flyby without losing the first one.
2. **The three steps.** Click one to switch to it. The number under the name is the Δv of the result you have
   loaded. (The grey **0** is a place for a future transfer search. It does nothing yet.)
3. **Settings** of the current step.
4. **Optimize** starts the search. **Stop** ends it early and keeps the best route found so far.
5. **Results**: the trajectory, the report and the progress of the computation.
6. **Runs**: every computation is saved. Click here to see the list and double-click one to load it.

## Body sequence

This table is the mission. The first row is where you launch from, the last one is where you're going, and
everything in between is a flyby.

<img src="images/sequence.png" width="560" alt="The body sequence table">

1. **Body**: the planet in this row.
2. **Flight min / max**: how many days the flight *from this body to the next one* may take. Real missions
   are a good source of numbers. Wide ranges leave more room for a good route, but need a longer search.
3. **DSM**: allows one burn in deep space on the way to the next body. It gives the optimizer more freedom,
   and flights from a planet back to the same planet often need it.
4. **Burn at PE**: allows a burn at the lowest point of the flyby. If it doesn't pay off, it comes out as
   zero. The launch burn is always there, whatever this box says.
5. **Resonance**: only for a flight from a planet back to the same one. `2:3` means the probe goes twice
   around the Sun while the planet goes three times. It replaces the range of days.
6. **Add, remove and move rows.**
7. **Max. revolutions**: how many full turns around the Sun one flight may take. For a resonance it has to be
   at least the first number.

## Launch and target

**Launch window** is the range of dates to search. A few months is easier to search than ten years.

**Launch v∞** is how fast you leave Earth, not counting the escape itself. Under the fields you can see how
much Δv that costs from the parking orbit, so set the maximum to what your rocket can do.

**Parking orbit** is the altitude you start from. Put the latitude of your launch site in **Min. parking
inclination** (28.6° for Cape Canaveral), otherwise you may get an orbit you can't launch into directly.

**Include the escape burn in Δv**: turn it on if the probe pays for the escape from its own tanks. Leave it
off if the rocket does the job.

**Target** says what happens at the end: going into orbit, matching speed, just flying past, or ending on an
orbit around the Sun, like Parker Solar Probe.

## Getting a better route

The search is partly random, so one run is not the final word.

- **Run it again.** With **Warm start ✓** on the Plan button, the next run starts from your latest result and
  usually improves it. Turn it off when you want a fresh look.
- **Raise Rounds** in the *Optimizer (advanced)* section. It takes longer and usually finds something cheaper.
- **Look at what hits the limit.** If a flight takes exactly the maximum number of days, or you launch on the
  last day of the window, widen that range.
- **Give it more freedom.** Tick **DSM** or **Burn at PE** where there is none.

You can leave the other settings in the advanced sections alone. The defaults are fine for most missions.

## Looking at the trajectory

![The trajectory tab](images/trajectory.png)

1. **Views.** *Overview* shows the whole flight, *Legs* one flight at a time. *Departure*, *Flybys* and
   *Arrival* are close-ups at the planets.
2. **Playback.** Press **▶** or drag the slider. *Event labels* puts names and dates on the map.
3. **What is drawn.** Untick the parts that are in the way.
4. **Comparison** of the simplified plan with the n-body flight.
5. **View centre.** Pick a planet or the probe and the view follows it.
6. **Events.** ▶ next to an event takes you straight to that moment.

The left mouse button rotates the view, the right one moves it and the wheel zooms.

The Overview is drawn in the heliocentric ecliptic frame (J2000), so compare it with Principia's heliocentric
view.

Happy with the route? Go on to [N-body](N-body.md).
