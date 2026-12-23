# Tips from flying the missions

A few things we learned the hard way while flying Hermes plans in KSP with Principia. None of them is
complicated, but each one cost us a recalculation (or a whole mission) at some point.

## Getting into the parking orbit

There are two chances a day to launch into an orbit with a given LAN: once when the launch site passes
under the ascending node of the planned orbit, and once under the descending node. If you launch with
MechJeb's ascent guidance, the sign of the inclination picks the window: a positive inclination
launches north-east, a negative one south-east. Pick whichever one fits the plan better.

Be in the parking orbit **before the launch time the plan assumes**, not after it. Hermes builds the
whole mission around that time: the parking orbit plane, the escape point and every burn after it.
Being a little early is fine, because the correction from the parking orbit just waits for the right
point on the orbit. Being late is not. A delay can throw the numbers off so much that recomputing the
escape burn is no longer enough, and you end up recalculating the whole mission.

## Recompute the escape once you are in orbit

Your parking orbit will never be exactly the one Hermes planned: the height, eccentricity, inclination
and LAN will all be a bit off. So once you are in orbit, read the vessel state (Talaria or kRPC) and
recompute at least the first burn, the escape. **▶ Next manoeuvre only** is enough for that and takes
a few seconds. See [Flight](Flight.md).

## Don't chase a perfect departure

When you put the burns into Principia's flight planner, you will most likely not get exactly the
flight Hermes computed. The flyby periapsis or the arrival will be off, sometimes by a lot. Don't spend
time fixing that before the escape. The tiniest error at departure grows into a big miss at the other
end, so it is not worth tuning there. Fly the escape, wait a few days, and then compute a TCM from the
real trajectory. That is what puts the probe back on the right track, and it is cheap when done early.

## The step size in Principia's planner

Principia's flight planner lets you choose how fine its integration is (the step size). It has a big
effect on the periapsis the planner predicts: with a coarse step the planned PE can look quite
different from what you actually get. A very small step, on the other hand, is heavy on the CPU and
slows the game down.

We use a small step only for a while, to check the trajectory before a TCM or a flyby, and then set it
back. Don't leave it on all the time.

## Attitude, RCS and reaction wheels

A TCM is usually a very small burn, so anything else that pushes the probe matters. Unbalanced RCS is
the usual culprit: while the probe turns to the burn attitude, the thrusters also push it sideways, and
that alone can change the planned trajectory noticeably. Either balance the RCS around the centre of
mass, or give the probe reaction wheels and turn it with those, RCS off.

If the next leg of the flight is long, then even with balanced RCS it may be worth turning the probe
to the burn attitude first and **then** recomputing the TCM, so the burn starts from the trajectory
the probe is really on.

## Short checklist

1. Choose the launch window (sign of the inclination in MechJeb).
2. Reach the parking orbit before the planned launch time.
3. Read the vessel state and recompute the escape burn.
4. Put the burns in Principia's planner and fly the escape; small differences are fine.
5. A few days later, compute the TCM from the real trajectory.
6. Check the trajectory with a small planner step, then set the step back.
7. Turn to the burn attitude (reaction wheels or balanced RCS), recompute the TCM, and fly it.
