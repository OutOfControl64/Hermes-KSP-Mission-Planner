# Getting started

## Install

On Windows, download the ZIP from the
[latest release](https://github.com/OutOfControl64/Hermes-KSP-Mission-Planner/releases/latest), unpack all of it and
start `Hermes.exe`. Windows may warn you that it doesn't know the program: click **More info**, then **Run anyway**.

On other systems, run Hermes from source. The [README](../../README.md#installation) has the commands.

You don't need KSP to plan a mission. To fly one you need KSP with Principia and either Real Solar System
or Sol. There is also Talaria, a mod that passes burns and the probe's position between Hermes and the game, so you don't
have to retype numbers. It is not public yet. Until it is, use kRPC to read the probe and type the burns in.

## The first start

Hermes asks for two folders and offers to do one long computation:

- **Work folder**: your missions and results go here. `Documents/Hermes` is fine.
- **KSP folder**: the one with `GameData` in it. Hermes reads the Solar System from it, so the plan matches
  *your* game. Without KSP it uses its own copy of the Real Solar System files.
- **Compute the planet positions now**: Principia starts its Solar System in 1950, and Hermes has to follow
  it up to the date of your mission. This happens once and is saved. You can skip it, but then the first
  computation that needs the positions will take longer.

If you use Sol, or you have just changed planet packs, start KSP once up to the main menu before you pick
the folder. Hermes reads a file that the game writes while loading.

You can change both folders later in the **Settings** menu.

## Your first mission

Start with a ready-made one. MAVEN 2013 is a straight flight from Earth to Mars and computes quickly.

1. Click **Load** in the top left corner and pick **MAVEN 2013**.
2. Press the green **Optimize (F5)** button. The *Progress* tab shows the Δv going down. When it's done, the
   result shows up under **Plan** at the top.
3. Open the *Trajectory* tab and press **▶** at the bottom to watch the flight.
4. Click **2 N-body** at the top, then the green **Recalculate** button. This one takes longer.
5. Open the *Report* tab. Those are the burns to fly.

Then try something with flybys. The screenshots in this guide show **Mercury 1969**, which passes Venus once
and Mercury three times before it goes into orbit there. A few of its settings differ from the ready-made version.
