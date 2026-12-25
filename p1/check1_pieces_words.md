# Phase 1 check, step 1: do the pieces hold up?

## Plain answer

- **With tracking noise, most cuts come back in all three layers.** At 0.5x: path 98%, speed 95 to 96%, angle 92% (within 0.2 s). At 1x: path 96%, speed 90 to 92%, angle 86 to 87%. Chance is 18 to 46%. Path's corner moves more than its saved cut: 89 to 92% at 0.5x, 85 to 88% at 1x.
- **Path depends on where the path starts.** Without the first 10 frames, 74.5% of path cuts come back in games and 84.3% in the combine. Even cuts more than 1 s after the new start only come back 77 and 88% of the time. For speed and angle that is 98% or more.
- **Path hardly depends on the end:** 99.6% or more of its saved cuts come back, and 94 to 96% of its corners. That follows from its rule, which only goes forward.
- **Speed and angle only depend on what is close by.** Cuts under 0.5 s from a removed edge mostly don't come back (7 to 46%). Cuts over 1 s away nearly always do (98% or more).
- **Plays with known answers show what each layer misses or invents:**
  - **Path** finds 66% of the turns. It mostly misses turns of 15 degrees (5 to 15% found, fewer than random cuts find) and about half or more of the 30-degree ones.
  - **Angle** finds 68% of the starts and ends of turns: 95% where the slope changes by 120 deg/s or more, and about as many as random cuts where it changes by under 30.
  - **Speed** finds 91% of the highs and lows without turns and 88% with turns, at 0.5x.
- **Speed sees slowdowns in turns that aren't there.** In made-up plays at one constant speed, it cuts in 57% of the plays with turns, without any noise, and in none of the plays without turns. So part of the speed cuts at sharp turns in real plays may come from the smoothing and the 0.1 s between frames, which both cut the corner a little.
- **1x noise adds invented cuts,** mostly for angle and speed: about 0.9 and 0.4 new cuts per real play. At 0.5x it is 0.4 to 0.5 and 0.15.

These numbers don't rank the layers. Each one cuts something else, and has a different number of cuts.

## All rows

Came back = within 0.2 s, one to one, in %. In brackets: 95% range. LB is not in it. "Gain" = share of the possible gain over chance.

- **Other plays** (main chance): how often 20 other players' plays, with the same change, have a cut at that moment too.
- **Random cuts** (older chance): the same number of cuts at random places.

<<MAIN>>

**Layer 4, average speed and direction have no cuts,** so there is nothing to bring back. Their pieces are tested in step 3. Path, speed and angle length have the same cuts as their layer.

### Cuts per play

New = a cut in the changed play that matches no old one.

<<NEW>>

### The 2023-24 and 2025 combine apart

<<YEARS>>

The two combine groups are close to each other in every row. The noise was measured on games only.

### Plays with fewer than 5 others

The main table leaves out cuts with fewer than 5 other plays at that moment, on both sides:

<<LEFT>>

With them in (main table / with them in):

<<FEW>>

## Removed frames: how far from the edge?

Your addition. Came back, with other plays in square brackets. \* = under 20 players.

<<EDGE>>

- **Path, saved cut, near the start:** 0% under 0.5 s is by rule. A path cut needs at least 1 yd and 0.44 yd of bending first.
- **Path, saved cut, near the end:** it comes back at any distance, because the rule only goes forward. Its corner does move, since the corner also depends on the piece after it.

The main table only counts cuts that could still be there under the layer's own rule. With every cut left in the play (main / every cut):

<<ALL>>

## How far the cuts move

"Within" columns are % that came back. Moved is for cuts that came back.

<<TOL>>

- **Speed cuts don't move at all when frames are removed.** They are at the same frame or gone.
- Path's older rule (within 0.5 yd, in games) gives the same as the old report, with other noise draws:

<<OLD>>

## Splits

Came back in %, other plays in square brackets. \* = under 20 players.

### By speed at the cut

<<SPEED>>

- Near the end of a play, fast cuts are lost more often: speed and angle cuts at 6 yd/s and over, after removing the last 10 frames. Close to the edge and fast often go together here, so this isn't only speed.

### By size of the change

Path = how sharp the corner is. Speed = the smaller change beside the cut. Angle = how much the slope changes.

<<SIZE>>

- **Under noise, small changes are lost the most,** in all three layers.
- **Path's corner is the other way around:** at sharp corners (135 degrees and over) it moves the most, 72% at 1x in games. The saved cut stays there (98%).

### By position

Noise:

<<POS>>

Removed frames:

<<POSR>>

In games, OL is the lowest for path and angle under noise, and for path without the first 10 frames (63%). In the combine it is the lowest for path's corner under noise.

### LB (2 players, in no total)

Plain shares of cuts, in %:

<<LB>>

## Made-up plays with known cuts

6,000 plays per set. Set A has 0 to 4 turns (path and angle). Set B has 0 to 5 speed changes (speed), half of them with turns.

**Right answers.** Angle: the start and end of every turn. Path: one cut per turn, its corner in the turn or within 0.2 s of it. Speed: highs and lows between changes of 0.4 yd/s or more, on the planned curve before noise or smoothing. A small dip inside a bigger rise doesn't end it.

<<MADE>>

- **More noise makes angle and speed invent more cuts.** At 1x, speed cuts in 51% of the straight plays at one speed (table below). Angle finds as many right answers as before, speed fewer. With more cuts, more land right by luck: see the random cuts beside it.
- **Path is hardly touched by noise here.**

![Three plays of each set](made_examples.png)

### Where the invented cuts are

Per play.

<<WHERE>>

- **Path:** most are a second cut inside one large turn, or in a slow bend between turns. It cuts whenever the path gets 0.44 yd longer than the straight line, also in a long gentle bend.
- **Angle:** most are inside a turn. Some of the made-up turns speed up inside (slow, fast, slow), so a cut there isn't always wrong. I counted them all as invented.

### Plays where nothing happens

<<NOTHING>>

- "Drift" is a constant slow bend. Path cuts in 45% of the plays with 10 deg/s of it, without noise.

### How late the cuts are

<<LATE>>

- **Path, saved cut:** measured from the end of the turn. The middle is on time, but 1 in 10 is 1.2 s or more late. It comes 0.5 s after its own corner (middle).

### By size and length of the change, at 0.5x

Found in %, random cuts in square brackets.

**Path, by turn**

<<GRID_PATH>>

**Angle, start and end of the turn together**

<<GRID_ANGLE>>

**Angle, by change of slope, at every noise level**

<<SLOPE>>

**Speed, by the smaller change beside the cut and how long it took**

<<GRID_SPEED>>

## What this step can't tell

- **If a cut that comes back is a good cut.** It only shows that the same movement gets the same cut.
- **How well the layers find real turns and speed changes.** Made-up plays are cleaner than real ones: the changes come one after another, and in set B speed doesn't drop in a turn, while real players often slow down. So the 57% above says that a turn can look like a slowdown when there is none, not how often that happens in real plays.
- **How much noise the real tracking has at speed.** The model comes from still players in games. 1x is probably too much for fast running.
- **If types stay the same.** That is step 3.

## Choices not in the request

1. **Removing the first frames also removes everything before the snap,** so the smoothing really starts there.
2. **"Could still be there":** path needs 1 yd after a new start (nothing at the end, since its last piece has no minimum), speed 3 frames, angle 1 frame. The table with every cut left is beside it.
3. **Other plays in the combine** can come from either draft year.
4. **"No noise" in the made-up plays** is still rounded to 0.01 yd.
5. **Ranges** redraw players on real plays, and plays on made-up ones.
6. **A play needs 6 frames left** after a change. At most 10 of 22,600 plays drop out.
7. **LB has plain shares and no ranges.** The shared range function leaves LB out, and there are only 2 players.
8. **A turn's start or end where the slope doesn't change** is left out (153 of about 24,000), and so are those inside the hold at the start (10 to 53).

## Checks

- **All 852 tests pass.** After that I changed only how the real-play tables are made and the separate check, and ran this step's 8 tests again. The report code isn't covered by tests.
- **The first full run stopped while making the tables,** because of the LB table (see choice 7). The cuts and scores were already saved, so only the tables were made again. The rebuilt counts of cuts per play equal the ones from the sample run.
- **One check failed at first:** the chance for angle. The check counted any cut within 0.2 s, while the test matches one to one. I changed the check, not the test.
- **Angle's cuts got a weaker check** than path and speed: no cut added, removed or moved a little fits better.

<<CHECKS>>
