# Layer 4, combine to games: does a player move in the combine the way he moves in games? (2026-12-23)

Test only. 301 development players who are in both (WR 64, TE 23, DB 70, EDGE 19, DL 56, OL 69), 8,733 pairs. The same players, rules and score as question 5 of the angle test.

## Plain answer
**It doesn't work.** From his layer 4 types, you can't tell which game player a combine player is.
- **How often he uses each type (main 1):** closer to himself than to another player 50.9% of the time (47.8 to 54.1). 50% is chance.
- **How he does them (main 2):** 52.0% (49.2 to 55.1). Not clear either.
- **His own game profile is the closest one at his position** in 2.7 and 2.0% of cases. Luck gives 2.7%.

**Does it beat the simple baseline? No.** Top speed, average speed and highest speed-up and slow-down get 53.2% (49.8 to 56.6), which isn't clear either. Adding "how he does them" to the baseline changes nothing (+0.2 points).

**Where does it break? In two places.**
- **Inside games he does match himself:** 65.7 and 74.1%. So the profiles do tell players apart there.
- **Inside the combine the types barely match himself:** 53.9 and 53.0%. That is above chance, but weak. This is the first break.
- **A good part of that is too few pieces.** With as few pieces as half a combine, games also drop to 56.2 and 60.7%. The combine then gets 53.9 and 55.9% (both with at least 3 pieces of a type).
- **The step to games is the second break.** The simple baseline matches well inside the combine (68.0%) and inside games (71.9%), and still only gets 53.2% across. So what is his own in the combine isn't what is his own in games, at least not in these numbers.

**What this test could have missed:** a true score of about 54% would be found 80% of the time. So a big match is ruled out, a small one of 1 to 4 points isn't.

## All rows
{scores}

- **Right pairing beats swapped:** take two players, is the right pairing of combine and game profiles closer than the swapped one? 50% is chance. Row 2 is just above it (50.3 to 59.9). It is the second measure, not the main one, and the baseline gets the same.
- Row 8 comes out at 52.68%, exactly the earlier number.
- With two main rows, the stricter 97.5% ranges are 47.1 to 55.0 and 48.7 to 55.7.

![](scores.png)

**Players shuffled (row 9)**

{shuffled}

Row 2 is higher than most shuffles, but not clearly: the 95% range above includes 50.

**Differences, points**

{differences}

## Is there anything to match?
{inside}

**The same with at least 3 pieces of a type instead of 10** (added after the scores, only to explain the break)

{few}

- Half of a player's drills leaves only 0 to 1.4 types with 10 pieces, so row 2 inside the combine hardly tests anything with the first rule. With 3 pieces there are 4 to 9 types.

## By position
{position}

**DL is the only position that seems to match, and most of that is the kind of lineman.** DL mixes DT, DE and NT. Against players with the same listed position it isn't clear for either main row (added after the scores):

{listed}

With six positions and several rows, one that stands out by luck wouldn't be strange.

## Checks
{checks}

- **How often (row 1) never gets above chance,** in any check.
- **How he does them (row 2) is just above 50 in three checks:** only until the throw, without slow frames, and with moved pieces (50.2 to 51.0 at the low end). The main run and noise aren't. So there may be a small match of 2 to 4 points. It is no bigger than the baseline's.
- Year groups apart change nothing. 2025 has few pairs.
- **Which types carry it, and two random halves of the players:** not reported as a result, because no main row clearly beats 50%. The numbers are in `tables/parts.csv` and `tables/random_halves.csv`.

## Six random players
One drawn at random per position, not picked by score.

![](six_players.png)

## What is shaky
- **Inside games may partly show his team or role.** His team and job are the same in both halves. So 66 and 74% is not pure style, and the gap to the combine may look bigger than it is.
- **The combine has few pieces:** about 160 to 250 per player, against 720 to 780 in games. After splitting by type and drill little is left.
- **Combine halves have different drills, game halves have the same kinds of plays.** That makes the combine harder.
- **"Usual at that moment" is rough in games.** It knows the time, the throw and a WR's route, but not the job of the other positions.
- **TE and EDGE have 23 and 19 players,** and count as much as the others. Their ranges are wide.
- **The weights come from games only,** as in the earlier test. A number that is steady in games but luck in the combine counts fully.
- The 18 types were made from these players too. That can't help one player match himself.

## Checks of the code
- The pieces equal the saved v1.0 ones for every play and rep (type, average speed, jump mark).
- On made-up data the score equals the earlier test's own function, and planted players are found.
- Rows 1 and 2 were worked out again with separate, plain code: the same at all six positions (`tables/second_calculation.csv`).
- The sample run and the "how small an effect" run printed no real scores.

## Choices not in the request
- **Usual, combine:** other players on the same drill and year group (at least 8), else all years: 0 to 8% of pieces by position. In row 2 the same per type: 2 to 25%, most for TE and EDGE. Under 3 others in all years: left out (1% or less).
- **Usual, games:** steps of 0.4 s, 6 s and later together. Cells with under 8 others drop the route first, then the time.
- **The 10-piece rule** counts pieces on the drills both players ran, so it is applied to each pair. That leaves 5 to 8 types per pair.
- **Averages:** drills count the same in rows 1, 5 and 6. In rows 2 and 4 the pieces of the shared drills are put together.
- **Features** are on the scale used to make the types. In rows 3 and 7b both parts count the same.
- **Row 4:** the types are put in 6 groups by their middle net speed change (-0.4 or less, between, +0.4 or more yd/s) and net turn (under or over 22°), plus still. That is 49 pairs: how often b comes after a, against what is usual after a.
- **Row 5** is per play, against plays of the same length in seconds (and route for WR), or the same drill.
- **Row 6** leaves out still pieces.
- **Halves:** 10 splits of games, 20 of drills. Two players need 2 shared drills in each half.
- **Added after the scores:** the 3-piece rows, the thinned games, and the same listed position for DL and OL. None of them changes the main answer.

All numbers are in `tables/`.
