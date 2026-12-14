# Where the next three hours can change the run

December 13, 2026 · Starter-only Pokémon Red · Primary seed 202611161702301

**R45 remains the fastest verified power-on Hall at 15:19:41.47.** The next milestone I would target is a charged sub-15 Hall. To go below 12 hours, the player also needs to reach Indigo much earlier. The two tasks should run in parallel.

[Dashboard](http://127.0.0.1:8840/starter-sub12.html) · [Evidence and run totals](../evidence/starter-sub12-reflection-20261213.json) · [Latest trial details](starter-sub12-pp-2026-12-13.md)

## Where we stand

The December 5 power-on benchmark was 28:25:32.58 under the earlier study rules. The current starter-only result is 13:05:51.11 quicker. Recent gains have slowed. R13, R18, R21 and R25 all finished in 15:19:43.47. R45 matched their first 822 actions by terminal hash and charged clock. Strength finished a 44 HP Venusaur two seconds faster than Dig. There is little left to gain on that specific fight.

I checked the five signed primary series from December 12–13. They cover 45 power-ons, 36 Halls and nine charged stops. Median finish time was 17:19:00.58. All 21 primary attempts in the last two series finished. The 35 paid continuations stay separate. The latest independent draw stopped at Rock Tunnel at 4:46:23.40. Level 34 is owed. It cannot retry before earning those levels.

All 36 Halls used the starter alone, recorded zero state loads, and met the recorded three-level targets. This is a comparison of related experiments on one seed. Thirty-two finishes share R45’s first 327 actions. A duplicated opening adds cost but gives little new information about the early game. The nine stops remain in the underlying ledgers and outside the following finisher comparisons. This review added no gameplay, model fit or registration.

## The time budget

R45 took 15:11:01.22 on the retained clock and 0:08:40.25 in reset charges. All rows below already include the relevant charges.

| R45 time use | Charged | What it means |
|---|---:|---|
| Story actions | 9:03:09.90 | 2:24:11.82 in recorded battle intervals. The other 6:38:58.08 includes movement, menus, dialogue and unclassified time. |
| Required post-faint training | 2:33:53.73 | Four losses. The courses are compulsory once a loss occurs. |
| Optional XP courses | 1:33:08.02 | Three before Brock, one before Misty and one before the Earth Badge. |
| Everything else | 2:09:29.82 | Includes healing, control recovery, supplies, PC work, failed actions, startup and other preparation. |
| **Total** | **15:19:41.47** | **3:19:41.48 to strictly under 12 at 60 ticks per second.** |

R45 tied the smallest XP-course total across all 36 finishes, 4:07:01.75. The median was 5:44:37.02. Of R45’s XP time, 1:49:32.32 fell in measured battle intervals. The other 2:17:29.43 includes seeking encounters, movement, care and time outside those intervals. Separate them in the next training comparison. Faster fights alone have limited reach.

### What eliminating losses could buy

| Contiguous R45 sequence | Charged time | Next test |
|---|---:|---|
| Erika defeat through recovery | 0:25:59.93 | Change the opening against Victreebel and inspect sleep, attack order and HP. |
| Route 22 defeat through recovery | 0:59:33.88 | Protect HP against Gyarados and Alakazam before facing Venusaur. |
| Two Lorelei defeats through recovery | 1:38:09.65 | Test the first Lapras medicine decision and count any later rematches. |

These three non-overlapping windows include the failed actions, immediate care, training and control recovery. They overlap the time-use table. Together they cost 3:03:43.47. Subtracting them while keeping every other action unchanged leaves **12:15:58.00**. That arithmetic also gives the starter credit for experience it would no longer have earned. It is an optimistic diagnostic, never a valid finish.

## Why earlier splits keep disappearing

| Run | Indigo | Level | Lobby to Hall | Hall |
|---|---:|---:|---:|---:|
| R20 and R35 | 12:33:18.92 | 55 | 6:07:39.25 | 18:40:58.17 |
| R45 | 13:02:09.42 | 56 | 2:17:32.05 | 15:19:41.47 |
| R50 | 13:15:57.47 | 54 | 3:17:11.55 | 16:33:09.02 |
| R15 | 15:33:03.78 | 62 | 0:38:19.23 | 16:11:23.02 |

R15 entered the League at level 62 following three Route 22 defeats. It was the only finisher to win both Lorelei and the Champion on the first attempt. R20 and R35 reached the lobby first and lost their advantage. The fastest observed approach plus the fastest observed final leg still totals **13:11:38.15**. The levels and inventories belong to different saves. Even matching that final leg requires arrival by **11:21:40.75**. A practical planning budget is 11:15 to Indigo and less than 45 minutes afterwards. Neither split is guaranteed together.

## Which battles deserve attention

Counts are per finished campaign. A rematch following a later League loss counts only if the starter actually lost that battle. Distinct starts use the hash of the initial battle state. Several policies can act differently from one state.

| Fight | First-attempt wins | Distinct starts | Total defeats | Pattern on first losses |
|---|---:|---:|---:|---|
| Erika | 0/36 | 5 | 44 | All 36 ended against Victreebel. |
| Sabrina | 35/36 | 13 | 1 | The sole loss was on the direct Silph route. |
| Route 22 rival | 7/36 | 17 | 49 | Venusaur ended 25, Alakazam four. |
| Lorelei | 13/36 | 22 | 34 | All 23 ended against Lapras. |
| Champion | 13/36 | 28 | 37 | Venusaur ended 13, Gyarados five, Arcanine three, Rhydon and Alakazam one each. |

**Lorelei.** The existing rule checks for paralysis and at most one-third HP. Those conditions occurred on attack decisions in 20 of 23 first losses and five of 13 first wins. In the five wins Lapras had 49–91 HP when the conditions first appeared. R45 had 43/188 HP on turn 21 with Lapras at 220/220 and four Full Restores owned. The rule was disabled. Compare healing with the best immediate finish and the risk of taking the next hit. Include a winning case such as R50 as a regression check. The screen alone does not establish item legality, consumption or a win.

**Route 22.** Every first win opened against Venusaur with Body Slam and at least 132 HP. Those seven wins came from three distinct winning starts. Body Slam also lost, and R34 lost at 132 HP. At the same opening battle snapshot R39 and R50 won. R45 arrived with only 76 HP, used Strength and fainted with all four moves still stocked. Track the HP carried out of the previous two opponents. Treat 132 as an observation, never a fixed cutoff.

**Champion.** Keep the pre-Bruno Elixir on R45. R42 delayed it and lost 12.58 seconds against its matching R13 control. In the last block, one Surf cleared Rhydon in all 14 observed Surf openings. With only Strength it took six, seven or nine attacks. The last-Surf option changed one of 352 recorded decisions offline. Test it on R51 and count any HP cost against Pidgeot. R45 already beat the Champion first try.

## Two ways to change the route

**Start with a real early choice.** All 36 finishers match the first 54 actions. Before Brock the player trained from level 6 to 9, 9 to 12 and 12 to 14. That took 47 fights and 53:40.62 of the 1:19:13.43 opening. Five returns were triggered by party HP below half and one by unavailable backup attacks. A return trigger alone cannot establish waste. At level 12 the player scored training 5.3891 versus 5.3714 for continuing toward Pewter. Test leaving at 12 with the same first two courses. The immediate stake is 22:09.13. Measure through Misty and Erika, including any catches, care or extra levels needed later. Retain the original level-14 path as control.

**Finish local business when the next battle is viable.** At Silph 11F the player scored travel toward Cinnabar 4.8544 versus Giovanni 4.8346. Both choices encoded zero travel effort. The selected trip, a heal and the return took 28:49.75 without another completed objective, level or recorded battle interval. It did restore HP and PP. A local step’s effort can miss what it will cost to come back.

R15 tested Giovanni directly from the same state with a supplied single option. It was 29:42.57 ahead through Giovanni. Venomoth then paralyzed Blastoise during Sabrina’s fight. Against Alakazam it attempted Dig seven times, then lost. R15 finished 51:41.55 behind R45. In an isolated check, R31’s later paralysis response changed all seven recorded Dig proposals to Body Slam and left R45’s Sabrina attacks unchanged. Only the first changed decision can be compared directly. Subsequent turns must be played. This test does not predict the result.

## Next three-hour block

1. **Lapras.** Reuse R45. Check turn 21, item consumption and whether later losses erase the gain. Keep the pre-Bruno Elixir.
2. **Opening.** Compare travel toward Pewter at level 12 with the signed level-14 course. Keep the three-level debt after every faint.
3. **Erika.** Use the original opening for a clean comparison. Test a different response to Victreebel and inspect where sleep first changes the fight. R48’s refill alone failed.
4. **Silph.** Pair R15’s direct challenge with R31’s paralysis response. Check both Sabrina and the Earth Badge before valuing the shortcut.
5. **Route 22.** Test HP preservation before Venusaur on R45, keeping the rest fixed. Check R34 and R39 as contrasting outcomes from one battle start.
6. **Transfer.** Restore an executable training choice for the independent Rock Tunnel stop and verify level 34 before retrying. If that arm is blocked, use the lane for R51’s last-Surf comparison and keep the independent debt open.

Use the existing campaign journals, native saves and signed debits. Stagger full starts behind cheaper comparisons where possible. Reassess after 15 minutes or two equivalent failures. Promote a speed gain only after a complete faster primary power-on Hall with zero helper turns, zero state loads, all training debts satisfied and all retries charged. Keep paid and independent timings separate. No queue release between studies, save editing, storage cleanup or publication.

## What should become a model skill

A useful next training task is choosing between an immediate finish, a heal and preserving a move for a later opponent. A second task is deciding when another XP course is worth the journey. Give the existing learner separate TRAIN examples with varied HP, status, available moves, remaining enemies and realistic return costs. Compare actual outcomes over the next fights and time through recovery. Hold out whole origins. These development runs can identify questions and test a frozen candidate. They cannot provide fitting labels.

This speed study supports the broader aim of autonomous play. The final product still requires a model-directed Hall and 124 eligible registrations on one fresh save. Supplied tactical changes have no learning credit. The independent stop still limits transfer claims.

## Evidence

The [signed reflection](../evidence/starter-sub12-reflection-20261213.json) records the five study hashes, each arm’s shared prefix and times, and the supporting analysis hashes. Source series are [League](../evidence/starter-sub12-league-20261212.json), [Evening](../evidence/starter-sub12-evening-20261212.json), [Night](../evidence/starter-sub12-night-20261212.json), [Combined](../evidence/starter-sub12-combined-20261213.json) and [PP](../evidence/starter-sub12-pp-20261213.json). All clocks use 60 ticks per second. Totals use ticks before rounding. The lane is idle. The parked solo checksum still matches.
