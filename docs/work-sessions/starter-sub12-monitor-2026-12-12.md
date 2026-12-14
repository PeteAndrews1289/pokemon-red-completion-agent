# Where the starter lost time on December 12

The best fresh Hall remains **15:38:15.28**. The fastest fresh Indigo deposit and SAVE ended at **14:36:04.52**. The clock there still excludes the entire League. The four primary runs all stopped at the same roster check. No sub-12 finish, model fit, registration gain or transfer credit.

[Live monitor](http://127.0.0.1:8840/) · [Results and splits](http://127.0.0.1:8840/starter-sub12.html)

## Six lanes, all retries counted

| Lane | Run | Cartridge | Reset debits | Charged | End | Levels earned after fainting |
|---|---|---:|---:|---:|---|---|
| 0 | Earlier Lance offer · fresh | 14:31:09.55 | 0:24:33.30 | **14:55:42.85** | PC stop | 24, 37, 49, 57 |
| 1 | Record route · fresh | 14:52:30.73 | 0:16:15.35 | **15:08:46.08** | PC stop | 24, 37, 40, 49, 58 |
| 2 | Muk anti-stall · fresh | 14:19:25.43 | 0:16:39.08 | **14:36:04.52** | PC stop | 24, 37, 40, 56, 59 |
| 3 | Paired one-turn attacks · paid | 18:40:38.38 | 1:14:55.87 | **19:59:57.83** | Hall | 32, 38, 41, 51, 60, 65, 70 |
| 4 | Independent control · paid | 17:55:43.73 | 1:02:43.83 | **19:02:51.15** | Hall | 32, 38, 41, 51, 60, 63, 68 |
| 5 | Earlier Koga refill · fresh | 14:31:09.55 | 0:24:33.30 | **14:55:42.85** | PC stop | 24, 37, 49, 57 |

The primary seed was 202611161702301. Every primary had a blank power-on. The paired tests share the second seed 8072341931219682424 and a 60-frame title delay. Each paid continuation includes its own failed Erika attempt through 6:23:49.78. Reset debits in the table are already included in the total. The paid totals additionally include the failed stop, native save rollback and reboot. Each level in the last column is three above a recorded faint level. Only the starter fought. The parked save still matches its original checksum.

## What carried forward

**Koga.** Lanes 1 and 2 entered the same fight at 7:52:22.92 with identical state hashes. The first three input observations matched. After Dig spent PP without progress and Muk raised evasion, a supplied rule changed the third decision to Body Slam. That turn did no damage. The subsequent battle changed and lane 2 won with 73 HP. The control fainted and needed 1:16:55.83 of training. This is one matched seed. The change has no fresh Hall result.

| Charged split | Control | Anti-stall | Time ahead |
|---|---:|---:|---:|
| Koga | 9:46:09.62 | 7:59:27.58 | 1:46:42.03 |
| Strength, same map and objectives | 10:16:36.62 | 8:56:34.28 | 1:20:02.33 |
| Sabrina | 11:25:46.48 | 10:05:56.25 | 1:19:50.23 |
| Earth Badge | 12:32:50.78 | 11:10:05.23 | 1:22:45.55 |
| Indigo lobby | 14:58:14.00 | 14:25:32.43 | 0:32:41.57 |
| PC and SAVE | 15:08:46.08 | 14:36:04.52 | 0:32:41.57 |

**Silph.** Lane 5 beat Koga in 7:17:47.83 but arrived underleveled for the rival. Against Alakazam at level 45, Surf and Body Slam were both estimated to take two hits. The estimated damage was 58% versus 90%. Surf left 42 HP, Blastoise took 48 damage, and Venusaur finished it. The failed attempt and return to the rematch took 2:09:11.78. Training accounted for 1:48:28.22. At level 49 Body Slam knocked out Alakazam immediately. Lane 2 also cleared this battle at a lower level. Compare the cost of reaching this threshold through story fights before paying for extra training.

**League entry.** Oddish was deposited correctly. Each fresh PC action and SAVE cost 1:20.62. Separate readbacks found the original starter in the party and level-13 Oddish in box 1. The save checksums passed. A generic party check treated the helper as missing. Even a temporary loan fails when the checkpoint exporter demands its return. The offline candidate checked both individuals and produced the correct one-member active roster and storage count. It rejected missing, duplicated or changed identities. No live checkpoint was released. A future paid continuation must inherit the full stopped clock, the 251-tick SRAM rollback and actual reboot. The earlier Lance test never reached its decision.

**Route 22 on lane 2.** The 1:22:45.55 lead at the Earth Badge shrank to 0:32:41.57 at the PC. The starter fainted at 53, reached 56, fainted again and earned 59. Those 102 training wins cost 1:54:55.85. In the rematch, Venusaur took Blastoise from 137 HP to 5. The bag had no healing items. The third attempt won. Test one legal heal in the bag before the rival and count its acquisition cost. The first loss also followed a Surf decision on Alakazam while two physical attacks remained available.

## What failed to transfer

The independent pair matched for the first 267 actions after native Continue. The first changed action was at Silph. The one-turn rule chose Surf over Dig. That branch was 0.20 seconds ahead immediately afterward but 1:01.25 behind at Indigo. It finished **57:06.68 slower**. The control lost to Bruno, Lorelei and Lance. The alternative lost to Lorelei and twice to Lance. Its 352 training wins after Indigo took 3:52:14.68, versus 320 in 3:07:11.28 for the control. Keep the broad rule experimental. This pair cannot establish that one specific move caused all later losses.

## Tests in priority order

1. **Protect the League handoff.** Preserve both identities and the native SAVE, then prove the active party, stored helper and correct League menu across the first checkpoint export and renewal. Reject missing storage, a different starter or an unearned objective. Require a live Hall before recording any new time.
2. **Route 22.** At 3 HP on Alakazam the damage shortlist contained only Dig, with 13 PP each on Body Slam and Strength. Across that action Blastoise lost 95 HP and Alakazam went to 12 HP. The finishing check only covers the final opponent and the tactical comparator skips a charged move. A cold screen found 16 flags in 945 logged attacks, 12 distinct observations after removing overlaps. Test a direct finish when the damage floor exceeds current HP and no move restriction intervenes. Include speed, recovery and PP costs. Measure through the next badge or Hall.
3. **Bruno and Lance.** On lane 4 Surf had 3 PP after Onix. The Champion reserve blocked it against Hitmonchan despite a one-hit estimate versus three with Strength. The starter fainted in two hits. Test a reserve exception with a measured remaining PP budget through the Champion. Against Dragonair, the paid runs attacked at 8 and 37 HP with Full Restores available. The frozen model chose recovery on both held inputs when offered. It also chose recovery on the lane 3 full-health control with low PP. Distinguish item effects from Center healing before enabling it.
4. **Training.** Route 15 yielded 235.7 XP/min on lane 5 after Silph. Six sessions ended on status. Body Slam was legal in all 94 fights and never opened one. The control won 31 in one attack with it. Among 47 matched species and levels, Dig and Mega Punch fights took 37:21.52 versus a comparison estimate of 12:40.12 using repeated control means. The Mansion later yielded 539.9 XP/min at a higher level. Its current offer requires eight badges and a Route 22 recovery. Test the same Silph origin and target with full travel, healing, PP and return costs.
5. **Early route.** At Misty, Water Gun with eight PP could finish a two-HP Starmie on a landed hit. Mega Punch spent PP without damage and a faint followed, requiring 20:05.62 of training. On Routes 24 and 25, nine high-health Center trips through the walk back took 13:38.13. The other seed had six such trips costing 9:49.23. Continuing was available. Test a PP-aware threshold before treating any of that time as avoidable.
6. **Elixir.** Lane 1 spent 25:01.83 between Giovanni and the Route 22 fight versus 2:32.30 on lane 5. The slower route collected an Elixir. The record used it after Lorelei to raise Surf from 4 to 14 and Dig from 4 to 10. The earlier December 11 pickup reached Fuji with the item and Poké Flute, but the marker expected map 148 instead of 149. Including both attempts cost 40.68 seconds more than its comparison through Fuji. Verify the corrected marker and follow the held item through the Hall.

These opportunities overlap. Their times cannot be added. Preserve every failed attempt and distinguish a development rule, a frozen model prediction and actual cartridge play.

[Signed monitor evidence](../evidence/starter-sub12-monitor-20261212.json)
