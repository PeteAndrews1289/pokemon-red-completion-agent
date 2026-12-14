# League speed and seed transfer

Fastest measured original-seed power-on Hall time is 55:36:58 in-game and 1:57:23 elapsed, with 0 external continuations. The fastest uninterrupted power-on finish is 55:36:58. The entering record was 58:31:21 in-game and 1:57:11 elapsed. The frozen record player earned 4 of eight badges on random seed 3502310244511307628 and stopped at Silph Co at 19:57:25 when its Card Key check rejected a legal Wartortle evolution.

## Fresh power-on runs

| Seed and build | Hall cartridge | Elapsed to Hall | Registrations | External continuations |
|---|---:|---:|---:|---:|
| Original seed, prior record | 58:31:21 | 1:57:11 | 18 | 0 |
| Original seed, One additional Surf against Aerodactyl | 57:40:08 | 1:58:28 | 18 | 1 |
| Original seed, Aerodactyl and verified capture recovery, independent power-on | 55:36:58 | 1:57:23 | 18 | 0 |
| Original seed, Four-Surf reserve and verified capture recovery | 58:31:21 | 1:58:04 | 18 | 0 |

The quickest uninterrupted build used recipe `701d8a1194b4a15f18f542f313cf46178982c86b62439948ef0bb79548e492d4`.

| Cartridge milestone | Entering record | Aerodactyl, one continuation | Aerodactyl, capture recovery | Four-Surf reserve, capture recovery |
|---|---:|---:|---:|---:|
| Sabrina | 30:54:38 | 29:16:21 | 30:54:38 | 30:54:38 |
| Victory Road | 36:20:07 | 36:14:10 | 36:20:07 | 36:20:07 |
| First Lance win | 58:19:20 | 49:57:09 | 48:14:13 | 58:19:20 |
| Hall of Fame | 58:31:21 | 57:40:08 | 55:36:58 | 58:31:21 |

The two continuations from the same Snorlax save matched their first 208 decisions and observed costs. Their first difference came at Lance at 48:31:57. Keeping four Surf finished at 52:38:11. Allowing the extra Surf finished at 57:40:08. On the older Lance checkpoint the ordering was reversed.

The separate capture-recovery build kept the original two throws and used three more to catch Snorlax on its matched checkpoint. Its independent power-on encountered that particular recovery 0 times. [Replication dashboard](http://127.0.0.1:8913/watch).

Elapsed-to-Hall uses the time from recorded launch to the first verified Hall outcome. The worker ledger continues through process exit. For the independent Aerodactyl replication, launch was at 04:36:24 Eastern, the winning outcome was recorded at 06:33:48, and the worker exited at 06:33:50. The native driver logged its own interval separately.

The first fresh validation recorded 15 whole-party League defeats. The independent Aerodactyl replication recorded 16 and the four-Surf replication recorded 16. The previous record recorded 16. Each loss is charged to its run.

## Matched speed tests

| Test | Fork | First new Lance win | Hall or last cartridge | End reason | Worker elapsed |
|---|---:|---:|---:|---|---:|
| One additional Surf against Aerodactyl | 47:47:17 | 48:14:13 | 55:36:58 | timed hall of fame | 0:12:55 |
| Full Restores and the additional Surf | 36:16:10 | 53:06:21 | 57:12:32 | native execution error | 0:34:19 |
| Both Lance changes | 47:47:17 | 48:14:13 | 55:36:58 | timed hall of fame | 0:12:54 |
| Save Surf on the Champion opener after the Aerodactyl change | 48:14:13 | — | 58:44:57 | cartridge comparison bound | 0:11:32 |
| Keep healthy reserves in against Dragonite | 54:50:26 | 56:16:17 | 59:06:02 | cartridge comparison bound | 0:05:18 |
| Prioritize Full Restores at Indigo | 36:16:10 | 53:33:37 | 58:52:06 | cartridge comparison bound | 0:35:50 |
| Shorter training trips and the additional Surf | 25:52:29 | 52:05:19 | 58:33:49 | cartridge comparison bound | 1:27:14 |
| Shorter training trips, immediately before first treatment | 25:52:29 | 53:46:30 | 57:29:26 | timed hall of fame | 1:29:46 |
| Shorter level-43 training trips, earlier fork | 22:35:19 | — | 29:26:23 | native execution error | 0:15:59 |

Every comparison used the recorded cartridge and search context at its fork. The Champion-opening comparison forked from the Aerodactyl branch. A branch passing the time limit stopped at its next released checkpoint. Those endpoints are lower bounds on its possible Hall time.

The level-69 Blastoise spent Surf from four PP to three to knock out a full-health Aerodactyl. On that visit it beat Lance at 48:14:13 but reached the Champion at 27 HP and lost. The Aerodactyl checkpoint route returned to the Champion four times and won at 55:36:58. Adding the Dragonite switch restriction produced the same Hall clock.

At the matched 25:52:33 training choice the original 64 fights ended at 27:49:02 and the short 16 fights ended at 26:28:51, saving 1:20:11 immediately. The earlier-fork training arm also encountered a protected-catcher failure. Its released-state retry and full costs are retained. An unchanged-recipe short replay reproduced the earlier fork’s initial action and cost divergence from the historic power-on run.

## Random-seed transfer

The frozen record player earned 4 of eight badges on random seed 3502310244511307628 and stopped at Silph Co at 19:57:25 when its Card Key check rejected a legal Wartortle evolution. Worker elapsed was 0:43:43. This was one precommitted OS-random draw with 49 additional boot frames. The post-starter save and observed starter identity differed from the original seed. The model and support were frozen at the entering record build. No held-out example was used to fit or retune the player.

| Milestone | Random seed cartridge | Original record cartridge |
|---|---:|---:|
| defeat brock | 1:55:55 | 1:57:44 |
| defeat misty | 4:41:09 | 6:08:52 |
| defeat surge | 13:12:31 | 9:46:47 |
| defeat erika | 16:01:43 | 14:43:27 |
| rescue fuji | 18:26:50 | 17:30:47 |
| obtain surf | Unreached | 32:44:59 |
| defeat sabrina | Unreached | 30:54:38 |
| defeat koga | Unreached | 33:44:55 |
| defeat blaine | Unreached | 34:24:50 |
| defeat giovanni | Unreached | 34:50:11 |
| cross victory road | Unreached | 36:20:07 |
| defeat agatha | Unreached | 43:05:59 |
| defeat lance | Unreached | 58:19:20 |
| enter hall of fame | Unreached | 58:31:21 |

Last native evidence: learned Silph Card Key handoff failed preservation

After its protected-catcher stop at 29:26:23, the short-training branch resumed once from its own released cartridge. The continuation ended at 52:38:11 (timed hall of fame), with 245 additional decisions. Both worker costs are in the ledger.

The Silph Rocket lost and Wartortle evolved into Blastoise at level 36. A repeat of the original checker rejected two out of 14 conditions. It expected the pre-battle party species and pre-battle Pokédex to survive the fight unchanged. A one-decision replay checked the evolution against the cartridge evolution table, retained specimen identities, verified the Card Key pickup, and produced the identical terminal save. The original frozen run still ends at four badges.

## Interpretation

At 22:36:39, the same cartridge state, policy weights and selection seed produced two different routes. The only changed numerical menu input was budget.seconds, the fraction of wall budget left. Swapping 0.761659 for 0.744285 in the frozen model changed its choice from a 64-fight trip to advancing the story. The four-way replay reproduced the complete score vector under both recorded histories. This proves a wall-time-dependent route choice on this seed. All three fresh builds launched the headless adapter with watch=False and speed=None, which resolves to the same uncapped PyBoy speed setting of 0. Effective throughput can still vary. A fixed 1.0× run remains a separate measurement.

The two option rankings crossed at 0.754494 in a bounded offline sweep. Substituting the actual remaining-frame fraction (0.998392) chose the longer training trip at this particular menu. A deterministic scoring feature therefore needs an end-to-end speed comparison as well as a repeatability check.

The first fresh worker ran for 1:05:59 before its protected capture stop. The gap from its recorded exit to the continuation launch was 0:06:00. Both are included in the campaign elapsed-to-Hall time.

The fresh Aerodactyl build and the early short-training branch reached the identical Snorlax encounter at 29:26:23. Both took a 55-fight training trip starting at level 40. Neither took the level-43 trip that the 16-fight rule changes before this stop. The 52:38:11 Hall therefore does not establish a benefit from cutting that trip. Our Kadabra fainted on entry, leaving Snorlax alive at 128 HP. The external continuation caught Snorlax from the exact paid state.

The entering record won the first Silph rival fight after its long training trip, at 28:35:11. After the shorter trip the team lost three times before winning at 29:04:37. Those paid rematches explain why the immediate 1:20:11 saving did not survive to the rival victory.

After cutting the matched training trip from 64 fights to 16, Sabrina fell at 30:52:35 on the combined branch, compared with 30:54:38 on the record. The separate early-fork continuation reached the Hall at 52:38:11. From immediately before the training change, the training-only route ended at 57:29:26 (timed hall of fame), and the combined route ended at 58:33:49 (cartridge comparison bound).

The entering record spent 3:47:36 across nine losses to the Silph rival. In a two-encounter replay from the first encounter, giving level-13 Rattata the free switch against Gyarados added 1:07 to the first loss and 1:42 to the second. Its first Thunderbolt reduced the displayed opposing HP from 126 to 115. On the next encounter it fainted before its attack executed. The comparison retained native losses, menus, switches, and both versions of the supplied switch rule.

The successful Aerodactyl change still left three losing Champion visits. Two ended against Gyarados and one against Alakazam. On the first visit, Blastoise had 27 HP, three Surf and one Dig, with four Revives and zero healing items. Buying extra Full Restores in the tested shopping order did not improve the Hall time.

## Paid workers

| Worker | Elapsed | Exit code |
|---|---:|---:|
| aero-case | 0:12:55 | 0 |
| aeromed-case | 0:34:19 | 1 |
| both-case | 0:12:54 | 0 |
| capture-settlement-probe | 0:01:22 | 0 |
| champ-case | 0:11:32 | 0 |
| dose16-probe | 0:02:25 | 0 |
| dose64-probe | 0:03:00 | 0 |
| dragon-case | 0:05:18 | 0 |
| fresh-capture | 1:57:26 | 0 |
| medicine-case | 0:35:50 | 0 |
| mixed-case | 1:27:14 | 0 |
| prep-control | 0:05:24 | 0 |
| prep-tight-case | 1:29:46 | 0 |
| prep16-case | 0:15:59 | 1 |
| prep16-retry | 0:48:04 | 0 |
| qualification-finish-winner | 0:01:35 | 0 |
| qualification-opening | 0:01:12 | 0 |
| qualification-resume | 0:01:02 | 0 |
| random-seed | 0:43:43 | 0 |
| rival-control-probe | 0:02:32 | 0 |
| rival-electric-probe | 0:02:36 | 0 |
| rival-electric-tracked-probe | 0:02:34 | 0 |
| transfer-evolution-probe | 0:01:09 | 0 |
| transfer-handoff-probe | 0:01:08 | 0 |
| reserve-qualification-finish-winner | 0:01:03 | 0 |
| reserve-qualification-opening | 0:01:05 | 0 |
| reserve-qualification-resume | 0:00:58 | 0 |
| reserve-qualification-static | 0:01:22 | 0 |

Checkpoint tests, local replays and qualification workers used 6:24:20 combined worker time. Fresh runs are listed separately. Overlapping work makes the worker sum different from elapsed session time. Automatic recoveries, battle losses and retries remain in the underlying receipts. The parked solo save matched its archived hash.

## Next investigation

Keep both Lance reserve settings as controls on their earned parties. Test a cartridge-frame-based time feature for model decisions at the 22:36:39 fork while keeping the real host time limit enforced. Compare training, rematches and the paid Hall clock across two power-ons at different execution speeds. At the first Silph rival loss, test whether taking the next earned team-training opportunity earlier reduces the nine paid rematches. Compare against the same released state through Sabrina, then through the Hall on the winning original-seed recipe. For transfer, qualify the Card Key evolution check on an unchanged-species encounter and an independently drawn seed.

[Study dashboard](http://127.0.0.1:8840/league-speed-transfer-20261123.html) · [Original-seed fresh run](http://127.0.0.1:8911/watch)
