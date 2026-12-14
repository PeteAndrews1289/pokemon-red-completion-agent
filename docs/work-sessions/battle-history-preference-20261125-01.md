# Battle history and the attack-or-switch decision

On 56 decisive reserved turns, the preference using recent damage, enemy recovery and repeat counts chose the better branch 24 times. The otherwise identical current-state model chose it 24 times. The confirmed fresh Hall is 54:10:39.

## Matched training and reserved power-ons

Both models used exactly the same 26 decisive TRAIN comparisons, drawn from 19 cartridge openings and 6 independent power-ons. Attacking was preferable in 9, switching in 17, and the choice changed the winner in 8. The deployed move and switch heads stayed frozen. A teacher changed one legal decision in the paired practice branches and the incumbent played the rest of each fight.

The current-state model saw health, move stock, levels and offensive matchup. The history model also saw the last exchange’s HP loss, positive opponent HP changes over three decisions and how often this party member had already switched to the proposed target. Both models used the same regularization, zero score threshold and weighting by origin and opening. A pair in which only one branch won had eight times the weight of a speed difference between two wins. Both-loss pairs were retained in the cost ledger and excluded from the fit.

The six reserved power-ons had independently selected boot timings. Their practice scenarios included swapped party members and changed enemy HP. They were separate from the fitting roots. The two models disagreed on 0 decisive turns. Adding history corrected 0 choices and introduced 0 mistakes. Keeping every proposed switch would have chosen the better branch in 24 of 56. Several decision points can come from one fight.

## Whole-fight results

| Panel | Eligible openings | Incumbent wins | Current-state wins | History wins | Incumbent wins lost with history | History time saved on shared wins |
|---|---:|---:|---:|---:|---:|---:|
| Fresh practice origins | 42 | 26 | 26 | 26 | 0 | 0:00:00 |
| Previously unused historical opening | 1 | 1 | 1 | 1 | 0 | unavailable |
| Later campaign openings | 11 | 9 | 9 | 9 | 0 | 0:00:00 |
| Earlier campaign openings | 13 | 7 | 7 | 7 | 0 | 0:00:00 |

144 practice battles were enrolled on the six reserved origins. The native three-way test includes all openings where the incumbent reached an eligible repeat decision. Times compare wins both policies earned at the cartridge clock.

The archived campaign comparison had 17 incumbent wins, 17 current-state wins and 17 history wins. Earlier and later Red campaign panels are retention evidence from prior studies. Previously unused October continuations furnished one additional eligible opening and shared an underlying lineage. The fresh randomized starts were practice starts. All seed and scope distinctions are preserved in the evidence.


The continuous history score ranked an attack-favoring reserved turn above a switch-favoring turn in 68.1% of pairwise comparisons, versus 66.5% with current state alone. These scores came from the frozen models. The small difference did not improve their actual choices at the declared threshold.

## Was the model simply too reluctant to attack?

Neither of the first two fitted policies selected an attack on its own 26 decisive TRAIN examples. A separate TRAIN-only scaling check withheld each of the six power-ons in turn and fitted the same ridge objective on the other five. Normalizing feature sizes let it choose 13 attacks. It chose the better branch 12 times out of 26, compared with 17 for always keeping the switch. Its attack choices rescued 0 losses and cost 2 established victories. It failed its declared admission check. Those six diagnostic fits did not become player candidates.


The sixth preselected boot timing exceeded the capture helper’s 50,000-frame allowance. The same timing was retried with 55,000 frames, using the same party, map, battle and controller checks. The failed block and the completed retry both remain in the ledger.

## The earlier Gloom decision

On the exact previously losing Lorelei turn, visible enemy recovery in the previous three exchanges was 29% of maximum HP. The current-state score was -0.348; the history score was -0.526. The model attacks only above zero. Choosing Cut on this turn in the earlier single-change replay turned a win into a defeat.

## Original-seed cost and isolated decisions

The five actual Lorelei defeats on the record cartridge cost 4:13:28 inside the fights and included 207 voluntary switches. Gloom and Arbok switched directly between one another against Slowbro 148 times in losing fights and 367 times in winning fights. The offline frozen-history scan flagged 0 of 156 apparent repeat choices across 161 trainer episode records.

The diagnostic replay enrolled the end segments from all five losses and the first five wins. It reproduced 10 of 10 control cartridges. Each changed branch forced one attack and then restored normal control. The two tests exercised 8 distinct first choices. They rescued 1 losing openings.

| Diagnostic choice | Tested | Losses rescued | Wins lost | Time saved on shared wins |
|---|---:|---:|---:|---:|
| First eligible repeat | 8 | 1 | 2 | 0:04:18 |
| First eligible repeat after enemy recovery | 2 | 0 | 0 | −0:00:33 |

The diagnostic timings cover the saved closing stretch. Choices that coincide across both tests share the physical replay. These results provide no extra independent seed credit.

## Which teammate to switch to

The exploratory target test screened 34 distinct authentic campaign cartridges. On the first repeated switch with more than one legal scored reserve, it selected the incumbent model’s highest-ranked remaining teammate once. 24 of 24 changed branches reproduced the full prefix. The alternative rescued 2 defeats, cost 3 established wins, and saved 0:00:45 across shared victories. 0 branches remained unresolved after extended replays. This is a diagnostic use of the existing target scores. The results were never used to fit the two history candidates.

In the separate attack experiment, the three reversals all came from Gloom using Cut against Slowbro. Slowbro had 65 of 175 HP in the rescued fight and 17 and 11 HP in the two lost wins. The previous exchange showed zero party damage and the three-exchange window showed zero recovery in all three. These measured contrasts do not identify a universal HP threshold for using Cut.

The older postgame cartridge had a saturated timer. Its account includes victories, defeats and worker wall time; no in-game duration is available. The first replay diverged on decision 33 when the newer player reserved a move for the Champion. The legacy-only replay restored the historical legal move set for every arm, using the October player source as evidence. Modern campaign comparisons kept their normal behavior.

## Decision and costs

Campaign admission: False. The archive contains 607 battle-arm result receipts across 9 worker blocks. One additional legacy arm stopped at startup before it could write an individual result. Its native error and cost, plus the first failed long-boot setup, are retained. Workers used 0:17:29 wall in total. The established fresh benchmark took 1:47:23 wall. The parked solo hash was verified.

Train the switch head to choose among multiple legal teammates. Start from comparable TRAIN turns with at least two reserves, replay each plausible target and staying in, and label whole-fight wins before in-game time. Include the native rescue and both broken wins as retention checks. Expand to room entry and the next trainer only after the new rule keeps established wins and helps on independent seeds.

Next session: allow 60–90 minutes for the first comparison. Reassess at the first lost established win. Use Astra High for interpreting native decisions and Fast for mechanical trace indexing.

Roadmap percentages: execution 100%, choices 75%, learning 87.5%, integration 62.5%, delivery 16.7%, transfer 0%. Each changed by zero percentage points.

[Dashboard](http://127.0.0.1:8840/giovanni-practice.html#battle-history) · [Portable evidence](../evidence/battle-history-preference-20261125-01.json)
