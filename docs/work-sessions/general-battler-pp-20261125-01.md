# Improving the shared trainer battler

On deliberately scarce-PP setups, the new shared move chooser won 19 of 31 validation fights, versus 15 for the incumbent. The status-aware switch rule won five of six new-seed fights versus two for the incumbent, but lost one established gym win. The confirmed fresh original-seed Hall is 54:10:39.

## Which attack to spend

The incumbent damage predictor retains one damaging attack before the final move ranking. The new selector can revisit other legal, nonimmune direct attacks after the policy has chosen to attack. It preserves a move with one or two uses when a better-stocked alternative has at least the same accuracy and priority and is estimated to finish the current opponent. The estimate uses public stats, type matchup and HP. It does not inspect the next opponent. The selector uses no trainer names, move IDs, species IDs, maps or seeds. The learned weights stayed frozen.

| Sample | Matched fights | Incumbent wins | Candidate wins | Previous wins lost |
|---|---:|---:|---:|---:|
| Development | 6 | 0 | 2 | 0 |
| Separate power-ons and a historical winning switch | 22 | 12 | 15 | 0 |
| Additional unseen teams and power-ons | 9 | 3 | 4 | 0 |

Three Golduck fights and one Machoke fight changed from losses to wins. Golem and Kadabra also finished some shared wins faster. The prior winning Gloom switch and final cartridge were reproduced. These paired opportunities deliberately stress scarce PP. Several captures share a lineup or an opening, so the results are counts for this panel and do not estimate a win rate over random play.

The first fixture attempt failed before a battle because a trainer reserve receives full PP when sent out. The first integration passed only the attack already chosen by the damage predictor to the selector and made zero changes across 28 paired controls. Both attempts and their costs are included.

## Ordinary game use

| Seed | Non-League episodes | Flagged | League episodes | Flagged |
|---|---:|---:|---:|---:|
| 202611161702301 | 95 | 0 | 66 | 0 |
| 2823495689976325717 | 55 | 0 | 0 | 0 |
| 4783055551165871470 | 101 | 0 | 30 | 0 |

The retrospective screen examined executed moves. Earlier battle-specific decisions can already have replaced the original proposal. Some field observations also omit the stat-stage context required by this first implementation. The independent effect on the record comes from replaying the policy in the live decision path.

league reached 54:10:39 with 15 League party defeats. The shared choice changed 2 decisions. 22 of 22 segment-end cartridges matched the incumbent.

At the Champion, the general rule chose the same two actions on decisions 2 and 5 before the Champion-specific rule had to make the choice. Every recorded segment ended with the same cartridge as the incumbent. This demonstrates generalization of the decision without an additional timing gain on this seed.

The incumbent took 0:24:55 wall from League entry. The trial took 0:23:56.

## Repeated switches

The second candidate remembers switching from one teammate to another against the same opponent. When the model proposes repeating the switch after little progress, the current teammate has at least one-third HP, and a direct attack can connect, it tries the attack once. Forced replacements and the first switch remain available. It uses the existing move and switch heads.

The original repeat-switch rule won 4 of 11 replays against 6 incumbent wins; 2 established wins were lost.

| Saved opening | Location | Incumbent | Challenger | Changed actions | Archived control reproduced |
|---|---|---|---|---:|---|
| 202611161702301-1 | battles | party_defeated | party_defeated | 1 | True |
| 202611161702301-2 | gym | battle_won | battle_won | 10 | True |
| 202611161702301-3 | battles | battle_won | battle_won | 4 | True |
| 202611161702301-4 | league | party_defeated | party_defeated | 12 | True |
| 202611161702301-5 | league | party_defeated | party_defeated | 4 | True |
| 2823495689976325717-6 | tower-trainers | battle_won | battle_won | 1 | True |
| 4783055551165871470-10 | league | party_defeated | party_defeated | 11 | True |
| 4783055551165871470-11 | league | party_defeated | party_defeated | 7 | True |
| 4783055551165871470-7 | battles | battle_won | battle_won | 1 | True |
| 4783055551165871470-8 | gym | battle_won | party_defeated | 1 | True |
| 4783055551165871470-9 | gym | battle_won | party_defeated | 4 | True |

The sample was selected before replay using public observations and repeated switches. Each replay used the trainer model recorded for that encounter. Four archived episodes originally stopped at 80 decisions. Their extended paired tests allowed up to 240 decisions in the same battle. A capped or failed attempt is reported separately from a native loss.

## Staying in while able to act

The first switch rule lost an established gym win after directing a sleeping Bellsprout to try Cut on decision 26. The revised rule preserves the switch when the active Pokémon is asleep or frozen. The initial rule saved 13:54 in one ordinary fight. The status-aware version took 2:25 longer than the incumbent on that same opening. In a different gym win, the status-aware version saved 21:29.

The status-aware switch rule kept 5 wins versus 6 on the original panel and 5 versus 2 in 6 encounters from previously unused seeds. It lost 0 established wins in the new panel.

| Panel | Actual encounters | Incumbent wins | Revised wins | Old wins lost | Newly won from defeat | Unresolved pairs | Controls reproduced |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original three seeds | 11 | 6 | 5 | 1 | 0 | 0 | 11 |
| Previously unused seeds | 6 | 2 | 5 | 0 | 3 | 0 | 6 |

Four additional campaign seeds were selected before seeing their outcomes. Three yielded eligible saved fights. The rule needed gains on at least two of those seeds as well as reproduced controls and no lost incumbent wins.

| Previously unused seed | Qualifying fights | Changed decisions | Incumbent wins | Trial wins | Time saved across wins both policies earned |
|---|---:|---:|---:|---:|---:|
| 113928734130507170 | 1 | 1 | 1 | 1 | 0:07:11 |
| 3071086659633500210 | 0 | 0 | 0 | 0 | — |
| 477391484754958031 | 2 | 3 | 0 | 1 | 0:00:00 |
| 686691007770248591 | 3 | 21 | 1 | 3 | 0:04:58 |

The revised rule missed the threshold for an original-seed League replay. The incumbent switch policy remains in place.

All attempts remain in the evidence index. Native control reproduction required ordinary story flags for the original model, independent byte-matched capture copies and an enlarged emulator frame allowance on long replays. The decision budget for those retries stayed at 240.

## What did the first changed switch cause?

On the three newly won fights, changing only the first switch won 2 of three. On the regressed gym opening, changing only the first switch ended in victory.

This follow-up selected all four encounters whose win/loss result had changed. Each pair replays the original cartridge and the same trained model, allowing just the first intervention. It tests attribution and earns no additional validation credit.

| Opening | Venue | First intervention | Incumbent | First change only | All eligible changes |
|---|---|---:|---|---|---|
| 477391484754958031-2 | gym | 32 | party_defeated | battle_won | battle_won |
| 4783055551165871470-9 | gym | 35 | battle_won | battle_won | party_defeated |
| 686691007770248591-5 | league | 32 | party_defeated | battle_won | battle_won |
| 686691007770248591-6 | league | 11 | party_defeated | party_defeated | battle_won |

On decision 35 of the regressed gym opening, an awake, full-health Bellsprout tried a direct hit and reduced the opponent from 58 HP to 53. Allowing only that change produced a win in 30:16 in-game versus 1:01:38 for the incumbent. The incumbent switched at that decision and won the fight in 165 decisions. The repeated intervention policy lost in 182. Damage on one turn alone did not predict the battle winner.

## Evidence and next test

All measured workers used 0:34:15 in total. The record remains traceable to a cold start, and the paired replays do not add registrations to a campaign. Each invalid trial also has a cost receipt. No model parameters were fitted.

Train an attack-versus-switch preference on separate TRAIN origins with realistic HP, move stock and repeated switches. Test complete fights, preserve prior wins and check fresh campaign states before changing the default player.

For the next session, allow 60–90 minutes for the first decision. Identify the costly first switch in ordinary TRAIN fights, branch at that exact decision with the trained move and switch heads, and label the result by victory first and in-game time second. Preserve the remaining party HP and PP as additional outcomes. Freeze the preference before testing on unseen teams and seeds. Stop and inspect the first lost control win or failed reproduction before expanding the cohort. Reserve a cold campaign for a faster original-seed League replay. Suggested setup: Astra high for design and adjudication; Fast is useful for mechanical trace indexing.

Roadmap checklist change in percentage points: execution 100% (+0), choices 75% (+0), learning 87.5% (+0), integration 62.5% (+0), delivery 16.7% (+0), transfer 0% (+0).

[Dashboard](http://127.0.0.1:8840/giovanni-practice.html#general-battler) · [Portable evidence](../evidence/general-battler-pp-20261125-01.json)
