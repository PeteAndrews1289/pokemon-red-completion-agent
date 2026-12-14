# Why two level-42 Silph rival fights ended differently

On December 1 the confirmed 37:38:57 parent supplied a pair of contrasting Silph rival encounters on seed 202611161702301. The final loss began at 23:54:44 and ended at 24:18:30. The next attempt began at 24:19:34 and won at 24:46:12. The entire party entered with identical levels, HP, moves and PP. The two encounters began at different cartridge times and RNG states.

| Observation | Last loss | Win |
| --- | ---: | ---: |
| Blastoise starting HP | 131 | 131 |
| First BubbleBeam damage to Pidgeot | 49 | 105 |
| Attacks to defeat Pidgeot | 3 | 2 |
| Blastoise accuracy stage when Gyarados appeared | −1 | 0 |
| Blastoise HP when Gyarados appeared | 110 | 105 |
| Opponents defeated | 1 of 5 | 5 of 5 |

In the loss, Blastoise kept its place, selected BubbleBeam four times against Gyarados and Tackle twice, then fainted with Gyarados at 38 HP. In the win, Blastoise selected BubbleBeam twice and Tackle four times against Gyarados, then survived to face the next opponent. Two reserves were still standing at victory. Across all 11 parent fights, the frozen policy declined all five Gyarados switch prompts at reduced accuracy. The larger opening hit is observed damage. The logs used here do not identify a cause for that roll.

## Endpoint results

Keep the 37:38:57 parent. Both Gyarados interventions reached the eighth badge in the comparison that reproduced the original route. Both took longer than the parent. Clocks below use the first verified milestone action, including all retries, training, travel and recovery up to that point. The eighth badge is Giovanni in Viridian Gym.

| Original field sequence | Rival defeats, including first loss | Silph liberation | Change at Silph | Viridian Giovanni | Change at Giovanni |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged parent | 10 | 26:36:51 | Reference | 29:24:26 | Reference |
| Switch at reduced accuracy | 11 | 38:02:13 | 11:25:22 slower | 49:05:55 | 19:41:29 slower |
| Prefer a neutral damaging move | 7 | 30:29:57 | 3:53:06 slower | 40:13:54 | 10:49:28 slower |

After the first paid loss, the control's physical cartridge transitions matched the archived parent all the way to Giovanni. The primary treatment recorded 15 failed or unresolved field decisions through Giovanni, the neutral-attack treatment 12 and the control 11, counting the shared first loss. Rival defeats are a subset of those decisions. All arms use frozen weights and the same seed. [Turn-level data, complete retry ledger and receipt hashes](../evidence/silph-rival-level42-20261201.json)

## Controlled test

The parent lost the first rival fight from 19:10:08 to 19:36:09. Replaying that fight supplied its paired field memory and a terminal cartridge image identical to the original at 19:36:09. Three independent emulators started from that paid loss. Each plays on through Silph liberation and the eighth badge at Viridian Gym. The first loss counts in the cumulative cartridge time, and the comparison retains every later loss, healing trip, training action and native stop.

| Arm | Single intervention on Silph 7F against Gyarados |
| --- | --- |
| Parent | Use the confirmed 37:38:57 configuration unchanged. |
| Accuracy reset, primary hypothesis | Accept the free replacement prompt when accuracy has fallen and a screened legal reserve exists. The frozen switch model chooses the reserve. |
| Neutral attack, secondary comparison | Screen resisted or immune ordinary damaging moves when a neutral or stronger ordinary attack is available. The frozen actor ranks the remaining choices. |

All three use the same field and battle weights. The interventions are supplied experimental rules. Neither case adds experience, supplies a replacement item or edits cartridge state. The parent and both alternatives share one development origin. Independent emulator processes isolate execution, while seed transfer requires other origins.

## First observed differences

At 20:07:05 the neutral-attack arm and control began from identical bytes. At battle decision five the control selected BubbleBeam and the treatment selected Tackle against Gyarados at normal accuracy. The accuracy-reset arm first diverged in the rematch beginning at 20:33:06. On decision seven, at −1 accuracy, the control declined the prompt and the treated player switched to party slot six. Both interventions therefore changed an actual decision from the same observed state as their control.

The resumed control and the original uninterrupted parent matched through the rematch ending at 20:32:01. From those same cartridge bytes the menus had different hashes. The original pursued a Fuchsia approach and the resumed player routed toward Silph. This made the concurrent checkpoint control the primary comparison. Two further emulators repeated the paired control and primary treatment from 19:36:09 to assess the reproducibility of the resumed route. All checkpoint costs remain in the experiment.

## Reproducing the original route

The second protocol started one decision earlier at 19:10:08. Each player took the first loss normally and produced exactly the same 19:36:09 cartridge image. The treatment remained dormant until the native collector recorded that loss. The unchanged player then reproduced the original sequence of field choices and before-and-after cartridge states all the way to the eighth badge. This comparison estimates the change to the 37:38:57 parent along its original route.

The primary treatment hit the rival win at 29:26:33 against 24:46:12 for the parent. It liberated Silph at 38:02:13 and earned the Viridian Giovanni badge at 49:05:55. On the same route the parent liberated Silph at 26:36:51 and earned the badge at 29:24:26. The respective penalties were 11:25:22 and 19:41:29. There were eleven rival losses with the change and ten with the parent. From the first loss through Giovanni, the treatment spent 4:12:05 developing the team and 13:46:08 on optional evolution actions. The parent spent 0:28:16 on team development and zero on evolution actions. These categories account for about 17:30 of the 19:41 penalty, including fights and travel performed within those actions.

In the detached comparison, both controls liberated Silph at 34:28:03 and beat Giovanni at 38:21:43 after 22 rival defeats. Both accuracy-reset arms liberated Silph at 33:42:09 with 17 defeats and stopped at 39:24:05 during trainer-battle recovery. A normal continuation from that terminal performed zero further frames and retained the same error. The detached neutral-attack arm recorded 17 defeats and freed Silph at 34:36:46. Its catcher fainted in a subsequent encounter and it stopped at 35:02:58. Neither stop earned a Giovanni time.

The neutral-attack intervention produced the fewest rival defeats in the original field sequence, seven. Its downstream losses of 3:53:06 at Silph and 10:49:28 at Giovanni rule it out for the primary speed parent. There were ten paid worker cases across the experiment, including the first-loss anchor and one recovery attempt. The evidence file includes the separate worker costs, hashes for each rival attempt, both level-42 turn traces and the endpoint cartridge hashes. The time differences describe this development seed and these configurations.

## Roadmap workstreams

| Workstream | Entering | Closing | Change |
| --- | ---: | ---: | ---: |
| Execution and recovery | 100% | 100% | 0 pp |
| Purposeful choices | 75% | 75% | 0 pp |
| Retained learning | 87.5% | 87.5% | 0 pp |
| Integration and throughput | 62.5% | 62.5% | 0 pp |
| Red delivery and reliability | 16.7% | 16.7% | 0 pp |
| Beyond Red | 0% | 0% | 0 pp |

## Candidates for beating 37:38:57

The first route comparison should start just before the Silph Card Key pickup, preserving the parent’s field sequence. At 18:03:11 the benchmark leaves the pickup on Silph 5F at (20, 16), with Blastoise at 92/116 HP, nine Dig PP, 20 BubbleBeam PP and all six party members standing. It returns to the Pokémon Center before challenging the third-floor guard. The frozen parent lacks the previously tested option to continue directly from that pickup. On an older parent the direct route reached the door about 36 minutes earlier and liberated Silph at 29:54:30 versus 30:41:32. The later attempt stopped before the Hall. Only the earlier-parent split is established.

Compare the present parent against offering that one direct route, keeping healing available. Confirm matching cartridge bytes at the pickup and use the unchanged arm to reproduce 26:36:51 at Silph and 29:24:26 at Viridian Giovanni. If the saving survives both, test it from a fresh power-on against 37:38:57 at the Hall.

The second target is the cost of League re-entry. In the confirmed benchmark the player beat Lorelei nine times. It lost three challenge actions against Bruno, three against Agatha and two against Lance. Trace which of those defeats forced the longest repeat stretch and compare one resource or battle choice through the Hall with the existing player. The long optional evolution trips in the rival treatments are valuable signals for screening future offspring. The benchmark itself performed no optional evolution action between the first Silph rival loss and the eighth badge, so removing those trips alone cannot beat it.
