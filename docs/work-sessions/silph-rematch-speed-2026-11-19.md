# Silph rival rematches and route timing

Times are cartridge hours, minutes and seconds from the first verified blackout. Blackout restored health and PP. Each paired copy returned from that same save with the same resources. The direct arm took the first rematch. The other arm executed one highest-scoring ordinary preparation when the rival was first executable, then returned. Both arms included every further loss, route and recovery through the verified victory. The comparison supplied the postloss field choices on TRAIN copies. The battle policy and weights stayed frozen.

| Opening | Unrestricted incumbent | Immediate rematch | Train once | Immediate with route repair |
|---|---:|---:|---:|---:|
| 2047 | 18:28:27 | 10:23:35 (9 attempts) | 10:31:09 (8 attempts) | 2:23:19 (4 attempts) |
| 2153 | 20:30:32 | 1:11:47 (1 attempts) | 21:25:12 (17 attempts) | 5:49:41 (12 attempts) |

Wall-clock minutes from the first-loss receipt to the victory receipt, with concurrent workers: 2047 direct 8.2, train 7.4, repaired direct 3.2; 2153 direct 0.8, train 14.6, repaired direct 9.5.

## Trainee contribution

Preparation preserved the party order on 2047. On 2153 it exchanged the lead Raticate and sixth-slot Blastoise. The first rematch kept this order: Blastoise entered Alakazam at 77/117 HP, versus 117/117 on the untrained winning retry. Training changed XP, party order and game timing together. A separately matched party-order test is needed to attribute the difference.

- Opening 2047 chose Beedrill, level 15 → 16. The trainee received 687 XP and the rest of the party received 1,350. Training took 1:18:46. Separate restoration took 0:00:26. The trainee executed 0 moves on the first rematch and 1 on the winning rematch. Across 8 rematches it executed 4 of 12 attempted moves, with 3 dealing recorded damage and 0 opposing faints on its attacks.
- Opening 2153 chose Beedrill, level 14 → 15. The trainee received 460 XP and the rest of the party received 1,104. Training took 1:23:53. Separate restoration took 0:00:26. The trainee executed 2 moves on the first rematch and 0 on the winning rematch. Across 17 rematches it executed 20 of 34 attempted moves, with 13 dealing recorded damage and 0 opposing faints on its attacks.

## Where the time went

After losing, the unrestricted incumbent spent 6:28:31 training on opening 2047 and 11:29:29 on opening 2153. The archived branches took 145 and 92 other advance-story units respectively. These include productive travel. Counting each one as a goal switch would overstate the waste.

The Silph return used the same 720-repeat delay after each step on the already-open Center-to-elevator walk. The repair caps only that transit at 64. It preserves the original menu, elevator-floor, warp-pad, scripted approach and battle timing.

| Opening | Incumbent return to battle menu | Repaired return | Time saved per trip |
|---|---:|---:|---:|
| 2047 | 0:57:30 | 0:16:26 | 0:41:04 |
| 2153 | 0:57:55 | 0:16:39 | 0:41:16 |

Center entry is also available before a first defeat. A preliminary whole-route trial changed the opening battle and was excluded from the matched result. The final timing trials used incumbent routing up to the authenticated blackout and switched to the repaired source at that boundary. A future campaign using the candidate from launch can therefore diverge earlier.

The route-only 2047 copy also revealed that the Silph rival binding used the generic 80-decision limit. Its last opponent had 10 HP, with one player Pokémon still standing. The development fix asks the existing trainer-specific rule for the allowance (160 for the rival, 80 for ordinary Silph opponents). Its replay matched all 80 previous action and state transitions. The battle then closed as complete after 144 decisions. Opening 2153 completed the shorter route with the old 80-decision limit. Its reported time is for that route-only build.

The 32-repeat pilot missed the rival script on both saves. Applying 64 to the entire route reached the rival one tile off the baseline position. Restricting the shorter waits to the first corridor reproduced the exact baseline tile, trainer, HP, status, PP, cash, inventory, levels, badges and event flags on both openings. The whole-fight comparison also charges any change in retry count caused by different game timing.

## Decision

Retain the verified shorter walk as a development candidate. Keep the incumbent weights. One preparation at one selected venue on two openings cannot identify a general threshold for training. Preserve both matched forks and the excluded diagnostic that trained after the second loss. No campaign launched, no new registrations or fit, and the solo save stayed parked.

Roadmap change was 0 percentage points in all six workstreams. Execution 100%, choices 75%, retained learning 62.5%, integration 62.5%, delivery 16.7%, transfer 0%.

Next, test the route change under unrestricted goal selection on independent Silph rematch copies and measure the next story phase. Compare combat-role and reserve training only from matched earned states.
