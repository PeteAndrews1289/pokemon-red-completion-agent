# Unseen TRAIN parties at Lance

On opening 3217, attacking was faster by 4:27:54. On opening 3373, both branches stopped before victory.

| Opening | Decision | Game time to victory or stop | Blackouts | Blastoise HP / attacking PP at first Champion entry | Hall of Fame game clock |
|---|---|---:|---:|---:|---:|
| 3217 | Model switch | 15:55:02 | 12 | 0 / 0 | 74:49:51 |
| 3217 | Model-ranked attack | 11:27:09 | 10 | 153 / 12 | 70:21:57 |
| 3373 | Model switch | 11:51:23 to stop | 6 | 115 / 8 | — |
| 3373 | Model-ranked attack | 7:41:14 to stop | 5 | 39 / 27 | — |

Within each opening, both copies replayed the same saved state, observation, legal options, control-head inputs and probabilities. The normal branch used the first voluntary switch proposed by the frozen model with a legal scored attack. The comparison branch used the frozen move head’s preferred attack once. The model controlled every later turn. Source checkpoints came from earned Erika victories on separate TRAIN origins.

Times charge every retry, supply stop, healing action and return to the League after the matched decision. The last column is the cumulative cartridge clock on each research copy. Deltas use the raw cartridge ticks before rounding. Earlier checkpoint-building time is included in session costs.

## What happened on the decision turn

Opening 3217 offered 2 earlier contested Lance decisions in the recorded prefix. At the measured menu the model gave switching 86.9% choice probability. Its active Pokémon had 23 HP at level 65, and the chosen reserve was level 24. The opponent had 52 HP. The paired attack recorded 1 opposing knockout on that turn.

Opening 3373 offered 14 earlier contested Lance decisions in the recorded prefix. At the measured menu the model gave switching 99.7% choice probability. Its active Pokémon had 25 HP at level 21, and the chosen reserve was level 29. The opponent had 63 HP. The paired attack recorded 0 opposing knockout on that turn.

On opening 3217, level-65 Blastoise switched to level-24 Beedrill while Lance’s Gyarados had 52 HP. Strength knocked out Gyarados immediately on the comparison copy. The first Champion entry after attacking had 153 Blastoise HP and 12 attacking PP. After switching, Blastoise had fainted.

## Implications for training

Test recovery from the saved post-Lance zero-PP party. Verify that the ordinary battle controller can take a legal next step and settle a win or blackout, then replay both 3373 branches on any revised recipe. Retain 3217 as a completed attack-favored comparison for subsequent control-head training.

Both pairs retain the pre-choice inputs to the active control head. Only 3217 has a time-through-victory label. The comparisons remain outside the admitted training corpus. The previous study forced an earlier switch when the model wanted to attack. This study samples decisions where it already wanted to switch. Both campaign saves stayed parked and no weights were fitted. Roadmap change was zero percentage points.

## Checkpoint construction

Opening 3373 needed 13 attempts to pass the Route 22 rival. Two recorded options in segment-111 spent 167.1 wall seconds observing boundaries and menus, and 6.2 seconds executing. This is a bounded measurement of data-collection overhead.

## Reproduced post-Lance stoppage

On 3373 the model switched a level-21 Spearow out for a level-29 Kadabra against Aerodactyl. On the attack branch Spearow fainted before Fly could execute. Both branches reached the Champion once, lost, and beat Lance again. Each then had four fainted party members. The two survivors had zero PP in every move. The Champion entry planner rejected all six offensive matchups and exposed zero actions. Independent replays of both stopped saves reproduced the refusal with zero inputs and zero frames. The times to these stops are excluded from speed labels and victory-time deltas.
