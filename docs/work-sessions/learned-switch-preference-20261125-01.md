# Learning when to attack or switch

The latest learned preference won 8 of 12 saved openings on previously unused seeds versus 10 for the incumbent, and 8 of 17 earlier openings versus 8. The confirmed fresh Hall is 54:10:39.

## What the model learned

One preference model fitted on 72 decisive whole-fight comparisons from 4 TRAIN power-ons. 54 favored attacking and 18 favored switching.
Seven comparisons in that first fit changed the winner. Its target gave a victory more weight than a faster win. None of its decisive examples contained the repeated-switch decision that triggers the candidate in ordinary play. The initial endurance attempts reached that decision six times and lost on both branches.

The follow-up used separate fresh TRAIN origins with weaker enemy reserves, different opening HP and access to a healthy third teammate in some setups. The two branches used the same cartridge and the same move and switch heads through the contested turn. One choice changed. The native controller played the rest of the fight. HP and remaining PP are recorded at each terminal. Frozen weights rank the alternatives from visible party health and levels, available move uses and type-adjusted attack power. The rule limiting action to a legal, awake, productive repeated-switch situation is supplied support. Trainer, species and seed identifiers are absent from the fitted inputs.

Second preference fit includes 24 decisive repeated-switch comparisons distributed across 3 additional TRAIN starts.

## Whole-fight results

| Fitted preference | Test | Finished comparison records | Incumbent wins | Model wins | Won before and lost now | Interventions | Time saved across shared wins |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | retention | 17 | 8 | 8 | 0 | 0 | 0:00:00 |
| 1 | new-seeds | 12 | 10 | 10 | 0 | 0 | 0:00:00 |
| 1 | new-teams | 36 | 16 | 16 | 0 | 0 | 0:00:00 |
| 1 | new-endurance | 20 | 0 | 0 | 0 | 0 | 0:00:00 |
| 2 | retention | 17 | 8 | 8 | 0 | 4 | 0:31:23 |
| 2 | new-seeds | 12 | 10 | 8 | 2 | 3 | −0:04:01 |
| 2 | new-teams | 36 | 16 | 16 | 0 | 0 | 0:00:00 |
| 2 | new-endurance | 20 | 0 | 0 | 0 | 0 | 0:00:00 |

The retention panel replays the previous 17 openings. The previously unused seed panel selected up to two eligible encounters per venue in sorted order before any fitted candidate played. Three of five reserved campaign seeds supplied twelve openings. These are saved encounters from real campaigns. Teams, opponents and branches from a single origin can be correlated. Shared-win time sums exclude all defeats; win and defeat counts remain visible.

Fit 1 reproduced 17 original control histories on the prior panel and 12 on the previously unused seeds. Gains appeared on 0 of the new seeds. Incomplete comparisons and failed conditions for a campaign are recorded in the evidence. new-teams: 36 of 36 fixture openings produced a complete comparison record; 9 model preferences matched the better branch in 25 decisive comparisons, versus 15 incumbent preferences. new-endurance: 20 of 24 fixture openings produced a complete comparison record; 0 model preferences matched the better branch in 0 decisive comparisons, versus 0 incumbent preferences.

Fit 2 reproduced 17 original control histories on the prior panel and 12 on the previously unused seeds. Gains appeared on 0 of the new seeds. Incomplete comparisons and failed conditions for a campaign are recorded in the evidence. new-teams: 36 of 36 fixture openings produced a complete comparison record; 9 model preferences matched the better branch in 25 decisive comparisons, versus 15 incumbent preferences. new-endurance: 20 of 24 fixture openings produced a complete comparison record; 0 model preferences matched the better branch in 0 decisive comparisons, versus 0 incumbent preferences.

## What the scores predicted on exact turns

On a separate diagnostic panel, 21 repeated-switch decisions had a decisive whole-fight label. The incumbent switch was preferable in 13, the first fit chose correctly in 13 and the repeat-trained fit in 13. These decisions come from 3 further power-ons. Multiple decision points in a fight are correlated.

Four first-switch decisions from the previous investigation also had matched native single-action branches. The repeat-trained model selected the attack at the gym opening where one attack cut the win from 1:01:38 to 30:16 in-game. It retained the switch at two other openings where changing that single switch to an attack had prevented a defeat. These historical outcomes were read back after fitting.

## How many separate results changed?

One new-seed opening was the exact cartridge where the prior Lorelei segment stopped after 80 decisions. Both comparisons reached the same Gloom decision and produced byte-identical control and candidate terminals. Counting that continuation once, the learned policy won 8 of 11 versus 9 for the incumbent. Its shared wins were 0:04:01 slower in total. Four earlier-panel openings also continued exact preceding cartridges. Counting those once left 7 of 13 wins for both players, with 0:31:23 saved in one gym fight. All original entries and costs remain in the raw table.

## First established win lost

In the first lost control win on a previously unused seed, the learned policy made exactly one different decision. At Lorelei on turn 151, a full-health level-26 Gloom used Cut against Slowbro instead of switching. Slowbro fell from 80 HP to 78. Two decisions earlier its HP had risen from 33 to 83. Its recent recovery does not enter this scorer. The attack scored 0.36 against a 0.25 threshold. The original party won with one survivor, and the candidate lost the battle. Future TRAIN branches can test whether modeling recovery and incoming damage distinguishes this choice from the faster gym win.


The frozen attack threshold was 0.25. None of the 24 decisive repeated-switch training examples or 21 independent decisive checks crossed it. On the reserved checks, an attack-favoring situation scored above a switch-favoring situation in 45.2% of pairwise comparisons (ties count as half). This is a small correlated sample, but it points to improving the ordering of choices as well as calibrating the threshold.

## Original-seed timing opportunity

An offline scan of 161 archived trainer encounters from the 54:10:39 record found 156 apparent repeated-switch opportunities. 0 scored above the frozen attack threshold. This scan sees the recorded trajectory and cannot measure subsequent counterfactual decisions or establish a time saving.

## Cost and next decision

995 emulator battle attempts have individual receipts across 18 worker blocks. Total measured worker wall time was 0:19:42. This includes discarded and stopped attempts. Paid outcomes, cartridge ticks and branch costs remain in the evidence. The confirmed cold benchmark took 1:47:23 wall.

Parameter fits: 2. Parked solo SHA-256: 4c014ceeb667ce3d381a2bb3c97d1660349ee3d34aea592573e08a17f37111fa. All training and evaluation used separate state copies.

Collect turn-level TRAIN branches where the two choices produce different victories or different surviving parties. Add three public signals to the existing scorer: HP lost on the last exchange, HP recovered by the opponent and the number of times the same switch has already been made. Keep the frozen move and switch heads. Evaluate full-battle wins and cartridge time on a new seed panel before spending a fresh same-seed run.

Allow 60–90 minutes for the first decision. Reassess at the first lost baseline victory, or if both actions keep yielding losses. Use Astra High for evaluating interventions and Fast for mechanical replay indexing.

Roadmap workstreams: execution 100%, choices 75%, learning 87.5%, integration 62.5%, delivery 16.7%, transfer 0%. Change in each is zero percentage points.

[Dashboard](http://127.0.0.1:8840/giovanni-practice.html#learned-switch) · [Portable evidence](../evidence/learned-switch-preference-20261125-01.json)
