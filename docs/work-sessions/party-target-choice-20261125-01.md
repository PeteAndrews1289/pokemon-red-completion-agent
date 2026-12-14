# Choosing the acting party member

On 105 reserved practice openings, the incumbent won 83, the joint ranker won 81 and the reserve-only ranker won 82. Confirmed fresh Hall 54:10:39.

## How the test worked

The study fitted one shared linear ranker on 217 pairwise preferences from 75 decisive training openings on 6 independent power-ons. 40 preferences came from pairs in which only one choice won. The native player proposed an attack and its usual switch. On the first eligible voluntary switch with two healthy, able reserves, the study replayed all three actions from the same observation, cartridge and clock. The incumbent played the rest of the fight. Each pair of wins was ranked by cartridge time; a win over a defeat had six times that training weight. Pairs of defeats supplied no training label.

The scorer uses visible HP, level, status, stocked attacks, offensive matchup and exposure to the opponent’s types. Its inputs carry no trainer, move, species or seed identifiers. The cutoff of 0.1 score units preserves the original choice on ties and small margins. The existing move and switch heads remained frozen. The ranker may intervene once per battle-policy instance.

The reserved test used six distinct fresh practice power-ons. Reserve order was reversed. A third of the configurations substituted Machoke, and another third changed opening enemy HP. These are practice origins, not full campaigns. Archive panels are actual saved campaign encounters. The three Lorelei checks start from saved openings and delay the decision until the exact historical turn. They overlap the campaign panel and are reported separately.

## Wins and cartridge time

| Matched openings | Number | Incumbent wins | Joint ranker wins | Reserve-only wins | New/unretained wins with joint ranker | Time saved across joint/shared wins |
|---|---:|---:|---:|---:|---:|---:|
| Three exact Lorelei turns | 3 | 2 | 2 | 2 | 1/1 | −0:01:07 |
| Lorelei closing segments | 10 | 5 | 5 | 4 | 1/1 | 0:07:11 |
| Reserved practice | 105 | 83 | 81 | 82 | 10/12 | 1:12:39 |
| Later field panel | 11 | 9 | 8 | 9 | 0/1 | 0:55:01 |
| Earlier field panel | 13 | 7 | 7 | 7 | 0/0 | 1:54:42 |

A positive time saving is faster. The time column includes only fights both players won; defeats and unresolved attempts remain in the evidence. The reserve-only version accepts a different teammate and otherwise keeps the incumbent switch. Its result is read from the corresponding native branch, since each player can change only one turn.

On 100 reserved openings with at least one winning action and three resolved branches, the joint model selected a fastest winning choice 50 times, versus 30 for the incumbent and 50 for the highest-level eligible team member. The level rule won 81 of 105 eligible fights. This comparison describes the selected switch opportunities.

The joint policy finished its shared reserved wins with net differences of +0 HP and +0 PP, summed over paired terminals. All 142 terminal party observations from those 71 paired wins were at full HP. Those endpoints cannot show how much healing a campaign party would need. The evidence also records supplies at opposing replacements. Only a through-League or fresh replay can establish a campaign saving.

## What decided admission

The joint ranker rescued 10 practice defeats. Of 83 incumbent wins, 11 became confirmed defeats and one attack exhausted PP and reached the practice engine’s Struggle restriction. That arm has a cost receipt and an unresolved outcome. The reserve-only version rescued six and lost seven, all resolved. Each version benefited two independent practice origins while retaining all wins on those particular origins. Both failed overall win retention. The joint policy saved 1:12:39 of cartridge time across 71 shared practice wins, summed across separate fights.

All archived controls reproduced. Across 34 distinct campaign openings from nine seeds, the incumbent won 21 and the joint policy won 20. The joint policy traded one Lorelei defeat for a win, lost another Lorelei win, and lost one previously won League battle on another seed. The reserve-only policy also won 20 and lost an existing Lorelei win. On the three overlapping historical Lorelei turns, asking for a different teammate rescued one, lost one, and kept one win. Those three turns add no independent campaign starts.

Falling asleep on entry accounted for six of the seven confirmed losses caused by retargeting a switch. In those six, the active Pokémon had not previously been observed asleep against that foe and the foe had shown no net HP recovery on an earlier turn. On one replay, sending level-38 Machoke directly into Gloom lost all three party members. Leading the exchange with level-32 Oddish won with no faints. A post-hoc replay enrolled all 11 instances where the recommended alternate arrived asleep. Immediately switching to the original reserve rescued two but lost one of the ranker’s two wins. It also recovered the Machoke example. Across the 13 sets of exactly repeated ranker inputs on distinct power-ons, four sets had different winning actions available and three saw the very same override both rescue and lose a fight. The report preserves the raw positions, ticks and observations for these comparisons.

Immediate switch after falling asleep on entry: 3/11 wins, versus 2 without the follow-up and 7 for the original player. This is a diagnostic replay.

## Cost and next decision

Admitted candidate: none. The study retains 862 battle-arm receipts and 5 worker blocks. Workers used 0:15:25 wall in total, including recorded retries. The established fresh Hall took 1:47:23 wall. The parked solo hash was verified. Checkpoint practice adds no registrations to a campaign.

Train the battler to keep its original switch when an alternative has unreliable outcomes across independent TRAIN power-ons. Reuse the three branches to estimate defeat risk and time among wins separately. Freeze the policy, then require all established wins on unused power-ons and the 34 campaign openings, plus gains on two new origins. Reassess at the first lost win. Advance through the record-seed League before a fresh attempt at 54:10:39.

Allow 60–90 minutes for the next assessment. Stop promotion at the first lost established victory. Use Astra High for interpreting decisions and Fast for mechanical trace indexing.

Roadmap percentages: execution 100%, choices 75%, learning 87.5%, integration 62.5%, delivery 16.7%, transfer 0%. Change for every workstream is zero percentage points.

[Dashboard](http://127.0.0.1:8840/giovanni-practice.html#party-target) · [Portable evidence](../evidence/party-target-choice-20261125-01.json)
