# When should the battler keep its original switch?

Risk-aware switching won 82/98 fresh practice openings versus 83 for the incumbent. It retained 81/83 established practice wins and improved 2 of six origins. Field wins: 21/34 versus 21. Confirmed fresh Hall 54:10:39.

## Training and evaluation

The model used 348 alternative-versus-incumbent comparisons from 174 openings on 12 independent training power-ons. Each opening supplied three physical branches from the same cartridge observation. Six previously recorded training origins were reused and six were newly played. An unresolved alternative vetoed a change in a similar position. Only fights that both choices won supplied cartridge-time labels.

Each power-on receives one vote per proposed change. To change the switch, the nearest examples had to include at least 5 origins within a normalized radius of 0.12, with no observed lost wins or unresolved alternate actions in that support. The model also required two rescues, or a median saving of at least 10 cartridge seconds and at least two faster origins. Nine settings were compared while leaving out each entire training origin in turn. Six separately enrolled power-ons and 34 archived campaign openings were then played with the frozen setting.

## Outcomes

| Panel and policy | Wins | Rescued defeats | Established wins unretained | Unresolved | Shared wins | Cartridge time saved on shared wins |
|---|---:|---:|---:|---:|---:|---:|
| New practice · incumbent | 83/98 | 0 | 0 | 0 | 83 | 0:00:00 |
| New practice · previous model | 85/98 | 9 | 7 | 0 | 76 | 2:12:20 |
| New practice · risk-aware | 82/98 | 1 | 2 | 0 | 81 | 0:01:11 |
| Campaign replays · incumbent | 21/34 | 0 | 0 | 0 | 21 | 0:00:00 |
| Campaign replays · risk-aware | 21/34 | 0 | 0 | 0 | 21 | 0:00:00 |

Positive time savings sum cartridge ticks from matched victories across separate encounters. The earlier linear policy is scored by selecting its action from the three measured branches. The incumbent and risk-aware candidate were each physically played. The 34 campaign openings are drawn from nine actual seeds. They are historical validation, and the six new practice origins are independent power-ons. Each policy can intervene once per encounter.

The risk-aware policy changed 42 of the 98 eligible decisions. The previous linear policy would have changed 96. On the same six unused power-ons, the risk-aware policy rescued one fight and lost two established wins. Its predecessor rescued nine and lost seven. Of the risk-aware changes, 30 replaced the switch with an attack and 12 selected a different reserve. Both lost wins came from attacking. The reserve changes produced no wins or losses and added 3:39 across shared victories.

All 34 archived battles ended with cartridge states byte-identical to their incumbent replays. Of 29 actual switch offers, none had five training origins close enough to support any alternative. All 29 involved six-member parties. This explains the zero field interventions; party size alone was not tested as a cause. Before another full run, the existing practice factory can generate full parties. A prior replay from the record seed sent Oddish instead of Kadabra against Exeggcute and cut 40:53 from that single gym victory. A second seed saved 43:09 by keeping Wartortle in against Weepinbell. These are separate fights measured with the earlier model.

The first new loss came on the opening turn against Gloom. Eight nearby training origins all won when Bellsprout stayed in. In the unused opening, Bellsprout’s branch lost the whole party, while Oddish and Blastoise each won without a faint. A diagnostic replay varied only Gloom’s initial HP (35 or 28) and the order of the two reserves on the same six power-on states. All four lost incumbent wins in this diagnostic occurred at 28 HP. At 35 HP the model retained all incumbent wins in both orders. Each layout was tested six times. The six origins overlap the main test, and the first loss determined which matchup was investigated.

| Gloom starting HP | Reserve order | Incumbent wins out of six | Candidate wins out of six | Wins rescued | Wins lost |
|---:|---|---:|---:|---:|---:|
| 35 | Original | 2 | 4 | 2 | 0 |
| 35 | Reversed | 1 | 5 | 4 | 0 |
| 28 | Original | 4 | 3 | 2 | 3 |
| 28 | Reversed | 5 | 5 | 1 | 1 |

## Decision and costs

Admitted to League qualification: none. This session retained 890 battle-arm receipts in 4 native practice blocks. Including campaign workers and recorded retries, workers used 0:16:37 wall time. The verified fresh Hall took 1:47:23 wall. The parked solo hash was verified.

Build independently randomized TRAIN gym fights with Wartortle, five reserves, and Grass opponents. Start with the record seed’s Exeggcute matchup. Compare attacking and switching to Oddish or Kadabra from the same turn. Check that the frozen model reaches a real gym decision, keeps every established win and improves at least two unused origins before the original-seed League and any fresh run.

Allow 60–90 minutes for the next assessment. Use Astra High for interpretation. Fast is suitable for indexing traces.

Workstream positions are execution 100%, choices 75%, learning 87.5%, integration 62.5%, delivery 16.7%, and transfer 0%. Every change is zero percentage points.

[Dashboard](http://127.0.0.1:8840/giovanni-practice.html#risk-aware) · [Portable evidence](../evidence/risk-aware-party-choice-20261125-01.json)
