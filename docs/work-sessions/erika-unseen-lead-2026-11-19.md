# Model-selected lead and preparation against Erika

Two new independent TRAIN power-ons, 3217 and 3373, advanced with the frozen field player to an earned checkpoint after the first three badges with at least two living party members. Each pair started from the same native save, configuration and retained decision context. The timer starts at this fork and stops when the cartridge confirms the Rainbow Badge. Routes, healing, every training choice, menu and failed battle remain on their own clocks.

| Opening | Player | Time to badge | Erika losses + win | Training choices | Training game time | Wall minutes |
|---|---|---:|---:|---:|---:|---:|
| 3217 | baseline | 5:45:08 | 1 + 1 | 1 | 0:00:53 | 7.2 |
| 3217 | candidate | 6:22:39 | 1 + 1 | 1 | 0:00:53 | 7.4 |
| 3373 | baseline | 3:01:57 | 0 + 1 | 1 | 0:01:17 | 6.0 |
| 3373 | candidate | 3:09:17 | 0 + 1 | 1 | 0:01:17 | 6.0 |

The baseline keeps the field party order. Both arms query the incumbent field model on the ordinary menu, including whether to develop the party. The candidate additionally applies the existing trained switch-target head before each Erika fight. A cartridge-derived trainer quote supplies the first opponent and its level. The model receives measured party attributes, matchup features and public species stats with neutral opening battle stages. The current lead and every living reserve are scored together. The executor uses the normal party menu only when the chosen lead differs. This reuse of a switch head for a field lead is experimental. The model and trial recipe were fixed before evaluating these parties.

## Decisions

- Opening 3217: candidate 0:37:31 slower; 69 identical complete options from the shared checkpoint. The first candidate lead proposal was slot 2 from slots [1, 2, 3, 4, 5, 6], with probabilities [0.0, 0.9979, 0.0002, 0.0002, 0.0015, 0.0002]. Candidate had 34 scored menus offering both training and story, baseline 34.
  Baseline lead slot, internal species, menu cost and result by attempt: [(1, 179, '0:00:00', 'lost'), (1, 179, '0:00:00', 'won')].
  Candidate lead slot, internal species, menu cost and result by attempt: [(2, 165, '0:00:38', 'lost'), (1, 165, '0:00:00', 'won')].
- Opening 3373: candidate 0:07:19 slower; 58 identical complete options from the shared checkpoint. The first candidate lead proposal was slot 3 from slots [1, 2, 3, 4, 5, 6], with probabilities [0.0001, 0.0057, 0.9833, 0.0047, 0.0031, 0.003]. Candidate had 43 scored menus offering both training and story, baseline 43.
  Baseline lead slot, internal species, menu cost and result by attempt: [(1, 179, '0:00:00', 'won')].
  Candidate lead slot, internal species, menu cost and result by attempt: [(3, 165, '0:00:36', 'won')].

## Setup and timing accounting

Opening 3373 stopped before the third badge against Lt. Surge with Abra as the sole surviving party member and Teleport as its only move. Restoring the exact battle reproduced the same unsupported boundary. The setup executor took the two legal Teleport turns; the cartridge awarded the loss, halved the money and restored the party at the Center. A first replay omitted the attack outcome needed for exporting history. The corrected replay reproduced both turns and the identical blackout save, with the original costs retained. The paired Erika trials forked later and used the ordinary unchanged field and battle actors with no such setup assistance.

On opening 3217, the candidate’s second Erika fight crossed the normal decision limit and continued on the same emulator. The original study observer missed the badge because it was awarded under recover_control. The first verified badge save supplies the split and a zero-input cartridge read checks it. Later worker actions are excluded from the race time and retained in the cost ledger. Initial trials of the optional menu logger stopped on deterministic support before gameplay and remain in the ledger.

Both first attempts on 3373 stopped before Erika during the same ordinary trainer fight. Abra crossed its evolution level before a battle decision boundary and evolved when the fight settled. Both replay arms used the same copy-only roster verification, grounded in the exact earlier native party save. The checker reads the historical save in a second emulator with zero inputs or frames, preserves individual identity and the ordinary evolution checks, and changes no action or game state. Both replays reproduced the original cartridge sequence through the stopped boundary. Initial duplicate work is accounted separately in the session costs.

Opening 3373 also stopped at a second replacement prompt during the same route-trainer encounter on both branches. The opponent party position advanced from 1 to 2 with the model-selected battler still active. The paired continuation returned this newly observed prompt to the actor. Both arms restored the same preceding native save and decision context. All 27 earlier choices and their game time remain in each split. The two original contexts differed only in billed wall seconds. The technical replays remain separately billed.
## Decision

All four branches earned Erika’s Rainbow Badge. Across two new TRAIN origins the experimental lead choice was 0:44:50 slower in summed cartridge time, with 2 candidate party-menu swaps.

This result measures the party and trainer combinations tested here. Ordinary field and combat choices were retained in every branch. Differences in subsequent events can include timing changes from the physical swap. No parameters were fitted, no campaign recipe was promoted and the solo remained parked.

Keep the incumbent field lead. The measured slowdown in both pairs falls entirely within the Erika battle options, including opening the party menu. The model selected Rattata at levels 11 and 13. Both policies made one training choice on each opening. For the next speed experiment, audit the reach-Lavender steps. On 3217 those labeled steps consumed 2:20:08 of game time and included a separate route-trainer defeat in each arm. On 3373 they consumed 0:45:27. Compare alternatives from the same route checkpoint to the same destination and charge every loss and heal. These cross-opening differences alone do not establish recoverable savings.

Roadmap change: zero percentage points. Execution 100%, choices 75%, retained learning 62.5%, integration 62.5%, delivery 16.7%, transfer 0%.
