# Party order after training and the next Silph milestone

Raticate was faster by 12:56:24 on the matched 2153 post-training save.

Both comparisons start at the exact earned Beedrill-training endpoint on TRAIN opening 2153. Its original party order has Blastoise in slot one and Raticate in slot six. Both take the same required healing and return to the rival under the matched-rematch field protocol. The Raticate copy uses the native party menu once before the first rematch. Both fights and all subsequent retries use the frozen incumbent battle weights. No reset removes a loss.

| Initial lead | Cartridge time to verified victory | Rematches | Wall time | Party-menu time | Blastoise at first Alakazam |
|---|---:|---:|---:|---:|---:|
| Blastoise | 20:00:15 | 17 | 13.0 min | 0:00:00 | 77/117 |
| Raticate | 7:03:51 | 6 | 4.8 min | 0:00:43 | 57/117 |

The Blastoise branch reproduced the previous trained trajectory through the exact same winning save, including the terminal save of every rival attempt. The baseline for this comparison begins after training. Earlier figures that included training have a different start line. The Raticate result includes both the changed lineup and the naturally different game timing after the menu swap. It measures the practical choice on this save.

## Ordinary play on the repaired route

- 2153-ordinary-continuous preserved the original decision sequence through the exact post-training state. The ordinary runner spent 38:09:47 of cartridge time and 70.5 wall minutes. The cartridge set event 1924 for the 11F Rocket defeat. Rival wins 1, rival losses 23. The runner exercised the repaired rival approach 24 times.
  Largest measured costs: develop_team 23:28:08, rival 11:28:22, advance_story 1:37:03, eleventh 1:06:22.
  Time from the newly earned rival victory to the 11F win: 1:11:20.
  Of 359 closed choices, 259 Fuchsia choices took 0:55:27. The 19 party-training choices took 23:28:08.
- 2153-ordinary-from-training started a fresh decision chunk at the exact post-training state. The ordinary runner spent 33:27:09 of cartridge time and 68.8 wall minutes. The cartridge set event 1924 for the 11F Rocket defeat. Rival wins 1, rival losses 16. The runner exercised the repaired rival approach 17 times.
  Largest measured costs: develop_team 21:54:54, rival 8:14:55, advance_story 1:34:29, eleventh 1:06:49.
  Time from the newly earned rival victory to the 11F win: 1:24:18.
  Of 360 closed choices, 270 Fuchsia choices took 0:57:25. The 19 party-training choices took 21:54:54.
- 2153-ordinary-victory continued from the verified rival victory. The ordinary runner spent 2:57:47 of cartridge time and 4.7 wall minutes. The cartridge set event 1924 for the 11F Rocket defeat. Rival wins 0, rival losses 0. The runner exercised the repaired rival approach 0 times.
  Largest measured costs: evolve_species 1:36:37, eleventh 1:10:41, advance_story 0:09:18, restore_team 0:01:11.
  The 32 Fuchsia choices took 0:05:52. Evolution took 1:36:37. The Spearow-to-Fearow option recorded nine training battles and ten healing trips.

## Restart sensitivity

Both ordinary post-training probes healed to exactly the same native save. Starting a new decision chunk selected Fuchsia over Silph (7.089 vs 6.857). Preserving the original chunk selected Silph over Fuchsia (7.857 vs 7.369). The restarted policy saw zero recent Silph attempts; the continuous one saw two, 1,328 actions and 259,632 frames. Their remaining chunk-budget features also differed. These observations establish a policy-input difference; they do not isolate the contribution of history from that of budget or elapsed wall time.

The ordinary tests used the combined development recipe with the shorter recovered approach and the existing 160-decision rival allowance. The model chose all field options, including any competing goals and training. The paired lead experiment used the previous route so the lead intervention can be compared directly with its archived control.

## Decision and next work

Keep the incumbent weights. Compare the faster observed lineup with the model’s choice on independently earned post-training states before making a general lead-selection change. The parked solo and sealed actual save were untouched. No registrations or fitted weights were credited to the campaign.

Roadmap change: zero percentage points across the six workstreams. Execution 100%, choices 75%, retained learning 62.5%, integration 62.5%, delivery 16.7%, transfer 0%.

Next comparison: preserve the pre-training lead versus accepting the returned lineup on independent TRAIN saves. Charge the swap, all preparation and every retry. For the restart-sensitive decision, replay history and remaining-budget inputs separately on the saved menu before changing a policy weight.
