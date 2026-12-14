# Rock Tunnel to Lavender Town

From the same Rock Tunnel TRAIN entrance save, the baseline reached Lavender in 2:36:58 and the sight-first route in 2:12:00 on the cartridge clock. The paired difference was 0:24:58 (faster for sight-first).

Both branches begin on the same first-floor tile on opening 3217, with identical player state, party, prior decisions and random state. The checkpoint SHA-256 is `81ffb03280c60c8b9ab8c77ffb3395d801d8dd7620c92e7620f249c1aa81c08e`. The two approaches are executable support choices on TRAIN. The frozen model chooses story, combat and optional preparation. The incumbent Wartortle leads both branches, and the normal safety rule can still send either party to the Center. Sight-first uses the existing sight-entry executor for the selected cave trainer whenever a legal approach exists. The baseline prefers an adjacent conversation when available.

| Approach | Game time | Wall time¹ | Trainer wins | Trainer losses | Wild encounters | Center visits for healing | Blackout restorations |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 2:36:58 | 2.85 min | 6 | 1 | 63 | 3 | 1 |
| candidate | 2:12:00 | 2.21 min | 6 | 1 | 43 | 2 | 1 |

¹ Wall time runs from the indoor checkpoint through the first native frame on the Lavender Town map. The subsequent settled field save confirms arrival. Warm-up replay, launcher startup and clock verification are billed separately in the session receipts.

## Where the clock went

- Baseline spent 1:52:22 in native trainer battles, 0:23:56 in wild battles and 0:20:41 outside battle. It escaped 63 wild encounters. Its explicit restoration options took 0:12:53, including travel and encounters during the return. These option times overlap the preceding breakdown. Actual trainer approaches were {'talk': 6, 'sight': 1}.
- Candidate spent 1:38:44 in native trainer battles, 0:17:48 in wild battles and 0:15:28 outside battle. It escaped 43 wild encounters. Its explicit restoration options took 0:05:20, including travel and encounters during the return. These option times overlap the preceding breakdown. Actual trainer approaches were {'sight': 7}.

Every battle transition was observed once per native frame and checked against the completed trainer episodes. Every manual Center trip required a verified full-party restoration. Natural blackout recoveries are counted separately. Saved clocks were independently decoded without advancing the emulator. The baseline reproduced the historical terminal saves at every option. One party and one random state establish this paired result; timing changes alter later encounters.

Baseline arrived with 4 conscious party members and sight-first with 3. Sight-first entered town on a restoration trip and healed inside the Lavender Center after the finish. The original observer captured the arrival and then stopped with an error because it expected the option to finish outdoors. A guarded replay of the final two options reproduced the first-arrival save, clock and Center terminal byte-for-byte and verified field control in town. The trip up to town counts; the subsequent nurse visit and the verification replay are excluded from the race.

## Next decision

Repeat both routes on the independent 3373 TRAIN party; require a second verified arrival pair and keep all resets on the clock.

The campaign recipe and fitted weights stay at baseline. The solo save remains parked. Roadmap change is zero percentage points for each workstream.
