# Giovanni to Victory Road wall-time comparison

The two existing route-planning modules reduced Giovanni-to-Victory Road wall time from 0:32:54 to 0:16:54 (48.6%) on matched copies. All 21 actions had identical costs and terminal states. Both runs reached Indigo at 39:19:06 on the cartridge. The player used the same model and earned the same badge, healing, battles and travel on both copies. Its recorded action costs were 223,620 emulator frames, 3,136 controller actions and 7,630 in game money.

| Same opening and route | Wall between milestones | Menu and boundary observation | Action execution |
|---|---:|---:|---:|
| Original Hall campaign | 0:37:16 | 0:23:41 | 0:00:28 |
| Baseline replay | 0:32:54 | 0:22:06 | 0:00:24 |
| Candidate replay | 0:16:54 | 0:12:52 | 0:00:25 |

The controlled saving was **0:16:00**. Both replays used one worker at a time, started from the same saved state before Giovanni, and stopped on the first cleared Victory Road objective. Wall time runs from the recorded badge-winning action to the first clear. Startup and qualification time are counted separately in the worker ledger.

## Where the time went

On the first slow menu, 2,442 of 3,136 stack samples (78%) showed the bounded route planner looking for possible Cut passages. NPC trade transport alone appeared in 1,816 samples. The candidate reuses projected route graphs and repeated failed route searches while constructing the legal options for a single observation. It keeps the live movement and mutation guards. The two modules were already in the working checkout. The timed campaign had used older packaged copies.

Two isolated moves reproduced the saving. Observation took 95.36 versus 51.29 seconds on the Route 22 approach and 63.15 versus 32.11 seconds later in Victory Road. Each pair offered the same options, in the same order, with the same private bindings and exact cartridge outcome. The real-time budget input changed with elapsed time.

Across the full interval, the baseline used ten runtime segments and the candidate used six, including the opening segment. Wall-based segment renewal changed some menu orderings and model inputs. The player selected the same binding at every step and produced byte-identical saves in the two replays. The historical campaign had a spectator. Five historical save hashes differed from the candidate exclusively inside the emulator's serialized screen pixels and display attributes. All 22 states matched outside that region, including both milestones.

## Qualification and next decision

The unchanged model passed the normal power-on, paired same-save resume and pre-Hall checks (two, two and four matching actions respectively). The targeted routing suite passed 138 tests. The candidate recipe is `d5a43439579cc93cd103111bf35b338777e1b6ffddecbc8e5c15471d856a5cb8`. All 9 native worker receipts are retained, totaling **1:02:12**. Training registrations and parameter fits both stayed at zero. The parked solo save passed its original SHA-256 check.

The next test is one fresh solo campaign on seed `202611161702301`, using this recipe and the previous 40 milestone splits. Measure both clocks through the first Hall entry and keep all retries. The immediate comparison is 67:02:44 cartridge and 2:41:19 elapsed. The earlier wall benchmark is 1:54:50. This interval establishes a local speed improvement. Its effect on the whole campaign remains open.

Workstream checklists remain unchanged. Execution is 8/8 (100%), choices 9/12 (75%), learning 5/8 (62.5%), integration 5/8 (62.5%), delivery 1/6 (16.7%) and transfer 0/6 (0%). Each change is zero percentage points.
