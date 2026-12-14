# Champion recovery on opening 3373

Both stopped TRAIN 3373 saves reached the Hall of Fame after the zero-PP Champion entry repair. The attack choice at Lance was faster by 2:35:01 on the cartridge.

Each clock starts on the same Lance turn against Aerodactyl. The model switched level-21 Spearow to level-29 Kadabra. The paired copy chose Fly once, and Spearow fainted before the move executed. All subsequent battle and field decisions used the frozen weights. Each path continued from its own exact stopped save.

| First action | To the old stop | From repair to Hall of Fame | Entire split | Blackouts before + after | Champion fights | League fights resolved | Hall of Fame save clock |
|---|---:|---:|---:|---:|---:|---:|---:|
| Switch | 11:51:23 | 2:28:52 | **14:20:16** | 6 + 2 | 4 | 37 | 59:49:31 |
| Attempt Fly | 7:41:14 | 4:04:01 | **11:45:15** | 5 + 2 | 4 | 30 | 57:14:30 |

The Fly branch reached the old stop 4:10:10 earlier. The switch branch recovered 1:35:09 of that gap after the repair. Both opening actions were followed by multiple League retries.

The split includes fights, blackouts, healing, shopping, return travel and automatic continuations. The absolute clock includes the earlier play that earned each checkpoint. Independent state loads reread the cartridge clocks without inputs or advancing frames. Differences use raw ticks before rounding.

## Where the retries occurred

| First action | Lorelei | Bruno | Agatha | Lance | Champion | Total blackouts |
|---|---:|---:|---:|---:|---:|---:|
| Switch | 0 | 0 | 0 | 5 | 3 | 8 |
| Attempt Fly | 1 | 0 | 0 | 3 | 3 | 7 |

## What the repair changes

Both parties had four fainted members and two survivors with zero PP on every move. The old Champion planner produced an empty menu because it required an offensive matchup. The repaired locked-room rematch allows battle entry when the existing controller can legally use Struggle. It selects a living lead and reports zero offensive matchups. Each copy used Struggle, blacked out at the Champion, and returned to Indigo with HP and PP restored by the game. Each subsequently won the Champion fight and recorded Hall of Fame entry.

The candidate recipe is `a542af63b1d8e16093e11f209ba592934fb4e1b173b7cb03856e26e20e80e732`. Two source modules changed from the parent recipe. The fresh-start loader verified 352 module imports and the 124-species task without launching a campaign. The focused test selection passed 496 checks. Both parked solo saves were rehashed at closeout.

## Before the next timed campaign

1. Replay the two retained opening-2047 Victory Road failures with the normal player. A living reserve remained when an escape attempt fainted the active Pokémon. The earlier study needed a research-only continuation. If the normal player still stops, integrate the existing guarded escape and verify both copies.
2. On the exact build selected after that check, run the short physical power-on and same-save resume tests. Match the reference seed, task, learned weights and split configuration. The new recipe has passed the import check, ordinary Champion battles on these copies, and both exhausted entries.
3. At launch, verify that the dashboard records the cartridge clock at badges 1–8, Bill, Silph, League entry and Hall of Fame. Check the host memory reserve and available log space. Use 85:46:45 as the last same-seed Hall of Fame comparison and 83:23:08 as the faster previous solo.

## What this establishes for speed training

Both 3373 paths used the parent before the saved stop and the identical repair afterward. The completed 3373 pair supplies one whole-outcome comparison. The earlier 3217 pair favored attacking, while 2047 and 2153 favored switching at different Lance decisions. Retain the features and outcomes for a future context-dependent fit. No comparison was admitted and no weights were fitted in this session. A new timed run will be needed to measure the effect on a full campaign.

Roadmap change was 0 percentage points across all six workstreams. This repair strengthens the existing execution and recovery checkpoint. Both parked campaign saves were preserved.
