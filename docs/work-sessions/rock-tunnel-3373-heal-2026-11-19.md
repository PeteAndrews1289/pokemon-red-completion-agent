# Rock Tunnel through the Lavender nurse on TRAIN opening 3373

On TRAIN opening 3373, sight-first was 0:15:18 slower to Lavender and 0:15:18 slower through full healing compared with the baseline.

Both branches started on the same first-floor tile with Wartortle leading, the same six party members, retained field history, game clock and random state. For selected cave trainers, baseline prefers adjacent conversation and sight-first prefers a legal line-of-sight approach. Both use the same frozen battle model and pre-arrival training and healing rules. Once in town each branch uses the same requested nurse endpoint.

| Route | Split | Cartridge time | Wall time from entrance | Trainer wins | Trainer losses | Wild encounters | Escapes | Center heals | Blackouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | arrival | 0:28:00 | 47.9 s | 6 | 0 | 9 | 9 | 0 | 0 |
| baseline | heal | 0:28:22 | 48.0 s | 6 | 0 | 9 | 9 | 1 | 0 |
| candidate | arrival | 0:43:17 | 91.6 s | 6 | 0 | 16 | 16 | 1 | 0 |
| candidate | heal | 0:43:39 | 91.7 s | 6 | 0 | 16 | 16 | 2 | 0 |

## Costs and evidence

Sight-first used Dig with Wartortle at 7 HP, healed in Cerulean and crossed the cave again. It reached Lavender with full HP, PP and clear status. The baseline reached town with three conscious members. Both parties then completed the same nurse interaction.

- Baseline arrived with 3 conscious party members. Town arrival to full healing took 0:00:22. Through the nurse, trainer fights took 0:18:54, wild encounters took 0:03:25 and the remaining travel, menus and recovery took 0:06:03. The route approaches were {'talk': 5, 'sight': 1}.
- Candidate arrived with 6 conscious party members. Town arrival to full healing took 0:00:22. Through the nurse, trainer fights took 0:23:36, wild encounters took 0:06:05 and the remaining travel, menus and recovery took 0:13:59. The route approaches were {'sight': 6}.

Arrival is the first native Lavender Town frame. For both branches the nurse split is the first frame after the nurse’s call to HealParty returns at the Lavender Center, with full HP and move PP and clear status. Both copies used the same 56 physical button transitions from the same town entrance tile. Neither encountered a battle on this leg. The already-healthy candidate had no healing offer, so the measurement replayed the baseline’s verified nurse inputs from each branch’s own saved state. The baseline reproduced its original terminal save byte for byte. The raw nurse receipt field named source_full describes the healed snapshot; starting health comes from independent town-save readback. Cartridge bytes verified the public routine locations. [Red nurse script](https://github.com/pret/pokered/blob/master/engine/events/pokecenter.asm)

The initial alternate trial stopped when recording a trainer victory. Its last opponent fell from 57 HP to zero during a replacement prompt; the previous turn proved it was the only opponent still conscious and the cartridge ended with the whole opposing roster at zero. The amended copy recorder requires those observations, a verified native win and a battle exit. Four contradictory controls were rejected. Both scored arms used the same amended recorder. All earlier closed option saves and the original interrupted battle’s initial and final saves were reproduced exactly. Earlier worker time remains in the session ledger.

One auxiliary replay was refused before emulator launch because Windows memory headroom fell below the guard during a filesystem search. The search stopped, reclaimable Linux filesystem cache was released, and the replay passed under the same guard. All attempts remain in the cost ledger.

## Decision

Keep the baseline for campaigns. Compare the two routes from a third independent TRAIN opening through the same Lavender nurse endpoint before any route promotion.

Opening 3217 previously saved 24:58 to town. Its split ended before the nurse. Only 3373 has the paired full-heal endpoint. No weights were fitted and the solo remains parked. All six roadmap workstreams changed by zero percentage points.
