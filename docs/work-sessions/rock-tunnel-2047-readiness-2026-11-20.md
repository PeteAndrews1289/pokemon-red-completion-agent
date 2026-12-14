# Rock Tunnel through the Lavender nurse on TRAIN opening 2047

On TRAIN opening 2047, sight-first was 0:04:27 faster to Lavender and 0:04:27 faster through full healing compared with the baseline.

Both branches started on the same first-floor tile with Wartortle leading, the same six party members, retained field history, game clock and random state. For selected cave trainers, baseline prefers adjacent conversation and sight-first prefers a legal line-of-sight approach. Both use the same frozen battle model and pre-arrival training and healing rules. Once in town each branch uses the same requested nurse endpoint.

| Route | Split | Cartridge time | Wall time from entrance | Trainer wins | Trainer losses | Wild encounters | Escapes | Center heals | Blackouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | arrival | 1:26:35 | 190.7 s | 6 | 0 | 35 | 35 | 4 | 0 |
| baseline | heal | 1:26:57 | 190.8 s | 6 | 0 | 35 | 35 | 5 | 0 |
| candidate | arrival | 1:22:07 | 161.0 s | 6 | 0 | 42 | 42 | 3 | 0 |
| candidate | heal | 1:22:29 | 161.1 s | 6 | 0 | 42 | 42 | 4 | 0 |

## Costs and evidence

- Baseline arrived with 6 conscious party members. Town arrival to full healing took 0:00:22. Through the nurse, trainer fights took 0:50:03, wild encounters took 0:13:17 and the remaining travel, menus and recovery took 0:23:37. The route approaches were {'talk': 5, 'sight': 1}.
- Candidate arrived with 6 conscious party members. Town arrival to full healing took 0:00:22. Through the nurse, trainer fights took 0:44:21, wild encounters took 0:15:57 and the remaining travel, menus and recovery took 0:22:12. The route approaches were {'sight': 6}.

First town entry and the return from the nurse routine were observed on the cartridge. Both routes then had full HP, PP and clear status. All encounters and intervening Center visits are counted.

Across openings 3217, 3373 and 2047, sight-first gained about 24:58, lost 15:18 and gained 4:27 respectively at town. Only the final two openings include a verified nurse split.

Launch a fresh same-seed Hall of Fame timing run on the verified frozen build with the usual approach, lead and weights. Compare every available badge and the Hall of Fame on the cartridge clock.

The new frozen campaign recipe reproduced 8 consecutive option boundaries through a native trainer battle. Its fresh-start launcher authenticated 352 imports.
