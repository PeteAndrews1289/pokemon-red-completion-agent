# The turn that put a 14-hour Hall within reach

On December 14, R115 finished in **13:51:57.87**, improving the previous 14:27:28.37 record by **35:30.50**. Blastoise alone fought every battle. The three earned recovery targets were levels 36, 58 and 64.

## Replay the same decision

At decision 13 against Lorelei, Blastoise had 113 HP and Slowbro had 93. The three runs reached the same observed state after 746 matching actions. Each intervention could apply on later qualifying turns. Count all decisions against Slowbro, including the two before the intervention.

| Build | Move at decision 13 | Decisions against Slowbro | First Lorelei attempt | First Lorelei win | Hall |
| --- | --- | --- | --- | --- | --- |
| R106 | Surf | 18 | Lost | 13:10:07.77 | 17:40:18.30 |
| R114 | Strength | 9 | Lost | 13:15:21.17 | 18:03:47.87 |
| R115 | Body Slam | 6 | Won | 11:29:35.45 | 13:51:57.87 |

Strength shortened the Slowbro fight and still cost 23:29.57 by the Hall. Body Slam saved 1:40:32.32 through Lorelei and 3:48:20.43 through the Hall versus R106. The difference includes everything that happened afterward on each cartridge.

## Follow the cost through Lance

R115 arrived at Indigo at 11:05:44.40. The first attempt began 10:32.08 later. At Lance, the Champion reserve withheld the last three Dig and four Surf uses. Body Slam left the second Dragonair with 11 HP. Blastoise fainted before it could finish the fight.

Blastoise lost to Lance twice. Between the start of the first League attempt and the winning one, **2:09:08.68** elapsed. That included 127 wild battles for 59,289 XP and **1:18:40.38** of mandatory training. The winning pass took 26:32.70. The first Champion attempt succeeded.

R112 tested an earlier rematch at level 60 and finished 1:10:13.43 slower than R108. Retrying at level 66 in R113 saved 1:30:33.08 against R110. Training and a rematch have to be priced together.

![Charged differences from each control](../../assets/starter-slate-pairs.svg)

## Compare the fresh starts

| Run | Test | Control | Native | Rollbacks | Charged | Change vs control | Champion attempts | Earned targets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R112 | Indigo · Return at 60 with full PP | R108 | 15:35:52.58 | 0:01:49.22 | 15:37:41.80 | +1:10:13.43 | 2 | 36, 60, 66, 72 |
| R113 | Indigo · Return at 65 or above | R110 | 17:14:04.18 | 0:01:49.22 | 17:15:53.40 | −1:30:33.08 | 3 | 36, 60, 66, 72, 78 |
| R114 | Slowbro · Strength after Special rises | R106 | 18:01:58.65 | 0:01:49.22 | 18:03:47.87 | +0:23:29.57 | 2 | 36, 55, 64 |
| R115 | Slowbro · Body Slam after Special rises | R106 | 13:50:08.65 | 0:01:49.22 | 13:51:57.87 | −3:48:20.43 | 1 | 36, 58, 64 |
| R116 | Lance · Body Slam to save Surf | R97 | 15:21:20.08 | 0:01:49.22 | 15:23:09.30 | −0:21:53.08 | 1 | 36, 60, 63 |
| R117 | Champion · Save Surf for Rhydon | R102 | 15:45:22.15 | 0:09:05.05 | 15:54:27.20 | −1:21:37.32 | 2 | 36, 55, 62, 69 |

A negative change means faster. The seed was 202611161702301 throughout. Totals use 60 ticks per second before rounding. Every faint requires three levels on that save. Full recovery time is already included. These trials changed supplied tactics and kept model weights fixed.

[Comparison data and receipt fingerprints](matchups.json) · [Source index](SOURCE-INDEX.md) · [Video notes](README.md)
