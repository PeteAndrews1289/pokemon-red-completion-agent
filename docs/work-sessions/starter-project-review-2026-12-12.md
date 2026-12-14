# Pokémon Red • Where the starter-only study stands
December 12, 2026 · Primary seed `202611161702301` · Development review

**Keep R4 as the baseline.** Its genuine power-on Hall took **15:21:59.93 on the cartridge and 15:38:15.28 with retries charged**. To finish strictly under 12 hours we need to save 785,718 ticks, or **3:38:15.30**. I recommend testing how to preserve earned XP after a League loss alongside changes that prevent the expensive earlier losses.

The six lanes are idle. Admissions remain held and the parked save matched its signed digest. This review used stored observations and receipts, with zero new game inputs, model fits or registrations.

## Where the lead changed hands

Both primary runs used the same blank power-on bytes, starter identity and goal model. Both earned eight badges with zero helper turns and zero emulator state loads. R1 combined a Center visit before Erika with a change to attack selection on Route 22. The runs took different paths from Erika onward, so the comparison cannot isolate either change's effect on the Hall.

| First milestone | R4 charged | R1 charged | R1 relative to R4 |
|---|---:|---:|---:|
| Surge | 3:50:50.63 | 3:50:50.63 | Even |
| Erika | 6:20:15.15 | 5:38:46.57 | 41:28.58 ahead |
| Koga | 9:46:09.62 | 8:56:57.82 | 49:11.80 ahead |
| Earth Badge | 12:32:50.78 | 12:05:44.78 | 27:06.00 ahead |
| Indigo lobby | 14:58:14.00 | 15:07:55.40 | 9:41.40 behind |
| Hall of Fame | **15:38:15.28** | **21:04:09.37** | **5:25:54.08 behind** |

Each difference uses the original 60 Hz ticks before rounding. R1 finished at 19:51:17.42 on the cartridge. The separate independent starter-only finish was 20:01:36.22 on the cartridge and 21:20:14.55 charged with nine faints. It shows that another seed can finish. The 15:38 pace still needs independent confirmation.

## What made the League expensive

Both starters entered at level 59, healthy and fully stocked with the same four moves. R4 had 200 HP and R1 had 199. R4 swept the League in **40:01.28**. R1 took **5:56:13.97**. That difference accounts for **97.0%** of the final gap. R1 had three League losses and reached level 77 by the finish. R4 finished at level 63.

Oddish was still in the party for Cut. After Blastoise fainted, the controller refused the required replacement to honor starter-only combat. It used the game's Continue from Indigo. Experience gained since the SAVE disappeared while the target remained three levels above the level at fainting.

| R1 loss | Level at faint | After Continue | Required | Wild wins | Training | Extra reset charge |
|---|---:|---:|---:|---:|---:|---:|
| Lorelei | 60 | 59 | 63 | 73 | 1:02:53.58 | 8:30.85 |
| Lance | 65 | 63 | 68 | 137 | 1:25:01.22 | 21:19.10 |
| Champion | 71 | 68 | 74 | 204 | 1:57:38.13 | 24:23.10 |
| **Total** | | | **15 levels earned** | **414** | **4:25:32.93** | **54:13.05** |

The three losses required 15 levels of training for nine levels of required progress. The starter earned **200,860 XP** over 18 outings. Victory Road 3F was the only offered venue in all nine recorded menus. These menus tell us nothing about whether the player can compare different areas. The rewind charges include time already played before each Continue. They are included in the charged finish.

The existing PC option deserves a controlled test. In an older paid Lance comparison, depositing the field helper let the game settle a normal blackout. Blastoise kept **34,917 XP** and reached the same ready level 64 in 31:50.63 versus 1:15:20.85, saving **43:30.22** on that recovery. The older paid Hall took 26:46:06.65. Both newer plans omitted that option. A PC visit costs time, a blackout costs money, and the changed timing can change the battles. Measure all of that through the Hall.

## What the battler actually decides

I checked 2,328 linked event records covering 38 fights with Misty, Erika, Koga, the Route 22 rival and the League. Across **346 attack decisions**, 343 had multiple legal moves. In **all 346**, only one candidate reached the final move selector. The two runs share early fights, so these counts describe activity rather than independent trials.

The retained v145 function `status_choice_slots` uses an earlier learned damage model to select one damaging move, while allowing status options. The final selector ranks what survives. A separate tactical rule changed 18 of the 346 choices afterward. The new Route 22 rule fired three times on R1's first attempt, which still ended in a loss. Retraining only the last selector cannot improve a one-option decision. Start with the earlier damage ranking, PP restrictions and the effect of those later substitutions.

- **Koga had two different failures.** R4 entered healthy with ten Dig PP. Five consecutive Dig selections left Muk at 137 HP as evasion rose. R1 entered with 80/143 HP and zero Dig PP. Test a response to stalled attacks separately from a pre-fight refill.
- **League readiness depends on the current turn.** R1 reached Lance's Aerodactyl at 69 HP and fainted before Surf executed. On the Champion attempt, Blastoise fell from 177 HP to 25 against Venusaur and spent its last Dig while Venusaur returned to full HP. Test whether the actor can choose an available heal before danger, with an attack-only control and an inventory check.
- **Nurse trips are secondary on R4.** Its post-faint training cost 3:45:28.02 and elective courses cost 1:03:46.33. Separate healing actions took 41:51.28, with course-internal returns counted in training. One Mansion return at 193/193 HP with ample PP merits a test. Keep the status, low-PP and final readiness checks.

## Proposed next development block

Use up to three hours. Check capacity and journal admission before using lanes. Reassess a repeated failure after two equivalent outcomes or 15 minutes, then change the test. Keep the original starter as the sole combatant, earn three levels after every faint, and count all setup, travel, retries and Continue costs.

1. **Protect the League finish.** Use R1's native SAVE at segment 106 step 004 and R4's at 102 step 001. For each, compare ordinary entry with depositing Oddish at Indigo before entry. First reproduce the baseline from its own SAVE. Count any timing divergence, every loss, cash and medicine spent, retained XP and the charged Hall. A win on R1 alone cannot justify imposing an extra stop on R4.
2. **Prevent early losses in parallel.** Test the staged Koga refill from R1 segment 068 step 007. Compare a second attack option after stalled damage on the R4 Muk fight. At Erika, compare the nearby heal alone against the staged Ice Beam trip and follow through Koga. At Route 22, compare the ordinary and modified move ranking on the same field through ready Victory Road. Keep the slower X Accuracy and Hyper Potion shopping detours out of the baseline.
3. **Measure training when a loss survives.** Keep the highest legal weighted encounter level as the control. Compare Route 18 with Route 15 through the same full-health level-49 Fuchsia SAVE, including walks and nursing. Test the early Mansion return separately. Measure XP per charged minute and time to the next badge.
4. **Prove transfer.** Use separate training origins for fitting. Freeze the candidate for a paid Hall comparison and a held-out development seed. Only a new blank primary power-on with zero state loads and fewer than 2,592,000 charged ticks earns the sub-12 result. Keep paid trials separate. Use a spare lane for independent play when capacity allows.

At R4's League pace, Indigo must be reached by **11:19:58.70**. The two Erika recoveries, Koga and Route 22 account for **3:41:37.75** in courses and rewind charges. Removing every one of those costs would leave only **3:22.47** of margin. That is a budget calculation. The starter would also arrive weaker. Keep testing travel and menu costs to build margin even when a loss survives.

## Broader goal

These are controlled speed experiments with disclosed execution support, including R4's S.S. Anne cabin travel. Each primary finish recorded four registrations. The broader goal still requires one fresh model-directed Red save that reaches the Hall and earns all 124 registrations available on the declared route. Four previous 124-registration saves used outside continuations. No new model fit or independent speed qualification came from this review.

| Project workstream | Before | After | Change |
|---|---:|---:|---:|
| Execution and recovery | 8/8 | 8/8 · 100% | 0 pp |
| Purposeful choices | 9/12 | 9/12 · 75% | 0 pp |
| Retained learning | 7/8 | 7/8 · 87.5% | 0 pp |
| Integration and throughput | 5/8 | 5/8 · 62.5% | 0 pp |
| Red delivery and reliability | 2/6 | 2/6 · 33.3% | 0 pp |
| Beyond Red | 0/6 | 0/6 · 0% | 0 pp |

[Dashboard](http://127.0.0.1:8840/) · [Starter history](http://127.0.0.1:8840/game-time-history.html#starter-history-title) · [Verification and source hashes](../evidence/starter-project-review-20261212.json)
