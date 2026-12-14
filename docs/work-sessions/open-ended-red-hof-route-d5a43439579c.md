# Pokémon Red routing test and publication assessment

Hall of Fame at 67:02:44 on the cartridge and 2:15:08 elapsed, with 0 external continuations. Against the previous build this was 0:26:11 faster in real time, with the same cartridge time.

The local player ran on seed 202611161702301 using build `d5a43439579cc93cd103111bf35b338777e1b6ffddecbc8e5c15471d856a5cb8`. The previous uninterrupted campaign took 67:02:44 cartridge and 2:41:19 elapsed. The earlier 1:54:50 wall benchmark used a different build and finished in 81:32:44 on the cartridge.

## Where time changed

| Milestone | New cartridge | Previous cartridge | New elapsed | Previous elapsed |
|---|---:|---:|---:|---:|
| Brock · Boulder Badge | 1:57:44 | 1:57:44 | 0:02:11 | 0:02:12 |
| Misty · Cascade Badge | 6:08:52 | 6:08:52 | 0:04:40 | 0:04:41 |
| Lt. Surge · Thunder Badge | 9:46:47 | 9:46:47 | 0:12:46 | 0:12:33 |
| Erika · Rainbow Badge | 14:43:27 | 14:43:27 | 0:21:18 | 0:20:47 |
| Fuji rescued · Poké Flute | 17:30:47 | 17:30:47 | 0:31:57 | 0:31:15 |
| Surf obtained | 33:40:10 | 33:40:10 | 1:05:52 | 1:04:20 |
| Silph liberated | 37:27:08 | 37:27:08 | 1:13:28 | 1:11:52 |
| Giovanni · Earth Badge | 38:17:05 | 38:17:05 | 1:15:57 | 1:14:22 |
| Victory Road crossed | 39:19:06 | 39:19:06 | 1:34:50 | 1:51:38 |
| Lorelei defeated | 51:34:18 | 51:34:18 | 1:48:30 | 2:11:36 |
| Bruno defeated | 51:44:58 | 51:44:58 | 1:49:54 | 2:12:56 |
| Agatha defeated | 56:27:52 | 56:27:52 | 1:56:54 | 2:21:32 |
| Lance defeated | 61:02:21 | 61:02:21 | 2:05:03 | 2:30:03 |
| Champion defeated | 67:02:44 | 67:02:44 | 2:15:08 | 2:41:19 |
| Hall of Fame | 67:02:44 | 67:02:44 | 2:15:08 | 2:41:19 |

Giovanni to Victory Road took 0:18:53 wall time in the fresh campaign, versus 0:37:16 previously. The earlier matched copies took 16:54 and 32:54. Startup, ordinary game losses, recovery and any external downtime all count in the full-run wall clock.

## Accounting

The retained action ledgers contain 949 outcomes for the new build and 949 for the previous build. Across 949 paired positions, 882 terminal emulator-state hashes matched. At 935 positions, the action kind, objective, phase, observed cost and verification matched.

The native outcome logs flagged 46 ordinary setbacks on this run and 46 on the reference. The clocks and costs include those outcomes.

At action boundaries with an explicit battle outcome, the runner logged 78 wins and 14 losses. This count covers battles with that outcome field; a longer scripted action can contain additional encounters.

Both campaigns used an accelerated emulator on a shared Windows host. During this run, clean file-cache pages were reclaimed from a stopped campaign and later from the live cgroup. The matched replay and full-run measurements are reported separately because host load can change real time.

All 34 milestones earned in both runs showed identical cartridge times. Across 949 decisions, 949 matched on selected kind, objective, model option kind, observed cost and verification. The selected menu index matched at 934 decisions. The phase record in the stricter comparison above can include real execution timing.

One fresh campaign started. The resource ledger retains 1 worker execution(s). The runner recorded 949 decisions, 182,486 controller actions, 14,512,008 emulator frames, 165 heals and 289,432 in cash debits. It reached Hall with 18 registered species. Runtime LLM calls and fits were zero. The parked solo save still matches its original SHA-256.

The dashboard contains 40 milestone slots. 34 were reached before the Hall finish. The full machine-readable result retains the pending collection milestones. No separate 124-species claim is made for this speed run.

Next decision. Run a prospectively declared paired comparison on held-out boot timings, starting from power-on with the existing frozen and baseline builds. Verify both clocks, all losses and intervention counts.

Workstream checklists were unchanged. Execution 100%, choices 75%, learning 62.5%, integration 62.5%, delivery 16.7%, transfer 0%. Each change was zero percentage points.

## Video and publication brief

**Editorial decision.** Make the video and publish a companion technical report. The case for a peer-reviewed systems or evaluation paper is credible if the result holds on held-out starts. The central question is how much progress came from the player choosing better and how much came from the software doing the same work faster.

### Closest public work

| Project | What the authors demonstrated | What it means for this project |
|---|---|---|
| Peter Whidden and collaborators | Whidden's original Pokémon Red video passed 10 million views. Pleines and colleagues later published a deep-RL baseline through Cerulean City. A separate report by the Rubinstein team describes winning Red with some scripts enabled. | This is an established audience and research topic. Explain the different observations, training conditions and supplied skills before comparing results. [Original video](https://www.youtube.com/watch?v=DcYLT37ImBY) · [Pleines et al.](https://arxiv.org/abs/2502.19920) · [Rubinstein team's results](https://drubinstein.github.io/pokerl/docs/chapter-4/results/) |
| Kyle Coburn and Michael Jondahl, PokéBot | Their automated Gen I speedrunner documented a 1:50:14 Red any% glitchless personal best in 2015, seed replay and in-game splits. | Speed, streaming, splits and deterministic replay all have prior art. An accelerated emulator's wall time belongs in a separate comparison from a speedrun category record. [PokéBot records and method](https://github.com/bouletmarc/PokeBot) |
| Christian Mathiesen, Jev Plays Pokémon Red | A decision model chose from legal options constructed from game memory. The project reports a 37h 40m win, 16 team wipes and 15 League attempts. Its harness supports a checkpoint fallback. A separate Claude/Jev fork logged five-minute code revisions during play and examined how much choice the harness took over. | This is the closest architectural comparison I found. State reading, option selection, recording losses and inspecting harness authority have clear precedents. The frozen local player and matched cartridge-state experiments give this report a sharper question. [Original project](https://github.com/christianmat/jev-pokemon) · [Fork's run log and analysis](https://claude-and-jev-play-pokemon.singlepageapp.co/) |
| Joel Zhang, Gemini Plays Pokémon | Google's Gemini 2.5 report describes a Pokémon Blue finish after 813 hours while the harness was developed, then a second finish in 406.5 hours with a fixed harness. | Even the develop-then-freeze comparison has precedent. Different games, interfaces, inference latencies and emulator speeds make a cross-project time ranking misleading. [Gemini 2.5 technical report](https://storage.googleapis.com/deepmind-media/gemini/gemini_v2_5_report.pdf) |
| PokéAgent Challenge | The organizers benchmark Pokémon Emerald speedrunning with milestones, time and action counts. They ask entrants to disclose access to game state, tools, memory, feedback and fine-tuning. | Use those disclosures as headings in the paper. Emerald would be a future transfer test under different rules. Red timings alone cannot place on its leaderboard. [Official speedrunning track](https://pokeagentchallenge.com/speedrunning.html) · [Challenge paper](https://arxiv.org/abs/2603.15563) |
| afk-sapien, PokeSim | The project describes self-hosted Red and Blue adventures through the Hall of Fame, automatic collection, a browser viewer and cross-game trades. Its default postgame options include custom gifts and repeatable encounters. | Local play and automated collection already exist. Spell out the 124-species route and earned-resource rules so readers can tell what your collection result measures. [Author's README](https://github.com/afk-sapien/PokeSim) |

This is a targeted comparison of public projects and primary reports, reviewed November 22, 2026. I did not independently reproduce the other teams' runs. The evidence supports a distinctive case study. Priority or world-record claims would need a different search and matched rules.

### The video I would make

**Suggested title** *My Pokémon AI Saved 14 Hours. Why Did It Take Longer?*

1. **Open on two Hall screens.** Show 81:32:44 and 67:02:44 on the cartridges. Reveal the wall clocks, 1:54:50 and 2:41:19. The viewer can see the paradox before hearing an explanation.
2. **Show one actual choice.** Use the point where the player can continue toward Fuchsia or return to Silph. Put the observed options beside the game. Label who picked the goal, who pressed the buttons and which safeguards were supplied. Briefly show a rejected change, such as switching earlier at Agatha. This makes the failed experiments part of the explanation.
3. **Replay Victory Road side by side.** Start from the same save. Overlay both clocks and the 21 chosen actions. The baseline takes 32:54; the candidate takes 16:54. Pause on a moment when both game screens are still while the computer prices possible routes. Every resulting save in the paired replays matches byte for byte.
4. **End on the fresh run.** Reveal the observed whole-run result, including any setbacks. A discrepancy between the isolated gain and the campaign gain is a finding worth showing. Use the result table above for the actual numbers.

Your public work also gives this a personal opening for a longer film. The earlier pixels-and-buttons project recorded **8,236,144 actions** and finished with **zero skills meeting its frozen competence threshold**. The current completion agent is a different design. Its four same-seed development saves earned Hall plus the declared 124 species with external continuations. The newer uninterrupted speed tests stop at Hall. Those three facts make the progression understandable without blending separate experiments. [Earlier project's final evaluation](https://github.com/PeteAndrews1289/pokemon-red-ai) · [Completion agent and collection evidence](https://github.com/PeteAndrews1289/pokemon-red-completion-agent)

### Publication decision

A technical article is ready now. The strongest result is specific and independently checkable inside the project: for a frozen learned player and the same opening, routing work fell enough to save sixteen minutes over one stretch while all 21 selected actions, their costs and terminal states matched. Report cartridge ticks, wall time, model-visible information, deterministic support, teacher use, operator interventions and emulator settings. Publish aggregate split tables and verification code that accepts a reader-supplied ROM. The public completion-agent repository already gives readers a starting point. [Project repository](https://github.com/PeteAndrews1289/pokemon-red-completion-agent)

For peer review, frame the submission as **measuring decision quality separately from execution overhead in a long-horizon hybrid game agent**. A game-AI venue such as AIIDE is a plausible audience. A submission that claims portable learning needs more evidence than a single well-measured systems case. [AIIDE proceedings and scope](https://ojs.aaai.org/index.php/AIIDE)

- Freeze the search, selection and execution rules, then preregister several held-out boot timings. Pair each build on each start, keep host settings fixed, alternate run order and count every failure and retry. Report paired deltas, their spread, and the denominator. Repetitions on one seed measure timing noise; different boot timings still share the same game and map.
- For a learning claim, compare the learned selector with a simple fixed rule given exactly the same legal options, information, budgets and mechanics. Separately remove the routing optimization while keeping the selector fixed. This tests which component earned each gain.
- For the strongest collection claim, finish Champion and 124 on a single fresh, frozen save without external continuation. A second title or unfamiliar map would support a later transfer claim. Independent reproduction from a clean setup would strengthen either paper.
