# Inspect the December 14 player

The default package on main is the tested public baseline. The two patches in this directory include the maintained player changes and the experimental overrides for R115. The snapshots are for code review. Applying them changes the code and test suite. Private dependencies are still required for gameplay.

## Compare the builds in GitHub

- [November 19 solo release](../red-solo-2026-11-19/README.md)
- [December development source and tests](https://github.com/PeteAndrews1289/pokemon-red-completion-agent/tree/codex/red-development-20261214)
- [Experiment source index](SOURCE-INDEX.md)
- [Patch scope, commit IDs and SHA-256 digests](patches.json)

## Reconstruct the source locally

Start from a clean, disposable clone of main on Linux or WSL with line-ending conversion disabled. Run these commands from its root. Each step checks that the patch applies before changing the clone. Stop after the first patch for the maintained player. The second adds the R115 overrides and driver copies.

```sh
release=docs/releases/starter-league-2026-12-14
git apply --index --check "$release/01-maintained-player.patch"
git apply --index "$release/01-maintained-player.patch"
git apply --index --check "$release/02-r115.patch"
git apply --index "$release/02-r115.patch"
```

The patches preserve existing source whitespace, including some whitespace that Git warns about. The verification compared the resulting index against the published source trees for all paths in the manifest. The scripts and runtime modules are derived from the development branch. Driver files under the release directory are reference copies. Local dependencies such as private native runtime paths are represented by placeholders.

[R115 source manifest](https://github.com/PeteAndrews1289/pokemon-red-completion-agent/blob/69064a7157a6ff79fad280dd38b226f60b9e2771/STUDY-SOURCE.json) · [Original report fingerprints](report-hashes.json)

## Verification scope

The release branch passed its local Python 3.11 non-integration suite with 30,210 passes, 189 skips and one expected failure. The development suite produced 34,420 passes, 245 skips, one expected failure and 92 failures. All 92 failing test names also failed in the corresponding files on the original November 19 development branch. Static checks reported 5,940 lint findings and 115 type errors on the development snapshot, compared with 5,529 and 82 on that earlier branch. The archive is a record of the research in progress.
