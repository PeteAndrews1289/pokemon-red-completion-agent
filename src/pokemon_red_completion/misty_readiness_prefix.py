"""Authenticate and compare the three native outcomes before the Misty decision."""
from copy import deepcopy
from hashlib import sha256
from math import isfinite
import json

from .provenance import canonical_sha256
from .red_sequence_receipts import read_sequence_prefix

MODE = "exact_native_prefix_and_own_sequence_receipts_v2"


def _load(path):
    return json.loads(path.read_bytes())


def _file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _project_choice(choice, context):
    projected = deepcopy(choice)
    if "sequence" in projected:
        _need(context is not None and projected["sequence"]["context_sha256"] == canonical_sha256(context),
              "Stored parent context hash was not recomputed from its own full context")
        del projected["sequence"]["context_sha256"]
    return projected


def _project_selection(step, plan_sha, source_sha, boundary_sha, past, intent=None, branch=None):
    if intent is None:
        intent = _load(step/"intent.json")
    projected = deepcopy(intent)
    context = intent.get("sequence_context")
    if context is not None:
        token = canonical_sha256(dict(source_sha256=source_sha, plan_sha256=plan_sha,
                                      boundary_sha256=boundary_sha, outcome_sha256=list(past)))
        _need(context.get("prefix_sha256") == token, "Selection token disagrees with its complete authenticated prefix")
        del projected["sequence_context"]["prefix_sha256"]
    branch_path = step/"story-branch-private.json"
    if branch is None and branch_path.is_file():
        branch = _load(branch_path)
    branch_projection = deepcopy(branch)
    if branch_projection is not None:
        branch_projection["parent_choice"] = _project_choice(branch["parent_choice"], context)
    return projected, branch_projection, context


def _remove_host_time(mapping, names):
    for key in names:
        if key in mapping:
            value = mapping.pop(key)
            _need(value is None or (type(value) in (int,float) and isfinite(value) and value >= 0),
                  "Invalid incidental wall-clock timing")


def _project_native_outcome(step, row, context):
    projected = deepcopy(row)
    _remove_host_time(projected, ("elapsed_seconds",))
    if "phase_seconds" in projected:
        phase = projected.pop("phase_seconds")
        _need(set(phase) == {"execution", "menu_and_boundary_observation", "outcome_diagnostics", "selection_and_receipt",
                             "selection_diagnostics", "terminal_observation", "verification"}, "Unexpected host phases")
        _remove_host_time(phase, tuple(phase))
    review = projected.get("diagnostic_review") or {}
    _remove_host_time(review.get("cost_comparison") or {}, ("execution_seconds",))
    for member in (review.get("preparation_efficiency") or {}).get("retained_members") or ():
        _remove_host_time(member, ("xp_per_execution_second",))
    projected["choice"] = _project_choice(row["choice"], context)
    evidence = projected.get("evidence") or {}
    battle = (evidence.get("battle") or {}).get("episode")
    manifest_ref = None
    if battle is not None:
        expected = battle.pop("manifest_sha256")
        segment, campaign = step.parents[2], step.parents[4]
        found = [file for parent in ("battles", "gym-trainer-5b8e3d2ca06a024b9026a9ac4e7c2529fad66a79480efed239ef6d8c02481231")
                 for file in (segment/parent).glob("battle-*/initial.state.json") if _file_sha(file) == expected]
        _need(len(found) == 1, "Battle receipt did not bind its actual native manifest")
        actual = _load(found[0])
        _need(actual["root_lineage_id"] == campaign.name and _file_sha(found[0].with_name("initial.state")) == actual["state_sha256"],
              "Battle manifest did not authenticate its own campaign and native bytes")
        del actual["root_lineage_id"]
        _need(battle["capture_id"] == actual["capture_id"], "Battle capture identity differs")
        battle["authenticated_native_manifest"] = actual
        manifest_ref = dict(relative=found[0].relative_to(segment).as_posix(), sha256=expected)
        _remove_host_time(battle, ("elapsed_ns", "execution_elapsed_ns", "policy_elapsed_ns", "observation_and_logging_elapsed_ns"))
        _remove_host_time(battle["metrics"], ("policy_latency_ns_max", "policy_latency_ns_mean", "policy_latency_ns_min"))
        for turn in battle["decisions"]:
            _remove_host_time(turn, ("execution_elapsed_ns", "policy_elapsed_ns"))
    return projected, manifest_ref


def authenticate(step, *, own_collector=None):
    """Validate stock replay receipts and produce a narrowly normalized semantic digest."""
    episode, campaign = step.parent, step.parents[4]
    plan = _load(episode/"plan.json")
    plan_sha = canonical_sha256(plan)
    declaration = _load(episode/"sequence/declaration.json")
    source = declaration["source_sha256"]
    native_sha = _file_sha(step/"before.state")
    _need(declaration["behavior_plan_sha256"] == plan_sha and declaration["behavior_model_sha256"] == plan["model_sha256"],
          "Live sequence declaration does not bind its complete plan and model")
    _need(source == plan["provenance"]["source"]["state_sha256"], "Sequence origin differs from native plan")
    realized = _load(campaign/"REALIZED-CONFIGURATION.json")
    physiology = deepcopy(plan)
    configuration = physiology["provenance"]["source"]
    _need(configuration["configuration_sha256"] == canonical_sha256(realized) and realized["origin_id"] == campaign.name,
          "Readiness sequence plan lacks its own realized configuration")
    _need(configuration["origin_sha256"] == _file_sha(campaign/"bootstrap/power-on.state"),
          "Readiness prefix lacks the genuine native power-on origin")
    del configuration["configuration_sha256"]
    del configuration["experiment_sha256"]
    del realized["origin_id"]

    prior = []
    retained = []
    semantics = []
    for ordinal in range(3):
        earlier = episode/f"step-{ordinal:03d}"
        row = _load(earlier/"outcome.json")
        digest = canonical_sha256(row)
        receipt = _load(episode/"sequence"/f"receipt-{ordinal:03d}.json")
        _need(receipt == dict(schema="pokemon.player.sequence-prefix.v1", ordinal=ordinal, outcome_sha256=digest,
                              prefix_sha256=canonical_sha256(prior + [digest]), observed_cost=row["observed_cost"],
                              training_eligible=False), "Prefix receipt did not seal this full native outcome")
        start = _file_sha(earlier/"before.state")
        end = _file_sha(earlier/"terminal.state")
        expected_start = source if ordinal == 0 else semantics[-1]["terminal_sha256"]
        _need((start,end) == (row["before_state_sha256"],row["terminal_state_sha256"]) and start == expected_start,
              "Physical state hashes do not form the same uninterrupted native prefix")
        intent, branch, context = _project_selection(earlier, plan_sha, source, start, tuple(prior))
        projected, manifest = _project_native_outcome(earlier, row, context)
        semantics.append(dict(before_sha256=start, terminal_sha256=end, intent=intent, branch=branch,
                              realized_outcome=projected, execution=_load(earlier/"execution-started.json")))
        retained.append(dict(ordinal=ordinal, full_outcome_sha256=digest, manifest=manifest,
                             receipt_file_sha256=_file_sha(episode/"sequence"/f"receipt-{ordinal:03d}.json"),
                             before_sha256=start, terminal_sha256=end))
        prior.append(digest)
    _need(semantics[-1]["terminal_sha256"] == native_sha, "Last closed native state does not equal the current decision")
    if own_collector is not None:
        _need(own_collector.root == episode and own_collector.plan_sha == plan_sha and own_collector.source == source
              and own_collector.receipts == tuple(prior) and len(own_collector.outcomes) == len(prior),
              "The live collector did not independently witness the same receipt prefix")
        _need([canonical_sha256(x) for x in own_collector.outcomes] == prior,
              "The in-memory full outcomes do not match the on-disk receipts")

    # The existing native reader independently verifies every prior decision,
    # binding, facts, controller costs and start/terminal byte chain.
    read_sequence_prefix(episode, expected_plan_sha256=plan_sha, source_sha256=source,
                         outcome_sha256=tuple(prior), boundary_sha256=native_sha)
    intent, branch, context = _project_selection(step, plan_sha, source, native_sha, tuple(prior))
    _need(context is not None and branch is not None, "The exact committed Misty record lost its context")
    evidence = dict(schema=MODE, physical_source_sha256=source, before_sha256=native_sha,
                    sequence_prefix_sha256=context["prefix_sha256"], own_plan_sha256=plan_sha,
                    own_receipt_chain=retained, own_context_sha256=canonical_sha256(context),
                    normalized_intent_sha256=canonical_sha256(intent), normalized_branch_sha256=canonical_sha256(branch),
                    normalized_prefix_sha256=canonical_sha256(dict(plan=physiology, configuration=realized, outcomes=semantics)),
                    native_inputs=0, native_workers=0, own_live_collector_authenticated=bool(own_collector is not None))
    return evidence, intent, branch

