"""RQ3 first-improvement hill climbing with logic-aware or random ordering.

The primary comparison uses standard mutation and strict improvements.
Plateau moves, tabu memory, restarts and frequency-based exploration are
independently configurable extensions. Stagnation tracks the global best.
Restart clears move memory and retains recently departed structures.
"""

import copy
import random
from time import perf_counter
from collections import deque

import networkx as nx

from mutations.mutation_functions import (
    constraint_aware_mutation,
    extract_constraint_dependencies,
    post_mutation_contraint_repair,
    standard_mutation,
    valid_dag,
)


# Search-level edit names -> mutation operator names
EDIT_TO_OPERATOR = {
    "edge_add": "edge_add",
    "edge_delete": "edge_delete",
    "edge_reverse": "edge_flip",
}

# Weights for the logic-aware priority function
DEFAULT_LANO_WEIGHTS = {
    # Variable-level features (logic-aware variable ordering)
    "constraint_count": 1.0,
    "constraint_type": 1.0,
    "relationships": 1.0,
    "interaction": 0.5,

    # Edit-level features
    "pair_link": 2.0,
    "violation_change": 3.0,

    # [Change] Disable the edit-frequency bonus in the primary comparison.
    # [Reasoning] With equal logical priorities, edit history should leave the random
    # tie-break intact.
    "exploration": 0.0,
}

# [Change] Keep direct-edge requirements for both primitive and derived rules.
# [Reasoning] A chain repeats logical evidence, so its derived rule carries half weight.
# Constraint type weights. A derived (chained) constraint is entailed
# by two others. Both rule types require a direct edge in the structural
# approximation, but derived evidence has less influence on the ranking.
PRIMITIVE_CONSTRAINT_WEIGHT = 1.0
DERIVED_CONSTRAINT_WEIGHT = 0.5

SCORE_TOLERANCE = 1e-9


# 1. LOGIC PROFILE (static analysis of the constraint set)
def is_derived_constraint(rule, logical_constraints):
    """
    A constraint  a=va -> c=vc  is derived if some intermediate b
    exists with  a=va -> b=vb  and  b=vb -> c=vc  in the set.

    This mirrors propagate_constraints() in the LCN generator.
    Constraints with multiple antecedents/consequents are treated
    as primitive.
    """
    # Only single-variable rules (A -> C) can be chained
    if len(rule["if"]) != 1 or len(rule["then"]) != 1:
        return False

    # Unpack the rule into  a=va -> c=vc
    (a, va), = rule["if"].items()
    (c, vc), = rule["then"].items()

    # Look for a first rule that starts the same way:  a=va -> b=vb
    for first in logical_constraints:
        # [Change] Skip chains whose first link has several consequents.
        # [Reasoning] The two-rule chain test needs one intermediate variable and value.
        if first is rule or first["if"] != {a: va} or len(first["then"]) != 1:
            continue

        (b, vb), = first["then"].items()

        # b must be a different, intermediate variable
        if b in (a, c):
            continue

        # ... and a second rule that finishes the chain:  b=vb -> c=vc
        for second in logical_constraints:
            if second["if"] == {b: vb} and second["then"] == {c: vc}:
                return True

    return False


def build_logic_profile(nodes, logical_constraints, weights=None):
    """
    Precompute the logic-aware information used by LANO.

    The constraint set does not change during search, so this is
    computed once per run.

    Returns a dict with:
        pair_weight:
            (source, target) -> constraint type weight of the strongest
            constraint linking source (antecedent) to target (consequent)
        variable_features:
            node -> raw feature values
        variable_priority:
            node -> logic-aware variable priority
        variable_order:
            nodes sorted from highest to lowest priority
    """
    logical_constraints = logical_constraints or []
    weights = weights or DEFAULT_LANO_WEIGHTS

    # Give every rule a weight: 1.0 if primitive, 0.5 if derived (chained)
    rule_weights = [
        DERIVED_CONSTRAINT_WEIGHT
        if is_derived_constraint(rule, logical_constraints)
        else PRIMITIVE_CONSTRAINT_WEIGHT
        for rule in logical_constraints
    ]

    # For every (if-variable, then-variable) pair, keep the strongest
    # rule weight linking them, e.g. ("X1", "X3") -> 1.0
    pair_weight = {}

    for rule, weight in zip(logical_constraints, rule_weights):
        for source in rule["if"]:
            for target in rule["then"]:
                if source == target:
                    continue
                pair_weight[(source, target)] = max(
                    pair_weight.get((source, target), 0.0),
                    weight,
                )

    # Undirected constraint graph, used for variable interaction
    constraint_graph = nx.Graph()
    constraint_graph.add_nodes_from(nodes)
    constraint_graph.add_edges_from(pair_weight.keys())

    # Raw feature values for each variable
    raw = {}

    for node in nodes:
        # Weights of all rules that mention this variable
        involved = [
            weight
            for rule, weight in zip(logical_constraints, rule_weights)
            if node in rule["if"] or node in rule["then"]
        ]

        # Other variables this variable shares a constraint with
        counterparts = {
            other
            for pair in pair_weight
            if node in pair
            for other in pair
            if other != node
        }

        raw[node] = {
            # number of logical constraints involving the variable
            "constraint_count": len(involved),

            # type of constraints involving it
            "constraint_type": sum(involved),

            # number of relationships affected by those constraints
            "relationships": len(counterparts),

            # interaction with other constrained variables
            "interaction": len(
                nx.node_connected_component(constraint_graph, node)
            ) - 1 if counterparts else 0,
        }

    # Normalise each feature to [0, 1] so the weights are comparable
    variable_priority = {}

    for node in nodes:
        priority = 0.0

        # Weighted sum of the normalised features
        for feature, value in raw[node].items():
            max_value = max(raw[n][feature] for n in nodes) or 1
            priority += weights[feature] * value / max_value

        variable_priority[node] = priority

    # Rescale so the most important variable has priority 1.0
    max_priority = max(variable_priority.values(), default=0.0) or 1.0
    variable_priority = {
        node: priority / max_priority
        for node, priority in variable_priority.items()
    }

    # The logic-aware variable ordering (most important first)
    variable_order = sorted(
        nodes,
        key=lambda node: variable_priority[node],
        reverse=True,
    )

    return {
        "pair_weight": pair_weight,
        # Pairs X -> Y that the constraints say should be edges
        "required_pairs": extract_constraint_dependencies(
            logical_constraints
        ),
        "variable_features": raw,
        "variable_priority": variable_priority,
        "variable_order": variable_order,
    }


def logic_aware_variable_ordering(nodes, logical_constraints):
    """
    Logic-aware variable ordering: variables ranked by how strongly
    they are involved in the logical constraints.

    Returns a list of (node, priority) from highest to lowest.
    """
    profile = build_logic_profile(nodes, logical_constraints)

    return [
        (node, profile["variable_priority"][node])
        for node in profile["variable_order"]
    ]


# 2. CANDIDATE GENERATION
def creates_cycle(edges, nodes):
    """
    True if the edge list contains a directed cycle.
    """
    # Build the directed graph and ask networkx if it is a DAG
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)

    return not nx.is_directed_acyclic_graph(graph)


def generate_candidate_edits(lcn_state):
    """
    Generate legal single-edge graph edits.

    Legal means the edit keeps the graph acyclic (standard GHC rule):
        edge_add      (u, v): neither orientation exists and v cannot
                              already reach u
        edge_delete   (u, v): u -> v exists
        edge_reverse  (u, v): u -> v exists and u -> v is the only
                              directed path from u to v

    This function proposes edits; it does not apply them.
    """
    nodes = lcn_state["nodes"]
    edges = set(map(tuple, lcn_state["edges"]))

    # Current graph, used to check for paths (i.e. possible cycles)
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)

    # [Change] Apply the RQ2 parent cap when generating legal neighbours.
    # [Reasoning] An addition gives the target a parent. A reversal gives the source a
    # parent.
    parent_cap = lcn_state.get("max_in_degree")

    # Consider every ordered pair of variables
    for source in nodes:
        for target in nodes:

            if source == target:
                continue

            edge = (source, target)

            if edge in edges:
                # An existing edge can always be deleted
                yield {"type": "edge_delete", "edge": edge}

                # Reversing is only safe if there is no other route
                # from source to target (otherwise it makes a cycle)
                graph.remove_edge(source, target)
                reversible = not nx.has_path(graph, source, target)
                graph.add_edge(source, target)

                if reversible and (parent_cap is None or graph.in_degree(source) < parent_cap):
                    yield {"type": "edge_reverse", "edge": edge}

            elif (target, source) not in edges and (
                parent_cap is None or graph.in_degree(target) < parent_cap
            ):
                # Adding source -> target is only safe if target
                # cannot already reach source
                if not nx.has_path(graph, target, source):
                    yield {"type": "edge_add", "edge": edge}


def edit_key(edit):
    # A hashable id for an edit, e.g. ("edge_add", "X1", "X2")
    source, target = edit["edge"]
    return (edit["type"], source, target)


def inverse_edit_key(edit):
    """
    The edit that would undo `edit`. Used for the tabu list.
    """
    source, target = edit["edge"]

    # Adding is undone by deleting, and vice versa
    if edit["type"] == "edge_add":
        return ("edge_delete", source, target)

    if edit["type"] == "edge_delete":
        return ("edge_add", source, target)

    # Reversing X -> Y is undone by reversing Y -> X
    return ("edge_reverse", target, source)


# 3. LOGIC-AWARE PRIORITY
def violation_change(edit, edge_set, profile):
    """
    Change in weighted structural violations caused by the edit.

    Uses the same structural interpretation of feasibility as the
    constraint-aware mutations: a constraint X -> Y is satisfied
    structurally when the directed edge X -> Y is present.

    Negative values mean the edit removes violations, positive values
    mean it creates them. Only the (source, target) pair changes, so
    this is computed locally.
    """
    source, target = edit["edge"]
    pair_weight = profile["pair_weight"]
    required = profile["required_pairs"]

    # How much a missing required pair counts as a violation
    def weight(pair):
        return pair_weight.get(pair, PRIMITIVE_CONSTRAINT_WEIGHT)

    forward = (source, target)
    backward = (target, source)

    change = 0.0

    if edit["type"] == "edge_add":
        # Adding a required edge fixes a violation
        if forward in required:
            change -= weight(forward)

    elif edit["type"] == "edge_delete":
        # Deleting a required edge creates a violation
        if forward in required:
            change += weight(forward)

    elif edit["type"] == "edge_reverse":
        # Reversing removes source -> target and adds target -> source
        if forward in required:
            change += weight(forward)
        if backward in required:
            change -= weight(backward)

    return change


def logic_aware_edit_priority(
    edit,
    edge_set,
    profile,
    exploration_count=0,
    weights=None,
):
    """
    Logic-aware priority of a candidate edit. Higher is explored first.

        priority(e) = mean variable priority of the endpoints
                    + w_pair      * type weight of a constraint linking the pair
                    - w_violation * change in weighted structural violations
                    + w_explore   / (1 + times the edit has been considered)

    IMPORTANT:
    Constraint relevance is not a guarantee of improved logical
    consistency or a better Interval BIC score. It only determines
    the order in which edits are evaluated.
    """
    weights = weights or DEFAULT_LANO_WEIGHTS

    source, target = edit["edge"]
    variable_priority = profile["variable_priority"]
    pair_weight = profile["pair_weight"]

    # How important the two variables are (logic-aware variable ordering)
    variable_term = (
        variable_priority.get(source, 0.0)
        + variable_priority.get(target, 0.0)
    ) / 2

    # Whether a constraint directly links these two variables
    pair_term = max(
        pair_weight.get((source, target), 0.0),
        pair_weight.get((target, source), 0.0),
    )

    # Combine: important variables, linked pairs and edits that fix
    # violations rank higher; rarely tried edits get a small bonus
    return (
        variable_term
        + weights["pair_link"] * pair_term
        - weights["violation_change"] * violation_change(
            edit, edge_set, profile
        )
        + weights["exploration"] / (1.0 + exploration_count)
    )


def logic_aware_priority_queue(
    lcn_state,
    profile,
    exploration_counts=None,
    ordering="lano",
    rng=None,
    weights=None,
):
    """
    Rank candidate edits.

    ordering="lano":
        edits sorted by logic-aware priority. Ties are broken randomly,
        so edits with no logical relevance are explored in random order.

    ordering="random":
        uniformly shuffled neighbourhood (baseline GHC).

    The queue does not mutate the graph or calculate IBIC.
    """
    exploration_counts = exploration_counts or {}
    rng = rng or random.Random()

    # All legal edits from the current graph
    edits = list(generate_candidate_edits(lcn_state))

    # Baseline: try edits in a random order
    if ordering == "random":
        rng.shuffle(edits)
        return edits

    if ordering != "lano":
        raise ValueError("ordering must be 'lano' or 'random'")

    edge_set = set(map(tuple, lcn_state["edges"]))

    # Score every edit; the random number breaks ties between
    # edits with equal priority
    ranked = [
        (
            logic_aware_edit_priority(
                edit,
                edge_set,
                profile,
                exploration_counts.get(edit_key(edit), 0),
                weights,
            ),
            rng.random(),
            edit,
        )
        for edit in edits
    ]

    # Highest priority first
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

    return [edit for _, _, edit in ranked]


# 4. MUTATION OPERATOR DISPATCH
# [Change] Use standard mutation by default for a ranked proposal.
# [Reasoning] This evaluates the single edit whose priority LANO computed.
def apply_ordered_mutation(lcn_state, candidate_edit, mutation_strategy="standard"):
    """
    Apply the SPECIFIC candidate_edit selected by LANO using one of the
    existing mutation operators.

    Returns the candidate state, or None if the operator rejected the
    edit (the state was returned unchanged).
    """
    # Translate the edit name to the operator's name (reverse -> flip)
    mutation_type = EDIT_TO_OPERATOR[candidate_edit["type"]]
    edge = candidate_edit["edge"]
    # [Change] Pass None to the RQ2 operator when the rule index is absent.
    # [Reasoning] None triggers a scan of incident rules. An empty index skips that
    # scan.
    constraint_index = lcn_state.get("constraint_index")

    # Hand the chosen edge to the existing RQ2 mutation operator
    if mutation_strategy == "standard":
        candidate = standard_mutation(
            lcn_state, mutation_type, edge=edge
        )

    elif mutation_strategy == "constraint":
        candidate = constraint_aware_mutation(
            lcn_state, constraint_index, mutation_type, edge=edge
        )

    elif mutation_strategy == "repair":
        # [Change] Run targeted RQ3 repair on local/incident rules even when a parent
        # cap is configured, then enforce valid_dag with the parent cap below.
        # [Reasoning] mutation_functions.post_mutation_contraint_repair checks all
        # global rules whenever "max_in_degree" is present in lcn_state, which blocks
        # repair from incomplete empty/random RQ3 starts without touching RQ2 code.
        repair_state = (
            {k: v for k, v in lcn_state.items() if k != "max_in_degree"}
            if "max_in_degree" in lcn_state
            else lcn_state
        )
        candidate = post_mutation_contraint_repair(
            repair_state, constraint_index, mutation_type, edge=edge
        )
        if candidate is repair_state:
            return None
        if "max_in_degree" in lcn_state:
            candidate["max_in_degree"] = lcn_state["max_in_degree"]
        if not valid_dag(candidate["nodes"], candidate["edges"], lcn_state.get("max_in_degree")):
            return None

    else:
        raise ValueError(f"Unknown strategy: {mutation_strategy}")

    # [Change] Compare normalised edge sets after mutation.
    # [Reasoning] Repair can reproduce the incumbent, and stored edges can be lists or
    # tuples.
    if candidate is lcn_state or structure_signature(candidate) == structure_signature(lcn_state):
        return None

    return candidate


# 5. DIVERSIFICATION
def structure_signature(lcn_state):
    # A hashable fingerprint of the graph (its set of edges)
    return frozenset(map(tuple, lcn_state["edges"]))


# [Change] Represent realised transitions as edge-set differences move(X, Y).
# [Reasoning] Stall-removal steps and post-mutation repair can alter multiple edges
# in one step, matching Algorithm 3 (Scan) in algorithm_tex/rq3_algorithm.tex.
def structure_move(from_edges, to_edges):
    return (
        frozenset(from_edges - to_edges),
        frozenset(to_edges - from_edges),
    )


def perturb_structure(lcn_state, num_edits, mutation_strategy, rng):
    """
    Apply `num_edits` random legal edits (through the same mutation
    operator) to diversify the search after stagnation.
    """
    # [Change] Keep the public perturbation helper returning a graph.
    # [Reasoning] Only the search diagnostics need the additional proposal count.
    state, _ = _perturb_with_count(lcn_state, num_edits, mutation_strategy, rng)
    return state


def _perturb_with_count(lcn_state, num_edits, mutation_strategy, rng):
    state = copy.deepcopy(lcn_state)
    examined = 0
    for _ in range(num_edits):
        # Pick legal edits in random order ...
        edits = list(generate_candidate_edits(state))
        rng.shuffle(edits)

        # ... and apply the first one the operator accepts
        for edit in edits:
            # [Change] Count each restart proposal before applying the operator.
            # [Reasoning] Rejected attempts also cost work, even though perturbation
            # spends no score evaluations.
            examined += 1
            candidate = apply_ordered_mutation(state, edit, mutation_strategy)

            if candidate is None or creates_cycle(candidate["edges"], state["nodes"]):
                continue

            state = candidate
            break

    return state, examined


def random_initial_structure(initial_state, rng, expected_edges=None):
    """
    Random DAG initialisation.

    Starting from a random structure (rather than the empty graph)
    forces the search to delete and reverse edges as well as add them,
    which makes local optima more likely.

    A random variable order is drawn and each forward pair is added
    with probability p, chosen so the expected number of edges is
    `expected_edges` (default: n, i.e. a sparse graph). Following the
    order guarantees acyclicity.

    The graph is built directly, not through a mutation operator,
    since initialisation is not a mutation.
    """
    state = copy.deepcopy(initial_state)
    nodes = list(state["nodes"])
    n = len(nodes)

    if n < 2:
        state["edges"] = []
        return state

    if expected_edges is None:
        expected_edges = n

    # Probability of each possible edge, so we get about expected_edges
    edge_prob = min(1.0, expected_edges / (n * (n - 1) / 2))

    # Random variable order; edges only go "forward" in this order,
    # so no cycle can be created
    order = nodes[:]
    rng.shuffle(order)

    # [Change] Cap each child's parent count during random initialisation.
    # [Reasoning] A graph drawn in topological order can still exceed the RQ2 parent
    # limit.
    parent_cap = state.get("max_in_degree")
    parent_counts = dict.fromkeys(nodes, 0)
    state["edges"] = []
    for i, parent in enumerate(order):
        for child in order[i + 1:]:
            if parent_cap is not None and parent_counts[child] >= parent_cap:
                continue
            if rng.random() < edge_prob:
                state["edges"].append((parent, child))
                parent_counts[child] += 1

    return state


def resolve_search_limits(
    num_nodes,
    stagnation_limit=None,
    max_plateau_moves=None,
    max_total_plateau_moves=None,
    tabu_size=None,
    perturbation_size=None,
    max_stall_attempts=None,
):
    """
    Fill limits left as None with values scaled to the number of
    variables n.
    """
    n = max(num_nodes, 1)

    # Defaults grow with the number of variables n
    # [Change] Add max_stall_attempts (H, default n) for Algorithm 2 (ClimbStep).
    limits = {
        "stagnation_limit": 2 * n if stagnation_limit is None else stagnation_limit,
        "max_plateau_moves": n if max_plateau_moves is None else max_plateau_moves,
        "max_total_plateau_moves": (
            3 * n if max_total_plateau_moves is None else max_total_plateau_moves
        ),
        "tabu_size": 2 * n if tabu_size is None else tabu_size,
        "perturbation_size": (
            max(2, n // 4) if perturbation_size is None else perturbation_size
        ),
        "max_stall_attempts": n if max_stall_attempts is None else max_stall_attempts,
    }

    if limits["stagnation_limit"] < 1:
        raise ValueError("stagnation_limit must be positive.")

    if any(
        limits[name] < 0
        for name in (
            "max_plateau_moves",
            "max_total_plateau_moves",
            "tabu_size",
            "perturbation_size",
            "max_stall_attempts",
        )
    ):
        raise ValueError("Search limits cannot be negative.")

    return limits


# 6. LA-GHC
# [Change] Start both orderings with strict improvement and with plateau, tabu and
# restarts disabled.
# [Reasoning] These shared defaults isolate the effect of ordering in the primary
# comparison.
def logic_aware_greedy_hill_climbing(
    samples_df,
    aggregate_table,
    initial_state,
    score_function,
    mutation_strategy="standard",
    ordering="lano",
    max_evaluations=500,
    max_iter=None,
    stagnation_limit=None,
    allow_plateau=False,
    max_plateau_moves=None,
    max_total_plateau_moves=None,
    tabu_size=0,
    max_restarts=0,
    perturbation_size=None,
    scoring="mid",
    lano_weights=None,
    seed=None,
    max_stall_attempts=None,
):
    """
    Logic-Aware Variable-Ordered Greedy Hill Climbing.

    initial_state:
        Learner's starting state (nodes, edges, logical_constraints,
        constraint_index), e.g. from initialise_structure() in RQ2.

    score_function:
        score_function(state, samples_df, aggregate_table, scoring)
        returning Interval BIC (e.g. score_structure from RQ2).

    ordering:
        "lano" for LA-GHC, "random" for the baseline GHC with the same
        tabu, plateau and restart policies.

    max_evaluations:
        Budget of score_function calls. This is the main stopping
        criterion and makes comparisons between procedures fair.

    Limits left as None are scaled to the number of variables
    (see resolve_search_limits).

    Returns:
        best_state:
            Highest-scoring graph found.

        trajectory:
            Current score after every score evaluation.

        diagnostics:
            Search statistics, including stagnation and moves.
    """
    # [Change] Time the search from entry, including logic-profile construction.
    # [Reasoning] Equal score budgets can mask differences in ranking and mutation
    # costs.
    started = perf_counter()
    # [Change] Reserve an evaluation for the starting graph and default the iteration
    # cap to the budget.
    # [Reasoning] Every successful primary step consumes an evaluation, so that cap
    # permits the full run.
    if max_evaluations < 1:
        raise ValueError("max_evaluations must include the initial score.")
    if max_iter is None:
        max_iter = max_evaluations
    if max_iter < 1:
        raise ValueError("max_iter must be positive.")
    # [Change] Overlay the requested weights on the primary defaults.
    # [Reasoning] A sensitivity run can vary one weight while holding the others fixed.
    lano_weights = {**DEFAULT_LANO_WEIGHTS, **(lano_weights or {})}
    if max_restarts < 0:
        raise ValueError("max_restarts cannot be negative.")

    # Own random generator, so runs are reproducible with a seed
    rng = random.Random(seed)

    # Current graph S (edges stored as tuples)
    current = copy.deepcopy(initial_state)
    current["edges"] = [tuple(edge) for edge in current["edges"]]
    nodes = current["nodes"]

    # [Change] Validate the supplied start with the shared RQ2 DAG and parent-cap check.
    # [Reasoning] The initial graph is scored before any mutation runs its own validity
    # checks.
    if not valid_dag(nodes, current["edges"], current.get("max_in_degree")):
        raise ValueError("Initial structure must be a DAG respecting the parent cap.")

    # Work out all search limits (scaled to network size if not given)
    limits = resolve_search_limits(
        len(nodes),
        stagnation_limit=stagnation_limit,
        max_plateau_moves=max_plateau_moves,
        max_total_plateau_moves=max_total_plateau_moves,
        tabu_size=tabu_size,
        perturbation_size=perturbation_size,
        max_stall_attempts=max_stall_attempts,
    )
    stagnation_limit = limits["stagnation_limit"]
    max_plateau_moves = limits["max_plateau_moves"]
    max_total_plateau_moves = limits["max_total_plateau_moves"]
    tabu_size = limits["tabu_size"]
    perturbation_size = limits["perturbation_size"]
    max_stall_attempts = limits["max_stall_attempts"]
    parent_cap = current.get("max_in_degree")

    # Analyse the constraints once (they don't change during search)
    profile = build_logic_profile(
        nodes, current.get("logical_constraints", []), lano_weights
    )

    evaluations = 0
    trajectory = []

    # Score a graph with IBIC and count it against the budget
    def evaluate(state):
        nonlocal evaluations
        evaluations += 1
        return score_function(state, samples_df, aggregate_table, scoring)

    # Evaluate IBIC(S) and set S_best = S
    current_score = evaluate(current)
    trajectory.append(current_score)

    best_state = copy.deepcopy(current)
    best_score = current_score
    best_found_at = evaluations

    # Tabu lists: oldest entries drop off automatically (maxlen)
    tabu_moves = deque(maxlen=tabu_size)
    tabu_structures = deque(maxlen=tabu_size)

    # How many times each edit has been tried (for the exploration bonus)
    exploration_counts = {}

    # Counters for limits and diagnostics
    stagnation = 0
    plateau_moves = 0
    cycle_plateau_moves = 0
    restart_examined = 0
    iterations = 0
    restarts = 0
    accepted_uphill = 0
    accepted_neutral = 0
    rejected_candidates = 0
    rejected_by_operator = 0
    rejected_cyclic = 0
    rejected_tabu = 0
    termination_reason = "max_iterations"

    # [Change] Implement Algorithm 3 (Scan) and Algorithm 2 (ClimbStep) from
    # algorithm_tex/rq3_algorithm.tex: scan candidates built from a working graph,
    # check full run feasibility and edge-difference tabu moves against the incumbent,
    # and on a stalled ordinary scan attempt up to H edits after removing one random arc.
    def scan_neighbourhood(working_state, attempt_limit=None):
        nonlocal evaluations, current, current_score, best_state, best_score, best_found_at
        nonlocal plateau_moves, cycle_plateau_moves
        nonlocal accepted_uphill, accepted_neutral, rejected_candidates
        nonlocal rejected_by_operator, rejected_cyclic, rejected_tabu

        ordered_edits = logic_aware_priority_queue(
            working_state,
            profile,
            exploration_counts=exploration_counts,
            ordering=ordering,
            rng=rng,
            weights=lano_weights,
        )
        edits_to_try = (
            ordered_edits if attempt_limit is None else ordered_edits[:attempt_limit]
        )

        current_signature = structure_signature(current)
        # Preserve any required arcs already satisfied by the incumbent S (matters
        # when ClimbStep removes an arc from working copy W).
        required_in_current = (
            profile["required_pairs"] & current_signature
            if mutation_strategy in ("constraint", "repair")
            else set()
        )

        for edit in edits_to_try:
            if evaluations >= max_evaluations:
                break

            key = edit_key(edit)
            exploration_counts[key] = exploration_counts.get(key, 0) + 1

            candidate = apply_ordered_mutation(
                working_state, edit, mutation_strategy
            )

            if candidate is None:
                rejected_by_operator += 1
                continue

            candidate_signature = structure_signature(candidate)

            # Skip candidates whose edge set matches the incumbent S (e.g. re-adding
            # the arc temporarily removed in ClimbStep).
            if candidate_signature == current_signature:
                rejected_by_operator += 1
                continue

            # Check full run feasibility (fixed nodes, acyclicity, parent cap, and
            # required edges already held by S) before spending an evaluation.
            if not valid_dag(nodes, candidate["edges"], parent_cap):
                if creates_cycle(candidate["edges"], nodes):
                    rejected_cyclic += 1
                else:
                    rejected_by_operator += 1
                continue

            if required_in_current and not required_in_current.issubset(candidate_signature):
                rejected_by_operator += 1
                continue

            if candidate_signature in tabu_structures:
                rejected_tabu += 1
                continue

            candidate_score = evaluate(candidate)
            trajectory.append(current_score)

            if (
                structure_move(current_signature, candidate_signature) in tabu_moves
                and candidate_score <= best_score + SCORE_TOLERANCE
            ):
                rejected_tabu += 1
                continue

            if candidate_score > current_score + SCORE_TOLERANCE:
                accepted_uphill += 1
                plateau_moves = 0

            elif (
                allow_plateau
                and abs(candidate_score - current_score) <= SCORE_TOLERANCE
                and plateau_moves < max_plateau_moves
                and cycle_plateau_moves < max_total_plateau_moves
            ):
                accepted_neutral += 1
                plateau_moves += 1
                cycle_plateau_moves += 1

            else:
                rejected_candidates += 1
                continue

            tabu_moves.append(
                structure_move(candidate_signature, current_signature)
            )
            tabu_structures.append(current_signature)

            current = candidate
            current_score = candidate_score
            trajectory[-1] = current_score

            new_best = False
            if current_score > best_score + SCORE_TOLERANCE:
                best_state = copy.deepcopy(current)
                best_score = current_score
                best_found_at = evaluations
                new_best = True

            return True, new_best

        return False, False

    def climb_step():
        moved, new_best = scan_neighbourhood(current, attempt_limit=None)
        if (
            moved
            or evaluations >= max_evaluations
            or not current["edges"]
            or max_stall_attempts == 0
        ):
            return moved, new_best

        # Bounded perturbation on a stall: remove one uniform random arc from a
        # working copy W without consulting constraints, then scan up to H edits.
        working = copy.deepcopy(current)
        working["edges"].pop(rng.randrange(len(working["edges"])))
        return scan_neighbourhood(working, attempt_limit=max_stall_attempts)

    for _ in range(max_iter):

        # Stop when the evaluation budget is used up
        if evaluations >= max_evaluations:
            termination_reason = "evaluation_budget"
            break

        # [Change] Count iterations only after the budget check.
        # [Reasoning] A budget spent on the initial graph yields zero neighbourhood
        # scans.
        iterations += 1
        moved, new_best = climb_step()

        # Stagnation counts iterations without a new best score.
        stagnation = 0 if new_best else stagnation + 1

        if evaluations >= max_evaluations:
            termination_reason = "evaluation_budget"
            break

        # Stagnation is a trigger for diversification, not proof of
        # optimality.
        # Still making progress: keep climbing
        if moved and stagnation < stagnation_limit:
            continue

        # Stuck (local optimum or stagnation) and out of restarts: stop
        if restarts >= max_restarts:
            termination_reason = (
                "stagnation" if moved else "local_optimum"
            )
            break

        # Random restart: reset counters and tabu moves ...
        restarts += 1
        stagnation = 0
        plateau_moves = 0
        cycle_plateau_moves = 0
        tabu_moves.clear()

        # ... and continue from a randomly perturbed copy of S_best
        current, examined = _perturb_with_count(
            best_state, perturbation_size, mutation_strategy, rng
        )
        # [Change] Accumulate perturbation attempts separately across restarts.
        # [Reasoning] Climbing counts feed the optional exploration bonus and must
        # exclude restart attempts.
        restart_examined += examined
        current_score = evaluate(current)
        trajectory.append(current_score)

        if current_score > best_score + SCORE_TOLERANCE:
            best_state = copy.deepcopy(current)
            best_score = current_score
            best_found_at = evaluations

    # Summary statistics returned alongside the best graph
    edge_set = structure_signature(best_state)
    required = profile["required_pairs"]

    # [Change] Report climbing, restart and total proposals alongside score evaluations.
    # [Reasoning] A proposal can be rejected before scoring, so evaluations alone
    # undercount work.
    climbing_examined = sum(exploration_counts.values())
    diagnostics = {
        "ordering": ordering,
        "iterations": iterations,
        "climbing_proposals_examined": climbing_examined,
        "restart_proposals_examined": restart_examined,
        "proposals_examined": climbing_examined + restart_examined,
        "runtime_sec": perf_counter() - started,
        "evaluations": evaluations,
        "evaluations_to_best": best_found_at,
        "best_score": best_score,
        "final_score": current_score,
        "restarts": restarts,
        "accepted_uphill": accepted_uphill,
        "accepted_neutral": accepted_neutral,
        "rejected_candidates": rejected_candidates,
        "rejected_by_operator": rejected_by_operator,
        "rejected_cyclic": rejected_cyclic,
        "rejected_tabu": rejected_tabu,
        # [Change] Report budget exhaustion when the final permitted iteration spends
        # the last evaluation.
        # [Reasoning] The loop may finish before reaching its next budget check.
        "termination_reason": "evaluation_budget" if evaluations >= max_evaluations else termination_reason,
        "constraint_dependencies": len(required),
        "constraint_dependencies_satisfied": sum(
            pair in edge_set for pair in required
        ),
        "variable_order": profile["variable_order"],
        "initial_edges": len(initial_state["edges"]),
        "limits": {**limits, "max_restarts": max_restarts},
    }

    return best_state, trajectory, diagnostics
