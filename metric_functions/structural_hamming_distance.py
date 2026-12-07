def structural_hamming_distance_compare(true_edges, learned_edges):
    """
    Compute Structural Hamming Distance (SHD) between two sets of directed edges.
    Edges must be lists of tuples: (parent, child).
    """

    true_set = set(true_edges)
    learned_set = set(learned_edges)

    missing_edges = true_set - learned_set
    extra_edges = learned_set - true_set

    # A reversal costs one edit. Remove both directed entries before counting additions and deletions.
    reversed_edges = {(u, v) for u, v in missing_edges if (v, u) in extra_edges}
    missing_edges -= reversed_edges
    extra_edges -= {(v, u) for u, v in reversed_edges}
    orientation_errors = len(reversed_edges)
    shd = len(missing_edges) + len(extra_edges) + orientation_errors
    
    return {
        "shd": shd,
        "missing": list(missing_edges),
        "extra": list(extra_edges),
        "orientation_errors": orientation_errors
    }
