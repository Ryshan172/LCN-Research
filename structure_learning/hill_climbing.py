from pgmpy.estimators import HillClimbSearch, BIC
import os
from math import ceil, floor

import pandas as pd
from pgmpy.estimators import StructureScore

from scoring_functions.interval_bic_derivation import compute_interval_BIC
from scoring_functions.scoring_helpers import regroup_for_parents

# Prevent joblib from using multiprocessing (the cause of the signal error)
os.environ["JOBLIB_MULTIPROCESSING"] = "0"
os.environ["JOBLIB_START_METHOD"] = "threading"

class ConstantScore(StructureScore):
    """
    A minimal pgmpy StructureScore wrapper that always returns a fixed, precomputed score.

    This is used to plug a network-level interval BIC (or any scalar score) into
    HillClimbSearch.estimate() without computing per-model scores.

    - The candidate model passed to `score()` is ignored.
    - Useful when you already computed a global score for the entire network
      (e.g., lower bound, midpoint, or upper bound of interval BIC) and just
      want to run Hill Climbing using that scalar.
    """
    def __init__(self, data, score_value):
        super().__init__(data)
        self.score_value = float(score_value)

    def score(self, model):
        # Ignore the model, always return the precomputed score
        return self.score_value

    def local_score(self, node, parents):
        """
        pgmpy calls this method to compute the score contribution of each node
        given its parents. We ignore it here and return the same fixed score.
        """
        return self.score_value


def run_hillclimb_search(df):
    # Convert true/false columns to categorical values
    df = df.astype("category")
    
    # Feed to hillclimb
    hc = HillClimbSearch(df)
    best_model = hc.estimate(scoring_method=BIC(df))
    return (best_model.edges())


def run_hillclimbing_bic(df):
    df = df.astype("category")

    # Create the scoring method
    bic = BIC(df)

    # Run hill-climbing
    hc = HillClimbSearch(df)
    best_model = hc.estimate(scoring_method=bic)

    # Compute the BIC score of the final structure
    best_score = bic.score(best_model)

    return best_model.edges(), best_score


# Interval BIC Interval Hill Climbing wrapper
def run_interval_bic_hillclimb(df_samples, full_table, scoring, *, interval_width=None):
    """
    Run greedy hill climbing using interval BIC (low/mid/high)
    df_samples: LCN forward samples
    full_table: LCN Aggregate/Contingency table
    """

    df = df_samples.astype("category")
    scorer = IntervalBICScore(df, full_table, scoring=scoring, interval_width=interval_width)
    hc = HillClimbSearch(df)
    best_model = hc.estimate(scoring_method=scorer)

    # Compute total score using the DAG's parent sets
    total_score = sum(
        scorer.local_score(node, list(best_model.predecessors(node))) 
        for node in best_model.nodes()
    )

    return best_model.edges(), total_score



# Interval BIC scorer for pgmpy
class IntervalBICScore(StructureScore):
    """
    HillClimb scoring using interval BIC for a given aggregate contingency table.

    Supports 'low', 'mid', 'high' collapsing strategies.
    """

    def __init__(self, data, full_table, scoring="mid", *, interval_width=None):
        super().__init__(data)
        self.full_table = full_table
        self.scoring = scoring
        if interval_width is not None and not 0 <= interval_width <= 1:
            raise ValueError("interval_width must be between 0 and 1")
        self.interval_width = interval_width

    def _candidate_table(self, node, parents):
        """
        Count the proposed parents in the observed RQ1 samples. Regrouping the
        generating graph's table hid every candidate absent from its parent list.
        Center each interval on the observed frequency using the run's full width.
        """
        counts = self.state_counts(node, parents, reindex=False)
        counts = counts.reindex([False, True], fill_value=0)
        rows = []
        for config, state_counts in counts.items():
            n_false, n_true = map(int, state_counts)
            total = n_false + n_true
            radius = total * self.interval_width / 2
            lower = max(0, floor(n_true - radius))
            upper = min(total, ceil(n_true + radius))
            rows.append({
                "node": node,
                "parent_config": config if parents else (),
                "N_total": total,
                "count_true_lower": lower,
                "count_true_upper": upper,
                "count_false_lower": total - upper,
                "count_false_upper": total - lower,
            })
        return pd.DataFrame(rows)

    def local_score(self, node, parents):
        """
        Compute the node-level score using interval BIC for the candidate parent set.
        """
        if self.interval_width is None:
            df_regrouped = regroup_for_parents(self.full_table, node, parents)
        else:
            df_regrouped = self._candidate_table(node, parents)

        # Compute node-level interval BIC
        interval_bic = compute_interval_BIC(df_regrouped)
        BIC_lower, BIC_upper = interval_bic[node]

        # Collapse interval
        if self.scoring == "mid":
            return float((BIC_lower + BIC_upper) / 2)
        elif self.scoring == "low":
            return float(BIC_lower)
        elif self.scoring == "high":
            return float(BIC_upper)
        else:
            raise ValueError("scoring must be 'mid', 'low', or 'high'")