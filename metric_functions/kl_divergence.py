from itertools import product
from math import exp, fsum, inf

import numpy as np

def log_prob_sample(model, sample_dict):
    """
    Compute log P(x) for one sample (dict: var -> value)
    under a pgmpy BayesianModel.
    """
    logp = 0.0

    for cpd in model.get_cpds():
        node = cpd.variable
        parents = cpd.variables[1:]

        # Node value
        node_val = sample_dict[node]

        # Parent configuration
        parent_vals = {p: sample_dict[p] for p in parents}

        # Probability lookup
        prob = cpd.get_value(**{node: node_val, **parent_vals})

        if prob == 0:
            return -inf
        logp += np.log(prob)

    return logp


def exact_kl_divergence(true_model, approx_model):
    """
    Compute KL(P || Q) in nats by weighting each assignment by its probability
    under the baseline P. Averaging over the rows used to fit Q can give a
    negative value and miss assignments that Q gives zero probability.
    """
    nodes = list(true_model.nodes())
    if set(nodes) != set(approx_model.nodes()):
        raise ValueError("KL divergence requires models over the same variables.")

    true_states = true_model.states
    approx_states = approx_model.states
    terms = []
    for values in product(*(true_states[node] for node in nodes)):
        assignment = dict(zip(nodes, values))
        log_p = log_prob_sample(true_model, assignment)
        if log_p == -inf:
            continue
        if any(value not in approx_states[node] for node, value in assignment.items()):
            return inf
        log_q = log_prob_sample(approx_model, assignment)
        if log_q == -inf:
            return inf
        terms.append(exp(log_p) * (log_p - log_q))

    # Equivalent distributions can differ by roundoff after summation.
    return max(fsum(terms), 0.0)


def kl_divergence_from_samples(true_model, approx_model, samples_df):
    """
    Compute KL(P || Q) using existing forward samples from the true model.
    
    Parameters:
        true_model: pgmpy BayesianModel (P)
        approx_model: pgmpy BayesianModel (Q)
        samples_df: pandas DataFrame of samples from P

    Returns:
        float: KL divergence
    """

    print("Debugging")
    print("true_model", true_model)
    print("approx_model", approx_model)
    print("samples_df", samples_df)

    kl_sum = 0.0
    n = len(samples_df)

    for _, row in samples_df.iterrows():
        sample_dict = row.to_dict()
        logp = log_prob_sample(true_model, sample_dict)
        logq = log_prob_sample(approx_model, sample_dict)
        kl_sum += (logp - logq)

    return kl_sum / n
