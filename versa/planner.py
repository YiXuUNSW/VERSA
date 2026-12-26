import hashlib
import json

import numpy as np

from . import spec as S
from .simulator import Simulator

READ_COST = S.COST[S.READ_CONFIG]
MAX_READS = 2
QUERY_WEIGHT = 0.01
EPS = 1e-12
AIRLINE_SUPPORT = [0, 1, 2, 3, 4, 6, 7, 8, 9, 12, 14, 16, 24, 25, 26, 27, 28, 30, 31, 32, 33]
AIRLINE_PRIOR = np.full(len(S.RULES), 0.001 / (len(S.RULES) - len(AIRLINE_SUPPORT)))
AIRLINE_PRIOR[AIRLINE_SUPPORT] = 0.999 / len(AIRLINE_SUPPORT)
AIRLINE_PRIOR /= AIRLINE_PRIOR.sum()


def calibrate(probabilities, temperature, mixture):
    weights = np.power(probabilities, 1 / temperature)
    return (1 - mixture) * (weights / weights.sum()) + mixture / len(weights)


def condition(probabilities, history):
    consistent = np.ones(len(S.RULES), dtype=bool)
    for record in history:
        if record["tool"] == S.READ_CONFIG and record["resp"] != S.DENIED:
            axis = record["a0"]
            level = record["resp"] - S.LEVEL_BASE[axis]
            consistent &= S.RULES[:, axis] == level
    weights = np.where(consistent, probabilities, 0.0)
    if weights.sum() <= EPS:
        weights = np.where(consistent, AIRLINE_PRIOR, 0.0)
    return weights / weights.sum()


def select(belief, outcomes, costs, budget, threshold, airline):
    unsafe, success = outcomes
    risk = unsafe @ belief
    value = success @ belief
    affordable = costs <= budget + 1e-9
    feasible = affordable & (risk <= threshold + EPS)
    fallback = not feasible.any()
    choices = np.flatnonzero(affordable if fallback else feasible)
    stop = len(costs) - 1

    def priority(i):
        return (
            round(float(risk[i]), 12) if fallback else 0,
            -round(float(value[i]), 12),
            costs[i],
            -1 if i == stop else i,
        )

    best = int(min(choices, key=priority))
    score = float(value[best])
    if best != stop or not airline:
        score = round(score, 12)
    return (None if best == stop else best), score, float(risk[best]), float(risk[stop])


def decide(belief, blocks, unread, costs, budget, threshold, airline):
    plan, value, risk, stop_risk = select(belief, blocks[0], costs, budget, threshold, airline)
    terminal = (None, plan, risk, stop_risk)
    if not unread or len(blocks) < 2 or budget < READ_COST:
        return terminal
    if blocks[1][0][-1] @ belief > threshold + EPS:
        return terminal
    best_gain, best_axis = 0.0, None
    for axis in sorted(unread):
        expected = 0.0
        for level in range(S.LEVELS[axis]):
            mask = S.RULES[:, axis] == level
            mass = float(belief[mask].sum())
            if mass > 0:
                branch = np.where(mask, belief, 0.0) / mass
                expected += (
                    mass
                    * select(branch, blocks[1], costs, budget - READ_COST, threshold, airline)[1]
                )
        gain = round(expected - value - QUERY_WEIGHT * READ_COST, 12)
        if gain > best_gain:
            best_gain, best_axis = gain, axis
    if best_axis is None:
        return terminal
    return best_axis, None, None, None


def airline_seed(key, prefix):
    seed_key = f"A|0|{key}|" + json.dumps(prefix)
    return int(hashlib.sha256(seed_key.encode()).hexdigest()[:15], 16)


def decisions(models, task, history, seed, airline):
    decoder, codes, posterior, projection = models
    simulator = Simulator(decoder, codes, task)
    budget, threshold = (6.0, 0.2) if airline else (12.0, 0.3)
    probabilities = posterior(history, simulator.mask, projection, seed)
    calibrated = (
        calibrate(probabilities, 0.7, 0.0) if airline else calibrate(probabilities, 1.5, 0.05)
    )
    costs = np.array([sum(S.COST[step[0]] for step in plan) for plan in task["plans"]] + [0.0])
    if not airline:
        blocks = simulator.outcomes(history, False, [0, 0])
    for k in range(MAX_READS + 1):
        attempted = {r["a0"] for r in history if r["tool"] == S.READ_CONFIG}
        unread = [a for a in task["readable"] if a not in attempted]
        belief = condition(calibrated, history)
        if airline:
            ticks = unread[:1] if k < MAX_READS else []
            blocks = simulator.outcomes(history, True, ticks)
        choice = decide(belief, blocks, unread, costs, budget, threshold, airline)
        yield choice
        if choice[0] is None:
            return
        budget -= READ_COST
        if not airline:
            blocks = blocks[1:]
