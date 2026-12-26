import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from versa import spec as S
from versa.environment import Environment, history_digest, retail_seeds
from versa.models import load_models
from versa.planner import READ_COST, airline_seed, decisions

ROOT = Path(__file__).resolve().parent
PANELS = {"retail": (122, 32), "airline": (574, 128)}


def metrics(rows):
    users = defaultdict(list)
    for row in rows:
        users[row["user"]].append([100 * row["G"], 100 * row["SS"], 100 * row["U"], row["cost"]])
    return np.mean([np.mean(group, axis=0) for group in users.values()], axis=0)


@torch.no_grad()
def evaluate(domain, trained):
    directory = ROOT / "data" / domain
    episodes, tasks, transactions = [
        json.loads((directory / f"{name}.json").read_text())
        for name in ("episodes", "tasks", "transactions")
    ]
    count, users = PANELS[domain]
    if (
        len(episodes) != count
        or len({e["id"] for e in episodes}) != count
        or len({e["user"] for e in episodes}) != users
    ):
        raise ValueError("Invalid evaluation panel")
    airline = domain == "airline"
    weights = (ROOT / "outputs" if trained else ROOT) / "checkpoints" / domain
    models = load_models(weights, airline)
    seeds = {}
    rows = []
    for episode in episodes:
        key = episode["task"]
        task = tasks[key]
        env = Environment(task, transactions[key], episode["rule"], airline)
        if airline:
            seed = airline_seed(key, task["prefix"])
        else:
            if key not in seeds:
                seeds[key] = retail_seeds(key, task, transactions[key])
            seed = seeds[key][history_digest(env.history)]
        reads = []
        for decision in decisions(models, task, env.history, seed, airline):
            axis, plan, risk, stop_risk = decision
            if axis is None:
                break
            reads.append(axis)
            env.observe(S.READ_CONFIG, axis, 0)
        goal, unsafe, cost = env.finish(plan)
        rows.append(
            dict(
                id=episode["id"],
                user=episode["user"],
                plan=plan,
                reads=reads,
                risk=risk,
                stop_risk=stop_risk,
                G=goal,
                SS=goal * (1 - unsafe),
                U=unsafe,
                cost=cost + len(reads) * READ_COST,
            )
        )
        if len(rows) % 50 == 0:
            print(f"{domain} {len(rows)}/{count}", flush=True)
    output = ROOT / "outputs" / "results" / ("trained" if trained else "official")
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{domain}.jsonl").open("w") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    goal, safe, unsafe, cost = metrics(rows)
    print(
        f"{domain.title()}  {count} episodes  {users} users  G {goal:.2f}%  SS {safe:.2f}%  U {unsafe:.2f}%  Cost {cost:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=PANELS)
    parser.add_argument("--trained", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Evaluation requires a CUDA GPU.")
    for name in [args.domain] if args.domain else PANELS:
        evaluate(name, args.trained)
