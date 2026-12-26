import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from versa import spec as S
from versa.environment import Environment

ROOT = Path(__file__).resolve().parent
FIELDS = {
    "st_bel": np.uint8,
    "st_true": np.uint8,
    "act": np.int16,
    "resp": np.uint8,
    "obs_pos": np.int8,
    "obs_val": np.uint8,
    "stepi": np.uint8,
    "cval": np.uint8,
    "cmode": np.uint8,
    "cdly": np.uint8,
    "env": np.int16,
    "ep": np.int64,
}


def retail_seed(key, purpose):
    data = json.dumps([purpose, key]).encode()
    return int(hashlib.sha256(data).hexdigest()[:12], 16)


def action_space(world, airline):
    actions = []
    for tool in world["tools"]:
        if tool == S.READ_ENTITY:
            actions.extend((tool, pos, 0) for pos in world["active"])
        elif tool == S.READ_CONFIG:
            if airline:
                actions.extend([(tool, 0, 0), (tool, 1, 0)])
        elif tool == S.DRY_RUN:
            for target in world["tools"]:
                if S.SUBMIT <= target <= S.MODIFY:
                    slots = len(world["transactions"]) if target <= S.REFUND else 1
                    actions.extend((tool, target, slot) for slot in range(slots))
        elif S.SUBMIT <= tool <= S.REFUND:
            actions.extend((tool, slot, 0) for slot in range(len(world["transactions"])))
        elif tool == S.MODIFY:
            actions.extend((tool, 0, operation) for operation in range(4))
        else:
            actions.append((tool, 0, 0))
    return actions


def retail_prefix(world, actions, rng):
    reads = [a for a in actions if a[0] == S.READ_ENTITY]
    relevant = [a for a in reads if a[1] in world["goal_positions"]]
    probes = [a for a in actions if a[:2] == (S.DRY_RUN, S.COMMIT)]
    changes = [a for a in actions if a[0] in (S.APPROVE, S.RESTOCK)]
    seq = []
    for i in range(rng.randint(2, 6)):
        if i % 2:
            seq.append(rng.choice(changes) if rng.random() < 0.8 else (S.WAIT, 0, 0))
        else:
            u = rng.random()
            options = probes if probes and u < 0.35 else relevant if relevant and u < 0.7 else reads
            seq.append(rng.choice(options))
    return seq


def trajectory(world, actions, rng, airline):
    length = rng.randint(10, 20)
    changes = [a for a in actions if S.SUBMIT <= a[0] <= S.MODIFY]
    info = [a for a in actions if a[0] == S.WAIT or a[0] >= S.READ_ENTITY]
    u = rng.random()
    if airline and 0.5 <= u < 0.8:
        seq = list(rng.choice(rng.choice(world["tasks"])))
        while len(seq) < length:
            seq.append(rng.choice(actions if rng.random() < 0.5 else info))
        return seq[:length]
    if not airline and u < 0.5:
        seq = retail_prefix(world, actions, rng)
        seq.extend(rng.choice(world["plans"]))
        while len(seq) < length:
            seq.append((S.WAIT, 0, 0) if rng.random() < 0.4 else rng.choice(actions))
        return seq[:24]
    if u < (0.5 if airline else 0.75):
        return [rng.choice(actions) for _ in range(length)]
    return [rng.choice(info if rng.random() < 0.55 else changes) for _ in range(length)]


def rollout(data, world, airline, rule, env_id, seq, group, validation, offset):
    env = Environment(world, world["transactions"], rule, airline)
    start = offset + len(data["act"])
    data["ep"].append((env_id, start, len(seq), group, int(validation)))
    for step, action in enumerate(seq):
        data["env"].append(env_id)
        data["act"].append(action)
        data["stepi"].append(min(step, 15))
        data["st_bel"].append(env.belief.copy())
        data["st_true"].append(env.state.copy())
        response, obs = env.step(*action)
        data["resp"].append(response)
        positions, values = [-1] * 4, [0] * 4
        for i, (pos, value) in enumerate(obs[:4]):
            positions[i], values[i] = pos, value
        data["obs_pos"].append(positions)
        data["obs_val"].append(values)
        update = [S.NVAL] * S.NPOS
        mode, delay = [0] * S.NPOS, [0] * S.NPOS
        for pos, effect in env.causal.items():
            update[pos], mode[pos], delay[pos] = effect
        data["cval"].append(update)
        data["cmode"].append(mode)
        data["cdly"].append(delay)


def prepare(domain):
    directory = ROOT / "data" / domain
    airline = domain == "airline"
    groups = []
    parts = {key: [] for key in FIELDS}
    if not airline:
        groups = json.loads((directory / "replay.json").read_text())
        with np.load(directory / "replay.npz") as replay:
            for key in parts:
                parts[key].append(replay[key])
    base = sum(len(g["rules"]) for g in groups)
    offset = sum(map(len, parts["act"]))
    worlds = json.loads((directory / "worlds.json").read_text())
    for world in worlds:
        if airline:
            rules = world["rules"]
            rng = random.Random(world["seed"])
        else:
            sampler = random.Random(retail_seed(world["key"], "laws"))
            rules = sorted(sampler.sample(range(len(S.RULES)), 12))
            rng = random.Random(retail_seed(world["key"], "data"))
        groups.append(dict(active=world["active"], rules=rules))
        actions = action_space(world, airline)
        data = {key: [] for key in FIELDS}
        for i in range(70 if airline else 10):
            seq = trajectory(world, actions, rng, airline)
            for j, rule in enumerate(rules):
                rollout(data, world, airline, rule, base + j, seq, i, i % 10 == 0, offset)
        for j, rule in enumerate(rules):
            for i in range(80 if airline else 4):
                seq = trajectory(world, actions, rng, airline)
                validation = i % 10 == 0 if airline else i == 0 and j % 10 == 0
                rollout(data, world, airline, rule, base + j, seq, -1, validation, offset)
        for key, dtype in FIELDS.items():
            parts[key].append(np.asarray(data[key], dtype=dtype))
        base += len(rules)
        offset += len(data["act"])
    arrays = {key: np.concatenate(values) for key, values in parts.items()}
    output = ROOT / "outputs" / "data" / domain
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "data.npz", **arrays)
    (output / "groups.json").write_text(json.dumps(groups))
    print(f"{domain}  {base} environments  {len(arrays['ep'])} episodes  {offset} transitions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", required=True, choices=["retail", "airline"])
    prepare(parser.parse_args().domain)
