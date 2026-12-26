import json

import numpy as np
import torch

from . import spec as S


class Dataset:
    def __init__(self, directory, airline):
        self.validation_prefix = 8 if airline else 4
        groups = json.loads((directory / "groups.json").read_text())
        with np.load(directory / "data.npz") as archive:
            episodes = archive["ep"]
            env = archive["env"]
            self.data = {
                key: torch.as_tensor(archive[key], dtype=torch.int16, device="cuda")
                for key in archive.files
                if key not in ("ep", "env")
            }
        ids, starts, lengths, aligned, flags = episodes.T
        if not np.array_equal(starts, lengths.cumsum() - lengths):
            raise ValueError("Invalid episode offsets")
        if not np.array_equal(env, np.repeat(ids, lengths)) or not np.isin(flags, [0, 1]).all():
            raise ValueError("Invalid environment or split")
        self.split = np.repeat(flags, lengths)
        self.pools = []
        self.groups = []
        masks, rules = [], []
        order = np.argsort(ids, kind="stable")
        boundaries = np.cumsum(np.bincount(ids))
        by_env = np.split(order, boundaries[:-1])
        for group in groups:
            mask = np.zeros(S.NPOS, dtype=np.float32)
            mask[group["active"]] = 1
            envs = []
            siblings = []
            for rule in group["rules"]:
                envs.append(len(rules))
                rows = by_env[len(rules)]
                parts = [np.arange(starts[i], starts[i] + lengths[i]) for i in rows]
                indices = np.concatenate(parts)
                pools = tuple(indices[self.split[indices] == split] for split in (0, 1))
                if not all(map(len, pools)):
                    raise ValueError("Empty transition split")
                self.pools.append(pools)
                siblings.append(rows[aligned[rows] >= 0][: 70 if airline else 10])
                masks.append(mask)
                rules.append(rule)
            rows = np.stack(siblings, axis=1)
            for column in (lengths, aligned, flags):
                if not (column[rows] == column[rows[:, :1]]).all():
                    raise ValueError("Misaligned siblings")
            choices = []
            for split in (0, 1):
                valid = np.flatnonzero(flags[rows[:, 0]] == split)
                if not len(valid):
                    raise ValueError("Empty aligned split")
                next_valid = valid[np.searchsorted(valid, np.arange(len(rows))) % len(valid)]
                choices.append([(starts[rows[i]], lengths[rows[i, 0]]) for i in next_valid])
            self.groups.append((envs, choices))
        if len(rules) != len(by_env):
            raise ValueError("Environment count mismatch")
        self.masks = torch.as_tensor(np.stack(masks), device="cuda")
        self.axes = torch.as_tensor(S.RULES[rules], device="cuda")

    def indices(self, rng, validation):
        split = int(validation)
        evidence, queries, env_ids = [], [], []
        for _ in range(16):
            envs, choices = self.groups[rng.integers(len(self.groups))]
            env_ids.extend(envs)
            k = rng.integers(1, 17)
            u = rng.random()
            if u < 0.9:
                pool = choices[split]
                starts, length = pool[rng.integers(len(pool))]
                if u < 0.8:
                    limit = self.validation_prefix if validation else 4
                    offsets = np.arange(min(rng.integers(1, limit + 1), length))
                else:
                    offsets = rng.choice(length, size=min(k, length), replace=False)
                evidence.extend(starts[:, None] + offsets)
            else:
                for env in envs:
                    pool = self.pools[env][split]
                    evidence.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
            for env in envs:
                queries.append(rng.choice(self.pools[env][split], size=8, replace=True))
        idx = np.empty((len(evidence), 16), dtype=np.int64)
        mask = np.zeros_like(idx, dtype=bool)
        for i, rows in enumerate(evidence):
            idx[i, : len(rows)] = rows
            idx[i, len(rows) :] = rows[0]
            mask[i, : len(rows)] = True
        query = np.stack(queries)
        if (self.split[idx] != split).any() or (self.split[query] != split).any():
            raise ValueError("Cross-split sampling")
        return idx, mask, query, env_ids

    def sample(self, rng, validation=False):
        idx, mask, query, env_ids = self.indices(rng, validation)
        rows = torch.as_tensor(idx, device="cuda")
        targets = torch.as_tensor(query.ravel(), device="cuda")
        env = torch.as_tensor(env_ids, device="cuda")
        evidence = {
            key: self.data[key][rows] for key in ("act", "resp", "obs_pos", "obs_val", "stepi")
        }
        evidence["st"] = self.data["st_bel"][rows]
        evidence["mask"] = torch.as_tensor(mask, device="cuda")
        labels = {
            key: self.data[key][targets]
            for key in ("st_true", "act", "resp", "cval", "cmode", "cdly")
        }
        return evidence, labels, self.masks[env], self.axes[env]
