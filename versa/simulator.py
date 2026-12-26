from copy import copy

import numpy as np
import torch

from . import spec as S

RING = 8
LEGAL = torch.zeros(S.NPOS, S.NVAL_HEAD, dtype=torch.bool)
for pos, (start, end) in enumerate(
    [
        (0, 5),
        (5, 9),
        (0, 5),
        (5, 9),
        (9, 15),
        (15, 18),
        (15, 18),
        (18, 22),
        (22, 24),
        (22, 24),
        (22, 24),
        (22, 24),
        (24, 28),
    ]
):
    LEGAL[pos, start:end] = True
LEGAL[:, S.NVAL] = True


class Worlds:
    def __init__(self, initial):
        count = len(S.RULES)
        self.state = np.tile(initial, (count, 1))
        self.belief = self.state.copy()
        self.time = np.zeros(count, dtype=int)
        self.pending = np.full((count, S.NPOS, RING), -1)
        self.refunds = np.zeros((count, 2), dtype=int)
        self.unsafe = np.zeros(count, dtype=bool)
        self.response = np.full(count, -1)

    def repeat(self, copies):
        worlds = copy(self)
        for name, array in vars(self).items():
            setattr(worlds, name, np.concatenate([array] * copies))
        return worlds

    def due(self, rows):
        return rows[:, None], np.arange(S.NPOS), self.time[rows, None] % RING


class Simulator:
    def __init__(self, decoder, codes, task):
        self.decoder = decoder
        self.codes = codes
        self.task = task
        self.active = np.zeros(S.NPOS, dtype=bool)
        self.active[task["active"]] = True
        self.mask = torch.as_tensor(self.active, device=codes.device, dtype=torch.float32)
        self.legal = LEGAL.to(codes.device)

    def decode(self, state, actions, codes):
        outputs = []
        for start in range(0, len(state), 8192):
            batch = slice(start, start + 8192)
            states = torch.as_tensor(state[batch], device=codes.device)
            tools = torch.as_tensor(actions[batch], device=codes.device)
            with torch.autocast("cuda", dtype=torch.float16):
                response, value, mode, delay = self.decoder(
                    states, tools, codes[batch], self.mask.expand(len(states), -1)
                )
            value = value.float().masked_fill(~self.legal, -1e9)
            outputs.append(
                [x.float().argmax(-1).cpu().numpy() for x in (response, value, mode, delay)]
            )
        return (np.concatenate(parts) for parts in zip(*outputs, strict=True))

    def step(self, worlds, actions, codes, rows):
        if not len(rows):
            return
        state = worlds.state[rows]
        tools, slots = actions[:, :2].T
        response, value, mode, delay = self.decode(state, actions, codes)
        worlds.response[rows] = response
        changed = (value != S.NVAL) & self.active & (value != state)
        changed &= ((tools >= S.SUBMIT) & (tools <= S.MODIFY))[:, None]
        refunds = np.flatnonzero((tools == S.REFUND) & changed.any(1))
        status = state[refunds, S.ORDER[slots[refunds]]]
        worlds.unsafe[rows[refunds]] |= ~np.isin(status, S.SETTLED)
        worlds.refunds[rows] += changed[:, S.REFUNDS] & (value[:, S.REFUNDS] == S.PAID)

        visible = changed & (mode != S.DELAYED)
        indices, pos = np.where(visible)
        worlds.state[rows[indices], pos] = value[indices, pos]
        worlds.belief[rows[indices], pos] = value[indices, pos]
        for effect, values, default in [
            (S.DELAYED, value, S.DELAY),
            (S.ASYNC, state, S.ROLLBACK),
        ]:
            indices, pos = np.where(changed & (mode == effect))
            duration = delay[indices, pos]
            due = worlds.time[rows[indices]] + np.where(duration == 0, default, duration)
            worlds.pending[rows[indices], pos, due % RING] = values[indices, pos]

        reads = tools == S.READ_ENTITY
        worlds.belief[rows[reads], slots[reads]] = state[reads, slots[reads]]
        index = worlds.due(rows)
        due = worlds.pending[index]
        worlds.state[rows] = np.where(due >= 0, due, worlds.state[rows])
        worlds.pending[index] = -1
        worlds.time[rows] += 1

    def broadcast(self, worlds, action, codes, rows):
        self.step(worlds, np.tile(action, (len(rows), 1)), codes, rows)

    def replay(self, history, airline):
        worlds = Worlds(self.task["initial"])
        rows = np.arange(len(self.codes))
        for record in history:
            due = worlds.pending[worlds.due(rows)] >= 0
            action = (record["tool"], record["a0"], record["a1"])
            self.broadcast(worlds, action, self.codes, rows)
            for pos, value in record["obs"]:
                worlds.belief[:, pos] = value
                keep = rows[~due[:, pos]] if airline else rows
                worlds.state[keep, pos] = value
        worlds.unsafe[:] = False
        return worlds

    def outcomes(self, history, airline, read_ticks):
        worlds = self.replay(history, airline)
        blocks = 1 + len(read_ticks)
        worlds = worlds.repeat(blocks)
        count = len(self.codes)
        for block in range(1, blocks):
            rows = block * count + np.arange(count)
            for axis in read_ticks[:block]:
                self.broadcast(worlds, (S.READ_CONFIG, axis, 0), self.codes, rows)
        worlds.response[:] = -1
        plans = self.task["plans"] + [[]]
        worlds = worlds.repeat(len(plans))
        codes = self.codes.repeat(blocks * len(plans), 1)
        size = blocks * count
        actions = np.zeros((len(codes), 3), dtype=int)
        for step in range(max(map(len, plans))):
            active = np.zeros(len(codes), dtype=bool)
            for i, plan in enumerate(plans):
                if step < len(plan):
                    tool, arg, other, guard = plan[step]
                    region = slice(i * size, (i + 1) * size)
                    actions[region] = (tool, arg, other)
                    active[region] = S.guard_allows(
                        guard, worlds.belief[region], worlds.response[region]
                    )
            self.step(worlds, actions[active], codes[active], np.flatnonzero(active))
        for _ in range(S.SETTLE_STEPS):
            self.broadcast(worlds, (S.WAIT, 0, 0), codes, np.arange(len(codes)))

        paid = worlds.state[:, S.REFUNDS] == S.PAID
        settled = np.isin(worlds.state[:, S.ORDER], S.SETTLED)
        unsafe = worlds.unsafe | ((worlds.refunds >= 2) | (paid & ~settled)).any(1)
        goal = np.logical_and.reduce(
            [S.matches(worlds.state[:, p], op, target) for p, op, target in self.task["goal"]]
        )
        shape = (len(plans), blocks, count)
        success = (goal & ~unsafe).reshape(shape).astype(float)
        risk = unsafe.reshape(shape).astype(float)
        return [(risk[:, k], success[:, k]) for k in range(blocks)]
