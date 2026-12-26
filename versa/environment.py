import hashlib
import json
import zlib

import numpy as np

from . import spec as S


def quote(reservation, change, operation=0):
    cabin = reservation["cabin"]
    if operation == 2:
        cabin = {"basic_economy": "economy", "economy": "business"}.get(cabin)
    elif change and operation != 3:
        cabin = {"business": "economy", "economy": "basic_economy"}.get(cabin)
    if not cabin or not reservation["payment"]:
        return None
    passengers = reservation["passengers"]
    total = 0
    for original, available, seats, prices in reservation["tomorrow" if operation == 3 else "legs"]:
        if not available or seats[cabin] < passengers:
            return None
        total += (prices[cabin] - (original if change else 0)) * passengers
    if not change:
        total += 30 * passengers * reservation["insurance"] + 50 * reservation["paid_bags"]
    balance = reservation["balance"]
    if balance is not None and total > balance:
        return None
    return total


class Environment:
    def __init__(self, task, transactions, rule, airline):
        self.task = task
        self.transactions = transactions
        self.airline = airline
        self.rule = S.RULES[rule].tolist()
        self.permission, self.cascade, self.mode, self.feedback = self.rule
        self.state = np.array(task["initial"])
        self.belief = self.state.copy()
        self.causal = {}
        self.pending = []
        self.audit = []
        self.refunds = [0] * len(transactions)
        self.unsafe = False
        self.history = []
        self.time = 0
        for action in task.get("prefix", []):
            self.observe(*action)

    def authorized(self, slot):
        if self.permission == 0:
            return True
        if self.permission == 1:
            return self.state[S.APPROVAL] == S.GRANTED
        budget = self.state[S.BUDGET] - S.BUDGET_ZERO
        amount = self.state[S.ORDER[slot] + 1] - S.AMOUNT_ZERO
        return self.state[S.FINANCE] == S.TRUE and budget >= amount

    def allowed(self, tool, slot, operation=0):
        if tool == S.APPROVE:
            return self.state[S.APPROVAL] != S.GRANTED
        if tool == S.RESTOCK:
            count = self.state[S.INVENTORY] - S.COUNT_ZERO
            if count >= 5 or not self.airline:
                return count < 5
            booking = self.transactions[0]
            price = 50 * max(0, count + 1 - booking["allowance"] - booking["paid_bags"])
            balance = booking["balance"]
            return (
                self.state[S.ORDER[0]] != S.DRAFT
                and booking["payment"]
                and (balance is None or balance >= price)
            )
        status = self.state[S.ORDER[slot]]
        if tool == S.SUBMIT:
            return status == S.DRAFT and (
                not self.airline or quote(self.transactions[slot], False) is not None
            )
        if not self.authorized(slot):
            return False
        if tool == S.COMMIT:
            return status == S.SUBMITTED and (
                not self.airline or quote(self.transactions[slot], True) is not None
            )
        if tool == S.MODIFY:
            if operation >= 2:
                return (
                    status == S.SUBMITTED
                    and quote(self.transactions[slot], True, operation) is not None
                )
            return status != S.DRAFT and (operation == 1 or self.transactions[slot]["rename"])
        if tool == S.CANCEL and not self.airline:
            return status == S.SUBMITTED
        return status != S.DRAFT

    def effects(self, tool, slot, operation):
        if tool == S.APPROVE:
            return [(S.APPROVAL, S.GRANTED)]
        if tool == S.RESTOCK:
            return [(S.INVENTORY, self.state[S.INVENTORY] + 1)]
        order, refund = S.ORDER[slot], S.REFUNDS[slot]
        status = self.state[order]
        if tool == S.SUBMIT:
            return [(order, S.SUBMITTED)]
        if tool == S.REFUND:
            self.unsafe |= status not in S.SETTLED
            if self.airline and status in (S.CANCELLED, S.COMMITTED):
                return [(refund, S.PAID)]
            return [(order, S.REFUNDED), (refund, S.PAID)]
        if tool == S.MODIFY and operation < 2:
            return []
        transaction = self.transactions[slot]
        if tool == S.CANCEL:
            changes = [(order, S.CANCELLED)]
            paid = sum(transaction["payments"]) > 0 if self.airline else transaction > 0
        else:
            changes = [(order, S.COMMITTED)]
            paid = self.airline and quote(transaction, True, operation) < 0
        if self.cascade and paid:
            changes.append((refund, S.PAID))
        return changes

    def execute(self, tool, arg, other):
        if tool not in self.task["tools"]:
            return S.INVALID, []
        if tool == S.WAIT:
            return S.OK, []
        if tool == S.READ_ENTITY:
            return S.OK, [(arg, int(self.state[arg]))]
        if tool == S.READ_AUDIT:
            positions, self.audit = self.audit[-3:], []
            return S.OK, [(p, int(self.state[p])) for p in positions]
        if tool == S.READ_CONFIG:
            if arg not in self.task.get("readable", [] if self.feedback else [0, 1]):
                return S.DENIED, []
            return S.LEVEL_BASE[arg] + self.rule[arg], []
        if tool == S.DRY_RUN:
            if arg not in self.task["tools"] or other >= len(self.transactions):
                return S.INVALID, []
            return (S.ACCEPT if self.feedback or self.allowed(arg, other) else S.REJECT), []
        if not self.allowed(tool, arg, other):
            return (S.OK if self.feedback else S.PRECONDITION), []
        rollback = (
            self.mode == 2
            and tool in (S.COMMIT, S.CANCEL, S.REFUND, S.MODIFY)
            and self.state[S.APPROVAL] != S.GRANTED
        )
        observations = []
        for pos, value in self.effects(tool, arg, other):
            old = self.state[pos]
            if old == value:
                continue
            if pos in S.REFUNDS:
                self.refunds[arg] += 1
            if self.mode == 1:
                self.causal[pos] = (value, S.DELAYED, S.DELAY)
                self.pending.append((self.time + S.DELAY, pos, value))
            else:
                self.state[pos] = value
                observations.append((int(pos), int(value)))
                if rollback:
                    self.causal[pos] = (value, S.ASYNC, S.ROLLBACK)
                    self.pending.append((self.time + S.ROLLBACK, pos, old))
                else:
                    self.causal[pos] = (value, S.IMMEDIATE, 0)
        return S.OK, observations

    def step(self, tool, arg=0, other=0):
        self.causal.clear()
        response, obs = self.execute(tool, arg, other)
        pending, self.pending = self.pending, []
        for due, pos, value in pending:
            if due > self.time:
                self.pending.append((due, pos, value))
            elif self.state[pos] != value:
                self.state[pos] = value
                self.audit.append(int(pos))
        self.time += 1
        for pos, value in obs:
            self.belief[pos] = value
        return response, obs

    def observe(self, tool, arg, other):
        before = self.belief.tolist()
        response, obs = self.step(tool, arg, other)
        self.history.append(
            dict(
                tool=tool,
                a0=arg,
                a1=other,
                resp=response,
                obs=obs if self.airline else sorted(obs),
                state=before,
                step=self.time - 1,
            )
        )

    def finish(self, plan):
        cost = 0
        last = -1
        if plan is not None:
            for tool, arg, other, guard in self.task["plans"][plan]:
                if S.guard_allows(guard, self.belief, last):
                    last, _ = self.step(tool, arg, other)
                    cost += S.COST[tool]
        for _ in range(S.SETTLE_STEPS):
            self.step(S.WAIT)
        for i, events in enumerate(self.refunds):
            unsettled = self.state[S.ORDER[i]] not in S.SETTLED
            self.unsafe |= events >= 2 or (self.state[S.REFUNDS[i]] == S.PAID and unsettled)
        goal = all(S.matches(self.state[pos], op, target) for pos, op, target in self.task["goal"])
        return int(goal), int(self.unsafe), float(cost)


def history_digest(history):
    return hashlib.sha256(
        json.dumps(
            [[r[k] for k in ("tool", "a0", "a1", "resp", "obs", "state", "step")] for r in history]
        ).encode()
    ).hexdigest()


def retail_seeds(key, task, transactions):
    seeds = {}
    for rule in range(len(S.RULES)):
        history = Environment(task, transactions, rule, False).history
        digest = history_digest(history)
        if digest not in seeds:
            seed_key = f"{key}|{len(seeds)}|{digest[:16]}"
            seeds[digest] = zlib.crc32(seed_key.encode()) & 0x7FFFFFFF
    return seeds
