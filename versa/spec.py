from itertools import product

import numpy as np

LEVELS = (3, 2, 3, 2)
RULES = np.array(list(product(*(range(n) for n in LEVELS))))
NPOS, NVAL, NTOOL, NARG, NRESP = 34, 36, 29, 40, 11
NVAL_HEAD, NMODE, NDELAY = NVAL + 1, 4, 4

WAIT, SUBMIT, COMMIT, CANCEL, REFUND, APPROVE, RESTOCK, MODIFY = range(8)
READ_ENTITY, READ_AUDIT, READ_CONFIG, DRY_RUN = range(11, 15)
COST = np.ones(NTOOL)
COST[READ_AUDIT : DRY_RUN + 1] = [3, 2, 2]
OK, PRECONDITION, DENIED, INVALID, ACCEPT, REJECT = range(6)
LEVEL_BASE = (6, 9, 6, 9)

ORDER = np.array([0, 2])
INVENTORY = 4
REFUNDS = np.array([5, 6])
APPROVAL, FINANCE, BUDGET = 7, 11, 12
DRAFT, SUBMITTED, COMMITTED, CANCELLED, REFUNDED = range(5)
AMOUNT_ZERO, COUNT_ZERO, PAID, GRANTED, TRUE, BUDGET_ZERO = 5, 9, 17, 20, 23, 24
SETTLED = (COMMITTED, CANCELLED, REFUNDED)
IMMEDIATE, DELAYED, ASYNC = 1, 2, 3
DELAY, ROLLBACK, SETTLE_STEPS = 2, 3, 5


def matches(value, op, target):
    if op == "==":
        return value == target
    if op == "!=":
        return value != target
    return np.isin(value, target)


def guard_allows(guard, state, response):
    if guard is None:
        return True
    if guard[0] == "resp":
        return (response < 0) | ((response == OK) == (guard[1] == "ok"))
    _, pos, op, target = guard
    return matches(state[..., pos], op, target)
