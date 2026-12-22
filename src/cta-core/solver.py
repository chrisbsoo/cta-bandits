import math

import numpy as np

import classes as cl
import oracle as oc

try:
    from numba import njit
except ImportError:  # pragma: no cover - fallback keeps the solver usable
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]

        def decorator(func):
            return func

        return decorator


@njit(cache=True)
def _sigmoid(x):
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


@njit(cache=True)
def _single_loss(low, high, alpha, beta, T):
    """Reward of pulling one arm constantly in rounds 1..T."""
    total = 0.0
    amplitude = high - low
    for t in range(1, T + 1):
        n = t - 1
        exponent = (n ** alpha) - (t ** beta)
        total += low + amplitude * _sigmoid(exponent)
    return total


@njit(cache=True)
def _block_loss(low, high, alpha, beta, s, t):
    """Reward of a fresh block of one arm in rounds s+1..t."""
    total = 0.0
    amplitude = high - low
    for k in range(t - s):
        round_t = s + k + 1
        exponent = (k ** alpha) - (round_t ** beta)
        total += low + amplitude * _sigmoid(exponent)
    return total


@njit(cache=True)
def _solve_td_dp(lows, highs, alpha, beta, T):
    K = lows.shape[0]
    n_pow = np.empty(T + 1, dtype=np.float64)
    t_pow = np.empty(T + 1, dtype=np.float64)
    for i in range(T + 1):
        n_pow[i] = i ** alpha
        t_pow[i] = i ** beta

    neg_inf = -np.inf
    prev = np.full(T + 1, neg_inf, dtype=np.float64)
    prev[0] = 0.0

    # parent[r, t] stores the start of the block for arm r (1-indexed).
    parent = np.full((K + 1, T + 1), -1, dtype=np.int64)

    for r in range(1, K + 1):
        low = lows[r - 1]
        high = highs[r - 1]
        amplitude = high - low

        # Empty block (s = t) is allowed: carry forward the previous layer.
        cur = prev.copy()
        parent[r, 0] = 0
        for t in range(1, T + 1):
            parent[r, t] = t

        for s in range(T):
            base = prev[s]
            if base == neg_inf:
                continue

            block = 0.0
            for t in range(s + 1, T + 1):
                k = t - s - 1
                exponent = n_pow[k] - t_pow[t]
                if exponent >= 0.0:
                    e = math.exp(-exponent)
                    sig = 1.0 / (1.0 + e)
                else:
                    e = math.exp(exponent)
                    sig = e / (1.0 + e)
                block += low + amplitude * sig

                value = base + block
                if value > cur[t]:
                    cur[t] = value
                    parent[r, t] = s

        prev = cur

    return parent


def single_loss(env, T, chosen):
    low, high = env.arms[chosen]
    return float(_single_loss(low, high, env.a, env.b, T))


def block_loss(env, i, s, t):
    low, high = env.arms[i]
    return float(_block_loss(low, high, env.a, env.b, s, t))


def reconstruct_sequence(frontier, parent, T):
    K = len(frontier)
    lengths = [0] * K
    cur_t = T
    for r in range(K, 0, -1):
        if isinstance(parent, dict):
            s = parent[(r, cur_t)]
        else:
            s = int(parent[r, cur_t])
        lengths[r - 1] = cur_t - s
        cur_t = s

    seq = []
    for arm_id, length in zip(frontier, lengths):
        seq.extend([int(arm_id)] * length)

    seq2 = {}
    for x in seq:
        if x in seq2:
            seq2[x] += 1
        else:
            seq2[x] = 1

    return seq2


# if a >= b, trivial
# if a < b, dp problem

def solve_td(env, T):
    frontier = oc.FindFrontier(env.arms)
    lows = np.array([env.arms[i][0] for i in frontier], dtype=np.float64)
    highs = np.array([env.arms[i][1] for i in frontier], dtype=np.float64)

    parent = _solve_td_dp(lows, highs, float(env.a), float(env.b), int(T))
    return reconstruct_sequence(frontier, parent, T)


def oracle_solver(env, T):
    if env.a >= env.b:
        losses = [single_loss(env, T, i) for i in range(env.K)]
        return int(np.argmax(losses))
    else:
        return solve_td(env, T)


if __name__ == "__main__":
    ad_env = cl.env(alpha=0.6, beta=0.4)
    td_env = cl.env(alpha=0.4, beta=0.6)
    print(oracle_solver(ad_env, 1000))
    print(oracle_solver(td_env, 1000))
