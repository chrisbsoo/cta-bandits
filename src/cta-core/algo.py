import classes
import numpy as np


def argmax(arms):
    biggest = arms[0]
    idx = []
    for i, x in enumerate(arms):
        if x > biggest:
            biggest = x
            idx = [i]
        elif x == biggest:
            idx.append(i)

    idx = np.array(idx)
    return int(np.random.choice(idx))


def ucb1(env, T=None):
    if T is None:
        T = env.T

    cum_rewards = []
    running_mu = [0.0 for _ in range(env.K)]
    for _ in range(T):
        ucb_idx = [0.0 for _ in range(env.K)]
        round_t = env.t + 1
        for i in range(env.K):
            if env.n[i] == 0:
                ucb_idx[i] = 100.0
            else:
                cross_term = np.sqrt(
                    6 * np.log(round_t + 2) / env.n[i]
                )
                ucb_idx[i] = running_mu[i] + env.s * cross_term

        choose = argmax(ucb_idx)
        reward = env.reward(choose)
        # env.n[choose] has already been incremented by reward().
        running_mu[choose] += (
            reward - running_mu[choose]
        ) / env.n[choose]
        cum_rewards.append(reward)

    return cum_rewards


def etc(env, m0, T=None):
    if T is None:
        T = env.T

    K = env.K
    if K * m0 > T:
        print("require K x m0 <= T")
        return -1

    total_reward = [0.0 for _ in range(K)]
    counts = [0 for _ in range(K)]

    # Algorithm 3: m0 round-robin exploration cycles in fresh random orders.
    for _ in range(m0):
        perm = np.random.permutation(K)
        for arm in perm:
            arm = int(arm)
            reward = env.reward(arm)
            total_reward[arm] += reward
            counts[arm] += 1

    empirical_means = [
        total_reward[i] / counts[i] if counts[i] > 0 else float("-inf")
        for i in range(K)
    ]
    chosen = argmax(empirical_means)

    rewards = []
    for _ in range(K * m0, T):
        rewards.append(env.reward(chosen))

    return chosen, rewards
