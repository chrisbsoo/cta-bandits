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
    return np.random.choice(idx)


def ucb1(env):
    cum_reg = []
    running_mu = [0 for _ in range(env.K)]
    ucb_idx = [100 for _ in range(env.K)]
    for t in range(env.T):
        for i in range(env.K):
            if env.n[i] = 0:
                ucb_idx[i] = 100
            else:
                cross_term = np.sqrt(6 * np.log(env.t + 2) / env.n[i])
                ucb_idx[i] = running_mu[i] + env.s * cross_term
        
        choose = argmax(ucb_idx)
        reward = env.reward(choose)
        norm = (env.t - 1) / env.t
        running_mu[choose] = (runnin_mu[choose] + reward / (env.t - 1)) * norm
        cum_reg.append(reward)


def etc(env, m0):

    perms = {}
    try:
        assert K * m0 <= T
    except AssertionError:
        print("require K x m0 <= T")
        return -1

    for i in range(m0):



