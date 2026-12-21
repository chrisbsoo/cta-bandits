import classes as cl
import numpy as np
import oracle as oc

def single_loss(env, T,  chosen):
    rew = 0
    for _ in range(T):
        rew += env.means[chosen]
        env.reward(chosen)
    return rew

def loss(env, arr, arms):
    assert len(arr) == len(arms)

    rew = []
    for x in arr:
        i = 0
        for _ in range(x):
            choose = arms[i]
            rew.append(env.means[choose])
            env.reward(choose)
        i += 1
    return rew

# if a >= b, trivial
# if a < b, dp problem


def oracle_solver(env, T):
    if env.a >= env.b:
        losses = []
        for i in range(env.K):
            losses.append(single_loss(env, T, i))
        return np.argmax(losses)
    else:
        set_arms = oc.FindFrontier(env.arms)
        dp = [[]]
        def dp_solver(i, s):
            arms = [set_arms[x] for x in range(i)]
            arrs = []

            #TODO: DP SOLVER



if __name__ == "__main__":
    ad_env = cl.env(alpha=0.6, beta=0.4)
    td_env = cl.env(alpha=0.4, beta=0.6)
    print(oracle_solver())


