import math

import numpy as np


def _sigmoid(x):
    """Numerically stable sigmoid: 1 / (1 + exp(-x))."""
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


class env:
    def __init__(self, alpha=0.9, beta=0.2, sigma=1, K=5):
        self.a = alpha
        self.b = beta
        self.K = K
        self.s = sigma

        self.arms = self.randomize_arms()

        # t is the number of completed rounds, so the next round is t + 1.
        self.t = 0
        self.n = [0 for _ in range(self.K)]
        self.means = [self.calc_rate(i) for i in range(self.K)]

        # Snapshots used by reset(). Copies are essential: otherwise these
        # alias the mutable lists and are overwritten as the environment runs.
        self.mean_cache = self.means.copy()
        self.n_cache = self.n.copy()

    def randomize_arms(self):
        arms = []
        for _ in range(self.K):
            x = np.random.uniform(low=0, high=1)
            y = np.random.uniform(low=0, high=1)
            if x > y:
                arms.append((y, x))
            else:
                arms.append((x, y))

        return arms

    def calc_rate(self, arm, t=None, n=None):
        # Rounds are 1-indexed: at the start t completed rounds means the next
        # round is t + 1. Mean is L + (U - L) * S(n^alpha - t^beta).
        if t is None:
            t = self.t + 1
        if n is None:
            n = self.n[arm]

        low = self.arms[arm][0]
        high = self.arms[arm][1]
        exponent = (n ** self.a) - (t ** self.b)
        # exp is only ever evaluated on a non-positive argument, which avoids
        # overflow warnings for large t.
        return low + (high - low) * _sigmoid(exponent)

    def reward(self, chosen):
        r = self.means[chosen]

        self.t += 1
        self.n[chosen] += 1
        self.means = [self.calc_rate(i) for i in range(self.K)]

        return np.random.normal(r, self.s)

    def reset(self):
        self.means = self.mean_cache.copy()
        self.t = 0
        self.n = self.n_cache.copy()


if __name__ == "__main__":
    myEnv = env()

    for _ in range(20):
        myEnv.reward(0)
        output_str = ""
        for i in myEnv.means:
            output_str += str(round(float(i), 4)) + " | "
        print(output_str)
