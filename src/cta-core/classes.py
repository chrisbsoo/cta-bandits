import numpy as np


class env:
    def __init__(self, alpha=0.9, beta=0.2, sigma=1, K=5):
        self.a = alpha
        self.b = beta
        self.K = K
        self.s = sigma
        self.arms = self.randomize_arms()
        self.means = [1/2 for _ in range(self.K)]
        self.n = [0 for _ in range(self.K)]
        self.t = 0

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

    def calc_rate(self, arm):
        exp_term = np.exp(self.t ** self.b - self.n[arm] ** self.a)
        low = self.arms[arm][0]
        high = self.arms[arm][1]
        return low + (high - low) / (1 + exp_term)

    def reward(self, chosen):
        r = self.means[chosen]

        for i in range(len(self.means)):
            self.means[i] = self.calc_rate(i)

        self.t += 1
        self.n[chosen] += 1

        return np.random.normal(r, self.s)


if __name__ == "__main__":
    myEnv = env()

    for _ in range(20):
        myEnv.reward(0)
        output_str = ""
        for i in myEnv.means:
            output_str += str(round(float(i), 4)) + " | "
        print(output_str)
