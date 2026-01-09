"""概率统计直觉：抽样、置信、A/B直觉
运行：
    python 02_math_and_stats/probability_simulations.py
"""
import numpy as np


def coin_flip_law_of_large_numbers(p: float = 0.6, trials: int = 10000):
    rng = np.random.default_rng(0)
    flips = rng.random(trials) < p
    running_mean = flips.cumsum() / (np.arange(trials) + 1)
    print("final mean:", running_mean[-1], "(true p=", p, ")")


def normal_sampling_ci(n: int = 50, repeats: int = 2000):
    rng = np.random.default_rng(1)
    mu, sigma = 3.0, 2.0
    cover = 0
    for _ in range(repeats):
        x = rng.normal(mu, sigma, size=n)
        m = x.mean()
        se = x.std(ddof=1) / np.sqrt(n)
        # 近似95%置信区间（正态近似）
        lo, hi = m - 1.96 * se, m + 1.96 * se
        if lo <= mu <= hi:
            cover += 1
    print("coverage ~", cover / repeats)


def main():
    coin_flip_law_of_large_numbers()
    normal_sampling_ci()


if __name__ == "__main__":
    main()
