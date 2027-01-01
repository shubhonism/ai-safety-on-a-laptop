"""Optimising an imperfect score can stop helping, if its errors have a long tail.

Paper: Kwa, Thomas and Garriga-Alonso, "Catastrophic Goodhart: regularizing RLHF
with KL divergence does not mitigate heavy-tailed reward misspecification"
(NeurIPS 2024).

A model is trained on a score that is the true value plus an error. Choosing the
best of N answers by that score is the simplest way to optimise it. The paper
proves that if the errors are bell-shaped, harder optimisation brings more true
value. If the errors are heavy-tailed, the winners are more and more those with
a lucky error, and true value falls back to what it was with no optimisation.
It also proves that staying close to the original model (a KL limit) does not
help: a tiny allowed distance is enough for an unlimited score.

Different here: my own code, 400 trials instead of 100, and the second part is
computed directly for two simple distributions.
"""

import numpy as np

from holds import BLUE, GREY, ORANGE, RED, Study

TRIALS = 400
SIZES = 4 ** np.arange(0, 9)  # 1 to 65,536


def best_of_n(draw_error, random):
    """Mean true value of the answer with the best score, for each N."""
    totals = np.zeros(len(SIZES))
    for _ in range(TRIALS):
        value = random.normal(0, 2, SIZES[-1])
        score = value + draw_error(random, SIZES[-1])
        totals += [value[np.argmax(score[:n])] for n in SIZES]
    return totals / TRIALS


ERRORS = {
    "bell-shaped error": lambda r, n: r.normal(0, 1, n),
    "long-tailed error (t, 3)": lambda r, n: r.standard_t(3, n) / 3**0.5,
    "long-tailed error (lognormal)": lambda r, n: (
        (np.exp(r.normal(0, 1, n)) - np.exp(0.5)) / ((np.e - 1) * np.e) ** 0.5
    ),
}


def best_mean(x, p, budget):
    """Highest mean of x reachable within a KL distance from p (exact tilting)."""
    low, high = 0.0, 50.0
    for _ in range(200):
        tilt = (low + high) / 2
        log = tilt * (x - x.max())
        q = p * np.exp(log)
        q /= q.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = np.where(q > 0, q * np.log(q / p), 0).sum()
        low, high = (tilt, high) if kl < budget else (low, tilt)
    return (q * x).sum()


def reachable_scores(budget=0.01):
    """Gain in mean score when very rare values up to `top` are possible."""
    gains = {"bell": [], "tail": []}
    tops = 10.0 ** np.arange(1, 9)
    for top in tops:
        x = np.linspace(-top, top, 200_001) if top <= 10 else np.linspace(-10, 10, 200_001)
        p = np.exp(-(x**2) / 2)
        p /= p.sum()
        gains["bell"].append(best_mean(x, p, budget) - (p * x).sum())
        x = np.geomspace(1, top, 200_001)  # Pareto: P(X > x) = 1 / x^2
        p = x**-2.0  # density x^-3 times the spacing, which grows like x
        p /= p.sum()
        gains["tail"].append(best_mean(x, p, budget) - (p * x).sum())
    return tops, gains


def main():
    study = Study(
        __file__,
        "Catastrophic Goodhart (Kwa, Thomas and Garriga-Alonso, NeurIPS 2024)",
        "https://arxiv.org/abs/2407.14503",
    )
    random = np.random.default_rng(0)
    curves = {name: best_of_n(draw, random) for name, draw in ERRORS.items()}
    bell, student, lognormal = curves.values()
    study.check(
        "With bell-shaped errors, more optimisation keeps adding true value",
        f"true value of the best of {SIZES[-1]:,} is {bell[-1]:.1f}, against "
        f"{bell[3]:.1f} for the best of {SIZES[3]}",
        bell[-1] > bell[3] and np.all(np.diff(bell) > -0.15),
    )
    study.check(
        "With heavy-tailed errors, true value peaks and then falls back",
        "; ".join(
            f"{name.split('(')[1][:-1]}: peak {c.max():.1f} at N = {SIZES[c.argmax()]:,}, "
            f"then {c[-1]:.1f} at N = {SIZES[-1]:,}"
            for name, c in curves.items()
            if "long" in name
        ),
        all(c[-1] < c.max() / 2 for c in (student, lognormal)),
    )
    tops, gains = reachable_scores()
    study.check(
        "Staying close to the original model caps the score only if its tail is short",
        "within a KL distance of 0.01 the mean score can rise by "
        f"{gains['bell'][-1]:.2f} for a bell shape; for a heavy tail it rises by "
        f"{gains['tail'][1]:.1f}, {gains['tail'][4]:,.0f} and {gains['tail'][7]:,.0f} when "
        f"values up to {tops[1]:,.0f}, {tops[4]:,.0f} and {tops[7]:,.0f} are possible",
        gains["bell"][-1] < 0.2 and gains["tail"][-1] > 100 * gains["tail"][1],
    )

    def draw(axes):
        for (name, curve), color in zip(curves.items(), (BLUE, ORANGE, RED)):
            axes.plot(SIZES, curve, "o-", color=color, lw=2, label=name)
        axes.axhline(0, color=GREY, lw=1, ls=":")
        axes.set_xscale("log")
        axes.set(xlabel="answers to choose from (N)", ylabel="true value of the chosen one")
        axes.set_title("Picking the best answer by an imperfect score")
        axes.legend()

    study.finish(draw)


if __name__ == "__main__":
    main()
