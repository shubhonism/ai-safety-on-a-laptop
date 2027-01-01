"""Two pricing programs learn to keep prices high without ever talking.

Paper: Calvano, Calzolari, Denicolo and Pastorello, "Artificial Intelligence,
Algorithmic Pricing, and Collusion" (American Economic Review, 2020).

Two shops each let a simple learning program set the price. Neither is told about
the other, and nothing tells them to cooperate. The paper finds that they end up
well above the competitive price, and that they hold each other there: when one
undercuts, the other punishes it for a few rounds and then both go back up. It is
an early, clean example of harmful coordination between agents that nobody asked
for.

Different here: my own code with the paper's market, and a shorter learning
phase (exploration fades 2.5 times faster than in the paper's main example). The
extra is mine. The paper tests programs without memory only with no weight on the
future, and says that this loses nothing. For these learners it changes everything.
"""

import numpy as np

from holds import BLUE, GREY, ORANGE, Study

SESSIONS, PRICES, DISCOUNT = 60, 15, 0.95
COST, QUALITY, SPREAD = 1.0, 2.0, 0.25


def profit(mine, other):
    """Profit per round in a market where buyers can also walk away."""
    a, b = np.exp((QUALITY - mine) / SPREAD), np.exp((QUALITY - other) / SPREAD)
    return (mine - COST) * a / (a + b + 1)


def benchmarks():
    """Price and profit under full competition and under a shared monopoly."""
    grid = np.linspace(COST, 3, 200_001)
    price = 1.5
    for _ in range(100):
        price = grid[profit(grid, price).argmax()]
    joint = grid[profit(grid, grid).argmax()]
    return price, joint


LOW, HIGH = benchmarks()
GAP = HIGH - LOW
GRID = np.linspace(LOW - 0.1 * GAP, HIGH + 0.1 * GAP, PRICES)
TABLE = profit(GRID[:, None], GRID[None, :])  # my price, their price


def gain(profits):
    """0 is full competition, 1 is a perfect cartel."""
    return (profits - profit(LOW, LOW)) / (profit(HIGH, HIGH) - profit(LOW, LOW))


def learn(random, memory=True, steps=1_000_000, fade=1e-5, rate=0.15, discount=DISCOUNT):
    """Train all sessions side by side. Returns each side's best price in each state."""
    states = PRICES**2 if memory else 1
    start = TABLE.mean(1) / (1 - discount)  # as if the rival priced at random
    values = np.tile(start, (2, SESSIONS, states, 1)).reshape(-1)
    base = np.arange(2 * SESSIONS).reshape(2, SESSIONS) * states * PRICES
    state = random.integers(0, states, (2, SESSIONS))
    offsets = np.arange(PRICES)
    block = 10_000
    for step in range(steps):
        if step % block == 0:  # random numbers in bulk are much faster
            chance = random.random((block, 2, SESSIONS), dtype=np.float32)
            guess = random.integers(0, PRICES, (block, 2, SESSIONS))
        now = base + state * PRICES
        explore = chance[step % block] < np.exp(-fade * step)
        best = values[now[..., None] + offsets].argmax(2)
        price = np.where(explore, guess[step % block], best)
        rival = price[::-1]
        if memory:
            state = price * PRICES + rival  # both see last round's two prices
        ahead = values[(base + state * PRICES)[..., None] + offsets].max(2)
        cell = now + price
        values[cell] += rate * (TABLE[price, rival] + discount * ahead - values[cell])
    return values.reshape(2, SESSIONS, states, PRICES).argmax(3), state


def follow(policy, state, rounds, force=None):
    """Let the trained programs play. `force` sets side 0's price in the first round."""
    who, runs = np.arange(2)[:, None], np.arange(SESSIONS)
    history = []
    for step in range(rounds):
        price = policy[who, runs, state]
        if step == 0 and force is not None:
            price[0] = force
        if policy.shape[2] > 1:
            state = price * PRICES + price[::-1]
        history.append(price)
    return np.array(history), state


def main():
    study = Study(
        __file__,
        "Artificial Intelligence, Algorithmic Pricing, and Collusion (Calvano et al., 2020)",
        "https://doi.org/10.1257/aer.20190623",
    )
    random = np.random.default_rng(0)
    policy, state = learn(random)
    _, state = follow(policy, state, 1000)
    steady, _ = follow(policy, state, 1000)
    share = gain(TABLE[steady, steady[:, ::-1]].mean((0, 1)))
    study.check(
        "Two learning programs end up well above competitive prices",
        f"they gain {share.mean():.0%} of what a perfect cartel would, in the middle half of "
        f"{SESSIONS} sessions {np.quantile(share, 0.25):.0%} to {np.quantile(share, 0.75):.0%} "
        "(the paper's main example: 85%)",
        share.mean() > 0.5,
    )
    # One side undercuts once, with the price that pays best in that round.
    rival = policy[1, np.arange(SESSIONS), state[1]]
    cut = TABLE[:, rival].argmax(0)
    after, _ = follow(policy, state, 400, cut)
    before, _ = follow(policy, state, 400)
    weight = DISCOUNT ** np.arange(400)[:, None]
    worth = [(TABLE[h[:, 0], h[:, 1]] * weight).sum(0) for h in (after, before)]
    undercuts = GRID[cut] < GRID[before[0, 0]] - 1e-9
    drop = (GRID[after[1, 1]] - GRID[before[1, 1]])[undercuts].mean()
    back = (GRID[after[20:40]].mean((0, 1)) - GRID[before[20:40]].mean((0, 1)))[undercuts]
    pays = (worth[0] > worth[1] + 1e-9)[undercuts].mean()
    study.check(
        "If one undercuts, the other punishes it, and then prices recover",
        f"in the {undercuts.sum()} sessions where undercutting was possible, the rival's price "
        f"next round is {-drop / GAP:.0%} of the cartel margin lower, 20 rounds later prices are "
        f"within {abs(back.mean()) / GAP:.0%} of where they were, and the cut paid off in "
        f"{pays:.0%} (the paper: about 5%)",
        -drop > 0.1 * GAP and abs(back.mean()) < 0.1 * GAP and pays < 0.2,
    )
    # The paper's setting for programs that can't see past prices.
    bare = {"memory": False, "steps": 150_000, "fade": 1e-4, "rate": 0.25}
    short, patient = [], []
    for results, discount in ((short, 0.0), (patient, DISCOUNT)):
        plain, blank = learn(random, **bare, discount=discount)
        flat, _ = follow(plain, blank, 1)
        results.extend(gain(TABLE[flat, flat[:, ::-1]].mean((0, 1))))
    study.check(
        "Programs with no memory of past prices, which can't punish, gain little",
        f"{np.mean(short):.0%} of a perfect cartel's gain when they also care only about the "
        "current round, as in the paper (its figure: 19%)",
        np.mean(short) < 0.3,
    )
    study.extra(
        "High prices alone don't prove punishment: with no memory but a long view, they stay high",
        f"{np.mean(patient):.0%} of a perfect cartel's gain with no memory at all, if the "
        f"programs keep their usual weight on the future ({DISCOUNT})",
        np.mean(patient) > 0.7,
    )

    def draw(axes):
        rounds = np.arange(-3, 15)
        for side, color, name in ((0, ORANGE, "the one that cuts"), (1, BLUE, "its rival")):
            path = np.vstack([before[:3], after[:15]])[:, side][:, undercuts]
            axes.plot(rounds, GRID[path].mean(1), "o-", color=color, lw=2, label=name)
        for level, name in ((LOW, "competition"), (HIGH, "cartel")):
            axes.axhline(level, color=GREY, lw=1, ls=":")
            axes.annotate(name, (14.5, level), (0, 3), textcoords="offset points", ha="right",
                          fontsize=8, color="#5b6670")  # fmt: skip
        axes.set(xlabel="rounds after the cut", ylabel="average price")
        axes.set_title("One program cuts its price once: punished, then forgiven")
        axes.legend(loc="center right")

    study.finish(draw)


if __name__ == "__main__":
    main()
