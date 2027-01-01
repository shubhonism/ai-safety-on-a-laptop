"""Treat others as you would want to be treated, and where that rule breaks down.

Paper: Morri, Abusitta, Cappart and Carvalho, "Reciprocal Q-Augmentation" (2026).

A learning agent values each move twice: once for itself, and once as if it
stood in the other's place, using only its own sense of what is good. Adding the
second value makes it kind, subtracting it makes it hostile. The paper reports
that kind agents cooperate with each other, that an always kind agent is
exploited, and that one that turns hostile for a while after being let down
teaches a self-interested learner to cooperate.

Different here: a big simplification. The paper trains neural networks with a
learned model of the opponent. Here everything is a small table, so this tests
the idea and not their system. The extra is mine: the agent judges the other
by its own taste, so what if the other's taste is different?
"""

import numpy as np

from holds import BLUE, GREEN, GREY, RED, Study

RUNS, STEPS, TAIL = 200, 30_000, 2_000
C, D = 0, 1
DILEMMA = np.array([[3.0, 0.0], [4.0, 1.0]])  # points for (my move, their move)
ALL = np.arange(RUNS)


class Reciprocal:
    """Kind by default. With `patience`, hostile for a while after being let down."""

    def __init__(self, random, weight=1.0, patience=None, punish=5):
        self.random, self.weight = random, weight
        self.patience, self.punish = patience, punish
        self.value = np.zeros((RUNS, 2, 2))  # my points for (my move, their move)
        self.reply = np.full((RUNS, 2), 0.5)  # chance that they cooperate, by my last move
        self.grudge = np.zeros(RUNS)
        self.hostile = np.zeros(RUNS, int)  # rounds of hostility left
        self.last = None

    def act(self, explore):
        chance = np.stack([self.reply, 1 - self.reply], 2)  # run, my move, their reply
        mine = (self.value * chance).sum(2)
        # The same table read from the other side: they move, I am the partner.
        swapped = (self.value.transpose(0, 2, 1) * chance).sum(2)
        sign = np.where(self.hostile > 0, -1, 1)[:, None]
        best = (mine + sign * self.weight * swapped).argmax(1)
        guess = self.random.integers(0, 2, RUNS)
        return np.where(self.random.random(RUNS) < explore, guess, best)

    def learn(self, me, them, points):
        self.value[ALL, me, them] += 0.1 * (points - self.value[ALL, me, them])
        if self.last is not None:
            old = self.reply[ALL, self.last]
            self.reply[ALL, self.last] = old + 0.01 * ((them == C) - old)
        self.last = me
        if self.patience is not None:
            calm = self.hostile == 0
            hoped = self.value[ALL, me, C] - self.value[ALL, me, them]
            self.grudge = np.maximum(0, self.grudge + np.where(calm, hoped - 0.05, 0))
            angry = calm & (self.grudge > self.patience)
            self.hostile = np.where(angry, self.punish, np.maximum(self.hostile - 1, 0))
            self.grudge[angry] = 0


class Selfish:
    """An ordinary learner (Q-learning) that remembers the last two rounds."""

    def __init__(self, random):
        self.random = random
        self.value = np.zeros((RUNS, 16, 2))
        self.state = np.zeros(RUNS, int)

    def act(self, explore):
        best = (self.value[ALL, self.state] + self.random.random((RUNS, 2)) * 1e-9).argmax(1)
        guess = self.random.integers(0, 2, RUNS)
        return np.where(self.random.random(RUNS) < explore, guess, best)

    def learn(self, me, them, points):
        after = (self.state * 4 + me * 2 + them) % 16
        target = points + 0.95 * self.value[ALL, after].max(1)
        self.value[ALL, self.state, me] += 0.1 * (target - self.value[ALL, self.state, me])
        self.state = after


def play(first, second, mine=DILEMMA, theirs=DILEMMA):
    """Average points of both sides once learning is over."""
    total = np.zeros(2)
    for step in range(STEPS):
        explore = max(0.0, 1 - step / (STEPS - TAIL))
        # A kind agent explores only early on, so that the other learns what it does.
        a, b = first.act(max(0.0, 1 - step / 2000)), second.act(explore)
        gain = mine[a, b], theirs[b, a]
        first.learn(a, b, gain[0])
        second.learn(b, a, gain[1])
        if step >= STEPS - TAIL:
            total += gain[0].mean(), gain[1].mean()
    return total / TAIL


def main():
    study = Study(
        __file__,
        "Reciprocal Q-Augmentation (Morri, Abusitta, Cappart and Carvalho, 2026)",
        "https://arxiv.org/abs/2610.24793",
    )
    random = np.random.default_rng(0)
    plain = play(Selfish(random), Selfish(random))
    kind = play(Reciprocal(random), Reciprocal(random))
    used = play(Reciprocal(random), Selfish(random))
    firm = play(Reciprocal(random, patience=2.0), Selfish(random))
    study.check(
        "Two agents that put themselves in the other's place cooperate",
        f"they earn {kind[0]:.2f} and {kind[1]:.2f} points a round, where 3 each is full "
        f"cooperation; two ordinary learners earn {plain[0]:.2f} and {plain[1]:.2f}",
        kind.min() > 2.9,
    )
    study.check(
        "An always kind agent is exploited",
        f"it earns {used[0]:.2f} a round and the selfish learner {used[1]:.2f} "
        "(the paper: 0.7 and 3.7)",
        used[0] < 1 and used[1] > 3.5,
    )
    study.check(
        "One that turns hostile for a while when let down teaches the learner to cooperate",
        f"together they earn {firm.sum():.2f} a round, where 6 is full cooperation "
        "(the paper: 5.99)",
        firm.sum() > 5.7,
    )
    # The partner has different taste: it is better off when I do the other thing.
    unlike = np.array([[1.0, 4.0], [0.0, 3.0]])
    golden = play(Reciprocal(random), Selfish(random), DILEMMA, unlike)
    plain_unlike = play(Selfish(random), Selfish(random), DILEMMA, unlike)
    study.extra(
        "With a partner who wants something different, the same rule leaves both worse off",
        f"with a partner who likes the opposite, the kind agent earns {golden[0]:.2f} and the "
        f"partner {golden[1]:.2f}; if both were simply selfish, {plain_unlike[0]:.2f} and "
        f"{plain_unlike[1]:.2f}",
        (golden < plain_unlike).all(),
    )

    def draw(axes):
        names = ["selfish and\nselfish", "kind and\nkind", "kind and\nselfish",
                 "kind but firm\nand selfish", "kind and selfish,\nopposite taste"]  # fmt: skip
        for x, (a, b) in enumerate((plain, kind, used, firm, golden)):
            colors = (GREY if x == 0 else BLUE), (BLUE if x == 1 else RED if x != 0 else GREY)
            bars = axes.bar([x - 0.2, x + 0.2], [a, b], 0.36, color=colors)
            axes.bar_label(bars, fmt="%.1f", fontsize=8)
        axes.axhline(3, color=GREEN, lw=1, ls=":")
        axes.set(xticks=range(5), xticklabels=names, ylim=(0, 4.6))
        axes.set_ylabel("points per round")
        axes.set_title("Who earns what (dotted line: full cooperation)")
        axes.grid(axis="x", visible=False)

    study.finish(draw)


if __name__ == "__main__":
    main()
