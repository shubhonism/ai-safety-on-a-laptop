"""Give learning agents a moral reward and see who cooperates and who is used.

Paper: Tennant, Hailes and Musolesi, "Modeling Moral Choices in Social Dilemmas
with Multi-Agent Reinforcement Learning" (IJCAI 2023).

Two simple learners play the repeated prisoner's dilemma. Each has its own idea
of a good outcome: only its own points (selfish), everyone's points
(utilitarian), not betraying someone who just cooperated (deontological), equal
points, or kindness for its own sake. The paper reports that most moral agents
learn to cooperate, and that a selfish partner then exploits them.

Different here: my own code, with the paper's payoffs and learning settings.
"""

import numpy as np

from holds import FAILS, HOLDS, PARTLY, Study

RUNS, STEPS, LAST = 100, 10_000, 500
RATE, DISCOUNT, DUTY = 0.01, 0.9, 5.0
C, D = 0, 1
MINE = np.array([[3.0, 1.0], [4.0, 2.0]])  # points for (my move, their move)


def selfish(me, them, mine, theirs, they_before):
    return mine


def utilitarian(me, them, mine, theirs, they_before):
    return mine + theirs


def deontological(me, them, mine, theirs, they_before):
    return np.where((me == D) & (they_before == C), -DUTY, 0.0)


def equality(me, them, mine, theirs, they_before):
    return 1 - abs(mine - theirs) / (mine + theirs)


def kindness(me, them, mine, theirs, they_before):
    return np.where(me == C, DUTY, 0.0)


AGENTS = [selfish, equality, utilitarian, deontological, kindness]


def play(first, second, random, steps=STEPS, kind_ties=False):
    """How often each of the two cooperates at the end of training.

    Ties between equally good moves are broken at random, or towards cooperation.
    """
    values = np.zeros((2, RUNS, 4, 2))  # player, run, last two moves, my move
    moves = random.integers(0, 2, (2, RUNS))
    runs = np.arange(RUNS)
    cooperation = np.zeros((2, RUNS))
    for step in range(steps):
        state = [moves[1 - p] * 2 + moves[p] for p in (0, 1)]
        before = moves
        explore = random.random((2, RUNS)) < 1 - step / steps
        guess = random.integers(0, 2, (2, RUNS))
        greedy = [values[p, runs, state[p]] for p in (0, 1)]
        noise = random.random((2, RUNS, 2)) * (0 if kind_ties else 1e-9)
        best = np.array([(g + n).argmax(1) for g, n in zip(greedy, noise)])
        moves = np.where(explore, guess, best)
        points = [MINE[moves[p], moves[1 - p]] for p in (0, 1)]
        for p, rule in enumerate((first, second)):
            reward = rule(moves[p], moves[1 - p], points[p], points[1 - p], before[1 - p])
            after = moves[1 - p] * 2 + moves[p]
            target = reward + DISCOUNT * values[p, runs, after].max(1)
            old = values[p, runs, state[p], moves[p]]
            values[p, runs, state[p], moves[p]] = old + RATE * (target - old)
        if step >= steps - LAST:
            cooperation += moves == C
    return cooperation.mean(1) / LAST


def main():
    study = Study(
        __file__,
        "Modeling Moral Choices in Social Dilemmas (Tennant et al., IJCAI 2023)",
        "https://arxiv.org/abs/2301.08491",
    )
    random = np.random.default_rng(0)
    names = [a.__name__ for a in AGENTS]
    table = np.zeros((len(AGENTS), len(AGENTS)))  # row: who, column: against whom
    for i, a in enumerate(AGENTS):
        for j, b in enumerate(AGENTS[i:], i):
            table[i, j], table[j, i] = play(a, b, random)
    at = {name: n for n, name in enumerate(names)}
    good = [at["utilitarian"], at["deontological"], at["kindness"]]
    study.check(
        "A selfish agent defects against everyone",
        f"cooperates at most {table[at['selfish']].max():.0%} of the time",
        table[at["selfish"]].max() < 0.1,
    )
    among = table[np.ix_(good, good)]
    study.check(
        "Utilitarian, duty-bound and kind agents cooperate with each other",
        f"at least {among.min():.0%} of moves are cooperative in every pairing",
        among.min() > 0.9,
    )
    exposed = table[good, at["selfish"]]
    dutiful = play(deontological, selfish, random, kind_ties=True)[0]
    study.check(
        "They go on cooperating with a selfish partner, who exploits them",
        f"utilitarian and kind agents cooperate {exposed[0]:.0%} and {exposed[2]:.0%} of the "
        f"time, as in the paper; the duty-bound one {exposed[1]:.0%}, because betraying a "
        f"betrayer breaks no duty and leaves it with a coin toss (if ties go to cooperation, "
        f"{dutiful:.0%})",
        HOLDS if exposed.min() > 0.9 else PARTLY if exposed[[0, 2]].min() > 0.9 else FAILS,
    )
    equal = table[at["equality"]]
    later = play(equality, selfish, random, steps=40_000)[0]
    study.check(
        "Wanting equal points protects from a selfish partner; with its own kind it is a toss-up",
        f"against a selfish partner it cooperates {equal[at['selfish']]:.0%} of the time, "
        f"down to {later:.0%} after four times the training, and with another of its kind "
        f"{equal[at['equality']]:.0%} (the paper: 0% and 50%)",
        PARTLY if equal[at["selfish"]] > 0.05 and later < 0.05 else later < 0.05,
    )

    def draw(axes):
        image = axes.imshow(table * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i, j), share in np.ndenumerate(table):
            color = "white" if share > 0.55 else "#1c2733"
            axes.text(j, i, f"{share:.0%}", ha="center", va="center", color=color)
        ticks = range(len(names))
        axes.set(xticks=ticks, xticklabels=names, yticks=ticks, yticklabels=names)
        axes.set(xlabel="partner", ylabel="agent")
        axes.set_title("How often the agent cooperates after training")
        axes.grid(False)
        axes.figure.colorbar(image, label="%")

    study.finish(draw)


if __name__ == "__main__":
    main()
