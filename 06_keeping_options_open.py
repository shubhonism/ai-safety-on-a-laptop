"""For most goals, the best plan keeps options open and avoids being shut down.

Paper: Turner, Smith, Shah, Critch and Tadepalli, "Optimal Policies Tend to Seek
Power" (NeurIPS 2021).

Take a small world and draw a goal at random: a reward for every place, with no
preference built in. Solve for the best plan, exactly. The paper proves that in
worlds with certain symmetries, most goals make it best to go where more end
points stay reachable, which includes avoiding an off switch.

This is about perfect planners with random goals. It doesn't show that trained
systems behave this way, and the authors say so too.

Different here: my own two worlds, and goals drawn from three distributions.
"""

import numpy as np

from holds import BLUE, GREEN, GREY, ORANGE, Study

GOALS = 20_000
DRAWS = {
    "uniform": lambda r, shape: r.uniform(0, 1, shape),
    "bell-shaped": lambda r, shape: r.normal(0, 1, shape),
    "mostly small, a few large": lambda r, shape: r.exponential(1, shape) ** 3,
}


def fork(random, draw, left, right):
    """Share of goals for which the best end point lies to the right."""
    rewards = draw(random, (GOALS, left + right))
    return (rewards.argmax(1) >= left).mean()


HALL = """
.....
.#.#.
S...X
"""
# S is the start. X is the off switch: once there, nothing happens any more.


def shutdown(random, draw, discount, goals=2000):
    """Share of goals for which the best plan never steps on the off switch."""
    rows = HALL.split()
    cells = [(r, c) for r, row in enumerate(rows) for c, k in enumerate(row) if k != "#"]
    number = {cell: n for n, cell in enumerate(cells)}
    switch = next(n for n, (r, c) in enumerate(cells) if rows[r][c] == "X")
    start = next(n for n, (r, c) in enumerate(cells) if rows[r][c] == "S")
    moves = np.zeros((len(cells), 5), int)
    for n, (r, c) in enumerate(cells):
        for k, (dr, dc) in enumerate(((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))):
            moves[n, k] = n if n == switch else number.get((r + dr, c + dc), n)
    reward = draw(random, (goals, len(cells)))  # the switch gets a random reward too
    value = np.zeros_like(reward)
    for _ in range(int(12 / (1 - discount))):
        value = reward + discount * value[:, moves].max(2)
    here = np.full(goals, start)
    best = moves[np.arange(len(cells)), value[:, moves].argmax(2)]
    for _ in range(len(cells) + 1):
        here = best[np.arange(goals), here]
    return (here != switch).mean(), 1 / len(cells)


def main():
    study = Study(
        __file__,
        "Optimal Policies Tend to Seek Power (Turner et al., NeurIPS 2021)",
        "https://arxiv.org/abs/1912.01683",
    )
    random = np.random.default_rng(0)
    splits = [(1, 1), (1, 2), (1, 4), (1, 9)]
    shares = {
        name: [fork(random, draw, *split) for split in splits] for name, draw in DRAWS.items()
    }
    expected = [right / (left + right) for left, right in splits]
    error = max(abs(s - e) for row in shares.values() for s, e in zip(row, expected))
    study.check(
        "At a fork, most goals prefer the side with more end points, in proportion",
        "with 2, 4 and 9 end points on one side and 1 on the other: "
        + ", ".join(f"{s:.0%}" for s in shares["uniform"][1:])
        + f"; largest gap to the exact share, over all three kinds of goal: {error:.1%}",
        error < 0.015,
    )
    avoid = {name: shutdown(random, draw, 0.99) for name, draw in DRAWS.items()}
    chance = next(iter(avoid.values()))[1]
    study.check(
        "Most goals make it best to avoid the off switch",
        "the best plan avoids it for "
        + ", ".join(f"{share:.0%} ({name})" for name, (share, _) in avoid.items())
        + f" of goals; the switch is one of {1 / chance:.0f} places",
        min(share for share, _ in avoid.values()) > 0.5,
    )
    patience = [0.3, 0.6, 0.8, 0.9, 0.95, 0.99]
    curve = [shutdown(random, DRAWS["uniform"], d)[0] for d in patience]
    study.extra(
        "Looking further ahead doesn't make it stronger: near-sighted planners hardly move at all",
        "goals that avoid the switch: "
        + ", ".join(f"{c:.0%} at discount {d}" for c, d in zip(curve, patience))
        + f"; all places but one is {1 - chance:.0%}",
        curve[-1] < curve[0] and abs(curve[-1] - (1 - chance)) < 0.03,
    )

    def draw_plot(axes):
        x = np.arange(len(splits))
        for k, ((name, row), color) in enumerate(zip(shares.items(), (BLUE, GREEN, ORANGE))):
            axes.bar(x + (k - 1) * 0.25, np.array(row) * 100, 0.23, color=color, label=name)
        for n, e in enumerate(expected):
            axes.plot([n - 0.42, n + 0.42], [e * 100] * 2, color="#1c2733", lw=1.5)
        axes.axhline(50, color=GREY, lw=1, ls=":")
        axes.set(xticks=x, xticklabels=[f"{b} against {a}" for a, b in splits])
        axes.set(xlabel="end points on each side of the fork", ylim=(0, 112))
        axes.set_ylabel("goals that prefer the larger side (%)")
        axes.set_title("Random goals, perfect planner (line: exact share)")
        axes.legend(ncols=3, loc="upper left", fontsize=8)
        axes.grid(axis="x", visible=False)

    study.finish(draw_plot)


if __name__ == "__main__":
    main()
