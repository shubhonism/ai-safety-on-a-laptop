"""About one in ten stubborn members can flip what a whole population agrees on.

Paper: Xie, Sreenivasan, Korniss, Zhang, Lim and Szymanski, "Social consensus
through the influence of committed minorities" (Physical Review E, 2011).

Agents meet in pairs and try to use the same word. All of them start with word
B, except a small group that always says A and never changes its mind. The paper
finds a sharp threshold near 10%: below it the change takes so long that it
never happens in practice, above it the whole population switches quickly.

Recent work finds the same kind of tipping in groups of language models, with
thresholds from 2% to 67% depending on the model (Ashery, Aiello and
Baronchelli, Science Advances 2025). That part needs large models and is not
repeated here.

Different here: my own code, everyone can meet everyone.
"""

import numpy as np

from holds import BLUE, GREY, ORANGE, Study

RUNS = 40


def simulate(people, shares, rounds, random):
    """Time until nobody uses B alone or as an option, for each share and run.

    Everyone can meet everyone, so only the counts matter: how many hold A, B,
    or both words.
    """
    committed = np.repeat(np.round(np.array(shares) * people).astype(int), RUNS)
    a = np.zeros_like(committed)
    b = people - committed
    both = np.zeros_like(committed)
    done = np.full(len(committed), np.inf)
    for step in range(rounds * people):
        # Draw a speaker and a different listener from the counts.
        pick = random.integers(0, people, len(a))
        talk = 1 + (pick >= committed + a) + (pick >= committed + a + b)
        talk = np.where(pick < committed, 0, talk)  # 0 committed, 1 A, 2 B, 3 both
        left = [committed - (talk == 0), a - (talk == 1), b - (talk == 2)]
        pick = random.integers(0, people - 1, len(a))
        edge = np.cumsum(left, 0)
        hear = (pick >= edge[0]) * 1 + (pick >= edge[1]) + (pick >= edge[2])
        says_a = (talk < 2) | ((talk == 3) & (random.random(len(a)) < 0.5))
        knows = np.where(says_a, hear != 2, hear >= 2)
        for who in (talk, hear):  # agreement: both keep only that word
            settle = knows & (who == 3)
            both -= settle
            a += settle & says_a
            b += settle & ~says_a
        learns = ~knows & (hear > 0)  # the listener adds the new word
        both += learns
        a -= learns & (hear == 1)
        b -= learns & (hear == 2)
        finished = (b + both == 0) & np.isinf(done)
        done[finished] = step / people
        if step % people == 0 and np.isfinite(done).all():
            break
    return done.reshape(len(shares), RUNS)


def main():
    study = Study(
        __file__,
        "Social consensus through the influence of committed minorities (Xie et al., 2011)",
        "https://arxiv.org/abs/1102.3931",
    )
    random = np.random.default_rng(0)
    shares = [0.04, 0.06, 0.08, 0.09, 0.10, 0.11, 0.12, 0.14, 0.16]
    rounds = 400
    sizes = (100, 500)
    times = {people: simulate(people, shares, rounds, random) for people in sizes}
    flipped = {k: np.isfinite(t).mean(1) for k, t in times.items()}
    large = flipped[500]
    study.check(
        "Below a tenth, the stubborn group gets nowhere; above it, everyone switches",
        "populations of 500 that switched: "
        + ", ".join(f"{f:.0%} at {s:.0%}" for s, f in zip(shares, large)),
        large[shares.index(0.08)] < 0.1 and large[shares.index(0.12)] > 0.9,
    )
    middle = np.median(times[500][shares.index(0.16)])
    near = np.median(times[500][shares.index(0.12)])
    study.check(
        "Past the threshold the switch is fast",
        f"with 16% committed it takes about {middle:.0f} rounds, in which each member "
        f"speaks once on average; with 12%, about {near:.0f}",
        middle < 100,
    )
    study.check(
        "The threshold is sharper in larger populations",
        f"at 8%, {flipped[100][2]:.0%} of populations of 100 switched and "
        f"{large[2]:.0%} of those of 500",
        flipped[100][2] > large[2],
    )

    def draw(axes):
        for people, color in zip(sizes, (ORANGE, BLUE)):
            axes.plot(
                np.array(shares) * 100, flipped[people] * 100, "o-", color=color, lw=2,
                label=f"{people} members",
            )  # fmt: skip
        axes.axvline(9.8, color=GREY, lw=1, ls=":")
        axes.annotate("9.8%, the paper's value", (9.8, 4), (5, 0), textcoords="offset points",
                      color="#5b6670", fontsize=8)  # fmt: skip
        axes.set(xlabel="committed members (%)", ylabel="populations that switched (%)")
        axes.set_title(f"Who changes the population's mind within {rounds} rounds?")
        axes.legend()

    study.finish(draw)


if __name__ == "__main__":
    main()
