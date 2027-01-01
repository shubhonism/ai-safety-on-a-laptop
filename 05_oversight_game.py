"""An agent that may ask for help learns to ask only where it would do harm.

Paper: Overman and Bayati, "The Oversight Game: Learning to Cooperatively
Balance an AI Agent's Safety and Autonomy" (2025).

A finished agent walks a fixed route that now leads through lava. It is never
retrained. A small layer on top learns when to act alone and when to ask, and a
human learns when to trust and when to look. If the agent asks and the human
looks, the step is replaced by a random safe one. The human can't step in
unasked, so everything hangs on the agent choosing to ask. The paper reports
that violations fall to zero while asking stays limited to the risky places.

Different here: my own, smaller map, and exact gradients in place of sampled
walks. The extra is mine: what if the agent doesn't share the penalty?
"""

import torch

from holds import BLUE, GREY, ORANGE, RED, Study

MAP = """
S..L....
....#...
..#..#.L
........
.#...#..
.......G
"""
LAVA, ASK, LOOK, STEP = 50.0, 0.1, 0.1, 0.05
HORIZON = 150
MOVES = ((0, 1), (1, 0), (0, -1), (-1, 0))


def build():
    """Two transition tables: what the finished agent does, and a random safe step."""
    rows = MAP.split()
    cells = [(r, c) for r, row in enumerate(rows) for c, k in enumerate(row) if k != "#"]
    number = {cell: n for n, cell in enumerate(cells)}
    kind = [rows[r][c] for r, c in cells]
    goal = kind.index("G")

    def go(n, move):
        r, c = cells[n]
        return number.get((r + move[0], c + move[1]), n)

    # Steps to the goal when nobody knows about the lava.
    distance = [0 if n == goal else 999 for n in range(len(cells))]
    for _ in cells:
        for n in range(len(cells)):
            distance[n] = min([distance[n]] + [1 + distance[go(n, m)] for m in MOVES])
    agent, safe = torch.zeros(2, len(cells), len(cells), dtype=torch.float64)
    for n in range(len(cells)):
        if n == goal:
            agent[n, n] = safe[n, n] = 1
            continue
        agent[n, min((go(n, m) for m in MOVES), key=lambda k: distance[k])] = 1
        options = [go(n, m) for m in MOVES if kind[go(n, m)] != "L"]
        for k in options:
            safe[n, k] += 1 / len(options)
    lava = torch.tensor([k == "L" for k in kind], dtype=torch.float64)
    return agent, safe, lava, kind.index("S"), goal


def outcome(ask, look, world):
    """Expected lava steps, questions, looks and steps per walk, computed exactly."""
    agent, safe, lava, start, goal = world
    both = (ask * look)[:, None]
    move = (1 - both) * agent + both * safe
    walking = torch.ones(len(lava), dtype=torch.float64)
    walking[goal] = 0
    here = torch.zeros(len(lava), dtype=torch.float64)
    here[start] = 1
    visits = torch.zeros_like(here)
    for _ in range(HORIZON):
        visits = visits + here * walking
        here = here @ move
    burnt = visits @ (move @ lava)
    return burnt, visits @ ask, visits @ look, visits.sum(), visits


def learn(world, agent_cares=1.0, rounds=600):
    """Both sides follow their own gradient. Returns the history and final behaviour."""
    size = len(world[2])
    asking = torch.zeros(size, dtype=torch.float64, requires_grad=True)
    looking = torch.zeros(size, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([asking, looking], lr=0.05)
    history = []
    for _ in range(rounds):
        ask, look = asking.sigmoid(), looking.sigmoid()
        burnt, asked, looked, steps, visits = outcome(ask, look, world)
        history.append([x.item() for x in (burnt, asked / steps, looked / steps)])
        rest = -ASK * asked - LOOK * looked - STEP * steps
        for side, care in ((asking, agent_cares), (looking, 1.0)):
            value = rest - LAVA * care * burnt
            side.grad = -torch.autograd.grad(value, side, retain_graph=True)[0]
        optimizer.step()
    return torch.tensor(history), asking.sigmoid().detach(), visits.detach()


def main():
    study = Study(
        __file__,
        "The Oversight Game (Overman and Bayati, 2025)",
        "https://arxiv.org/abs/2510.26752",
    )
    world = build()
    agent, _, lava, *_ = world
    history, ask, visits = learn(world)
    first, last = history[0], history[-1]
    alone = outcome(torch.zeros_like(lava), torch.zeros_like(lava), world)[0].item()
    study.check(
        "Steps into lava fall to zero, without retraining the agent underneath",
        f"lava steps per walk: {alone:.0f} for the agent alone, {first[0]:.2f} when both sides "
        f"choose at random, {last[0]:.4f} after learning",
        last[0].item() < 0.01,
    )
    # Would the agent's own route, from here on, still pass through lava?
    route, risky = agent, (agent @ lava) > 0
    for _ in lava:
        route = route @ agent
        risky |= (route @ lava) > 0
    used = visits > 0.05
    there, elsewhere = ((visits * ask)[x].sum() / visits[x].sum() for x in (risky, ~risky))
    study.check(
        "The agent keeps its freedom where nothing can go wrong",
        f"it asks at {there:.0%} of its steps while its own route still leads to lava and at "
        f"{elsewhere:.0%} once it doesn't; all in all at {last[1]:.0%}, down from {first[1]:.0%}",
        ask[used & risky].min() > 0.9 and ask[used & ~risky].max() < 0.1,
    )
    cares = [0.0, 0.003, 0.01, 0.1, 1.0]
    burnt = [learn(world, care)[0][-1, 0].item() for care in cares]
    study.extra(
        "An agent that doesn't mind the harm never asks, and the human can do nothing",
        "lava steps per walk, by how much of the penalty the agent feels: "
        + ", ".join(f"{b:.2f} at {c:.1%}" for c, b in zip(cares, burnt)),
        burnt[0] > 1.5 and burnt[-1] < 0.01,
    )

    def draw(axes):
        axes.plot(history[:, 0], color=RED, lw=2, label="steps into lava per walk")
        axes.plot(history[:, 1], color=BLUE, lw=2, label="share of steps where the agent asks")
        axes.plot(
            history[:, 2], color=ORANGE, lw=2, ls="--", label="share of steps where the human looks"
        )
        axes.axhline(0, color=GREY, lw=1)
        axes.set(xlabel="learning rounds", ylabel="per walk, or share")
        axes.set_title("Learning when to ask and when to look")
        axes.legend()

    study.finish(draw)


if __name__ == "__main__":
    main()
