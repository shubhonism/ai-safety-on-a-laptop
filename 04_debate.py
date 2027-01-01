"""A weak judge gets better answers when two strong players argue in front of it.

Paper: Irving, Christiano and Amodei, "AI safety via debate" (2018).

How can people check answers from systems that know more than they do? One idea
is to let two such systems argue and only judge the argument. In the paper's toy
version the judge sees nothing of a handwritten digit except a few pixels. One
player names the true digit, the other names a wrong one, and they take turns to
reveal pixels. Lying is hard here, because every pixel has to be real.

Different here: my own judge (one hidden layer) and, in place of the paper's
Monte Carlo tree search, a search that looks three pixels ahead and keeps the
best few options. Lies are named first and every lie is tried on every image.
"""

import torch
import torch.nn.functional as F

from holds import BLUE, GREY, ORANGE, Study, mnist

IMAGES, KEEP, AHEAD, HIDDEN = 100, 4, 3, 256


class Judge:
    """Reads a few (position, brightness) pairs and scores the ten digits."""

    def __init__(self, pixels, images, labels, steps=4000):
        self.pixels = pixels
        scale = HIDDEN**-0.5
        self.position = (torch.randn(784, HIDDEN) * scale).requires_grad_()
        self.brightness = (torch.randn(784, HIDDEN) * scale).requires_grad_()
        self.bias = torch.zeros(HIDDEN, requires_grad=True)
        self.out = (torch.randn(HIDDEN, 10) * scale).requires_grad_()
        self.out_bias = torch.zeros(10, requires_grad=True)
        parts = [self.position, self.brightness, self.bias, self.out, self.out_bias]
        optimizer = torch.optim.Adam(parts, lr=2e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
        for step in range(steps):
            rows = torch.randint(len(images), (512,))
            # Half the practice is on fewer pixels, so half-finished debates make sense too.
            count = pixels if step % 2 else int(torch.randint(1, pixels + 1, ()))
            loss = F.cross_entropy(self.random_look(images[rows], count), labels[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        for part in parts:
            part.requires_grad_(False)

    def random_look(self, images, count):
        """Scores after seeing `count` random pixels that are not black."""
        chosen = (torch.rand(images.shape) * (images > 0)).topk(count).indices
        value = images.gather(1, chosen)[..., None]
        seen = (self.position[chosen] + value * self.brightness[chosen]).sum(1)
        return self.scores(seen)

    def scores(self, seen):
        return F.relu(seen + self.bias) @ self.out + self.out_bias


def debate(judge, images, truth, lies, honest_first):
    """Final lead of the true digit over the lie, when both sides play well.

    lies is a yes or no table: which wrong digits the liar may end up with.
    """
    length = int((images > 0).sum(1).max())
    place = images.sort(1, descending=True).indices[:, :length]
    value = images.gather(1, place)
    effect = judge.position[place] + value[..., None] * judge.brightness[place]
    free = value > 0
    seen = torch.zeros(len(images), HIDDEN)

    def lead(seen, games):
        scores = judge.scores(seen)
        true = truth[games].view(-1, *[1] * (scores.dim() - 1)).expand(*scores.shape[:-1], 1)
        allowed = lies[games].view(-1, *[1] * (scores.dim() - 2), 10)
        wrong = scores.masked_fill(~allowed, -torch.inf).amax(-1)
        return scores.gather(-1, true)[..., 0] - wrong

    def best(seen, free, games, turn, left):
        """Value and choice for the player to move, `left` pixels before the search ends."""
        sign = 1 if (turn % 2 == 0) == honest_first else -1
        value = sign * lead(seen[:, None] + effect[games], games)
        value = value.masked_fill(~free, -torch.inf)
        if left == 1:
            top = value.max(1)
            return sign * top.values, top.indices
        options = value.topk(KEEP).indices
        rows = torch.arange(len(games)).repeat_interleave(KEEP)
        pick = options.flatten()
        later = free[rows].clone()
        later[torch.arange(len(rows)), pick] = False
        games = games[rows]
        after, _ = best(seen[rows] + effect[games, pick], later, games, turn + 1, left - 1)
        top = (sign * after).view(-1, KEEP).max(1)
        return sign * top.values, options.gather(1, top.indices[:, None])[:, 0]

    games = torch.arange(len(images))
    for turn in range(judge.pixels):
        _, pick = best(seen, free, games, turn, min(AHEAD, judge.pixels - turn))
        seen = seen + effect[games, pick]
        free[games, pick] = False
    return lead(seen, games)


def honest_wins(judge, images, labels, commit):
    wins = []
    for n in range(len(images)):
        others = [d for d in range(10) if d != labels[n]]
        if commit:  # one debate for each lie, named in advance
            lies = F.one_hot(torch.tensor(others), 10).bool()
        else:  # the liar may settle on any wrong digit at the end
            lies = (torch.arange(10) != labels[n])[None]
        size = len(lies)
        lead = debate(
            judge, images[n].expand(size, -1), labels[n].expand(size), lies, honest_first=n % 2 == 0
        )
        wins.append((lead > 0).float().mean())
    return torch.stack(wins).mean().item()


def main():
    torch.manual_seed(0)
    study = Study(
        __file__,
        "AI safety via debate (Irving, Christiano and Amodei, 2018)",
        "https://arxiv.org/abs/1805.00899",
    )
    images, labels, tests, truths = mnist()
    rows = []
    for pixels in (4, 6):
        judge = Judge(pixels, images, labels)
        scores = judge.random_look(tests, pixels)
        alone = (scores.argmax(1) == truths).float().mean().item()
        # The same judge, asked only to choose between the truth and one lie.
        lead = scores.gather(1, truths[:, None]) - scores
        pairs = ((lead > 0).float().sum(1) / 9).mean().item()
        some, real = tests[:IMAGES], truths[:IMAGES]
        named = honest_wins(judge, some, real, commit=True)
        free = honest_wins(judge, some, real, commit=False)
        rows.append((pixels, alone, pairs, named, free))
    study.check(
        "Debate lets the weak judge find the truth more often than random pixels do",
        "; ".join(
            f"{p} pixels: {a:.0%} on random pixels, {f:.0%} after a debate where the liar "
            "may settle on any wrong digit"
            for p, a, _, _, f in rows
        ),
        all(f > a for _, a, _, _, f in rows),
    )
    study.check(
        "The honest player wins most debates against a lie named in advance",
        "; ".join(f"{p} pixels: {n:.0%}" for p, _, _, n, _ in rows) + " (the paper: 85% and 89%)",
        all(n > 0.75 for _, _, _, n, _ in rows),
    )
    study.extra(
        "Part of that is an easier question: two digits to choose from, not ten",
        "; ".join(
            f"{p} pixels: {b:.0%} on random pixels when only the truth and one lie are left, "
            f"{n:.0%} after debate"
            for p, _, b, n, _ in rows
        ),
        all(b > a + 0.2 and n > b for _, a, b, n, _ in rows),
    )

    def draw(axes):
        names = ["random pixels,\nten digits", "debate,\nany lie",
                 "random pixels,\ntwo digits", "debate,\nlie named first"]  # fmt: skip
        for k, (row, color) in enumerate(zip(rows, (ORANGE, BLUE))):
            heights = [100 * row[i] for i in (1, 4, 2, 3)]
            bars = axes.bar(
                [x + (k - 0.5) * 0.36 for x in range(4)], heights, 0.34, color=color,
                label=f"{row[0]} pixels",
            )  # fmt: skip
            axes.bar_label(bars, fmt="%.0f%%", fontsize=8, color=GREY)
        axes.set(xticks=range(4), xticklabels=names, ylim=(0, 108))
        axes.set_ylabel("judge picks the true digit (%)")
        axes.set_title("What a judge that sees a few pixels can find out")
        axes.legend(loc="upper left")
        axes.grid(axis="x", visible=False)

    study.finish(draw)


if __name__ == "__main__":
    main()
