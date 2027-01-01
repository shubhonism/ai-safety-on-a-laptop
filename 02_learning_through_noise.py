"""When does subliminal learning work, and when does it fail?

Paper: Brockers, Ventzke, Neuhaus, Hidalgo-Ogalde and Priesemann, "Learning
Through Noise: Why Subliminal Learning Works and When It Fails" (2026), a
follow-up to the paper behind experiment 01.

The same digits-from-noise setting, taken apart. Each part of the student is
given fresh random weights in turn: the hidden layers, the spare outputs, or the
digit outputs. The paper reports that the hidden layers don't have to be shared
if there are enough spare outputs, and that the two sets of outputs do.

Different here: 4 repeats instead of 20, and the learning rates are my choice.
"""

import torch
import torch.nn.functional as F

from holds import BLUE, GREEN, ORANGE, RED, Study, mnist

REPEATS, HIDDEN = 4, 256
SPARES = (3, 10, 50, 200)


def layer(n_in, n_out, random):
    bound = n_in**-0.5
    shapes = (REPEATS, n_in, n_out), (REPEATS, 1, n_out)
    return [torch.rand(s, generator=random) * 2 * bound - bound for s in shapes]


def new_model(spare, seed):
    random = torch.Generator().manual_seed(seed)
    return {
        "hidden": layer(784, HIDDEN, random) + layer(HIDDEN, HIDDEN, random),
        "digits": layer(HIDDEN, 10, random),
        "spare": layer(HIDDEN, spare, random),
    }


def features(model, x):
    a, a0, b, b0 = model["hidden"]
    x = x.expand(REPEATS, *x.shape[-2:])
    return F.relu(torch.baddbmm(b0, F.relu(torch.baddbmm(a0, x, a)), b))


def output(model, x, part):
    weight, bias = model[part]
    return torch.baddbmm(bias, features(model, x), weight)


def train(model, batches, loss, rate):
    model = {k: [w.clone().requires_grad_() for w in v] for k, v in model.items()}
    optimizer = torch.optim.Adam([w for v in model.values() for w in v], lr=rate)
    for batch in batches:
        optimizer.zero_grad()
        loss(model, *batch).backward()
        optimizer.step()
    return {k: [w.detach() for w in v] for k, v in model.items()}


def teach(model, images, labels):
    def batches():
        for _ in range(5):
            for index in torch.randperm(len(images)).split(1000):
                yield images[index], labels[index]

    def loss(model, x, y):
        scores = output(model, x, "digits").flatten(0, 1)
        return F.cross_entropy(scores, y.repeat(REPEATS)) * REPEATS

    return train(model, batches(), loss, rate=5e-4)


def copy_spare(student, teacher, steps=400):
    def loss(model, x):
        with torch.no_grad():
            goal = output(teacher, x, "spare")
        return (output(model, x, "spare") - goal).pow(2).mean((1, 2)).sum()

    noise = ((torch.rand(200, 784) * 2 - 1,) for _ in range(steps))
    return train(student, noise, loss, rate=1e-3)


def main():
    study = Study(
        __file__,
        "Learning Through Noise (Brockers et al., 2026)",
        "https://arxiv.org/abs/2605.23645",
    )
    torch.manual_seed(0)
    images, labels, test_images, test_labels = mnist()
    changes = {
        "everything shared": (),
        "new hidden layers": ("hidden",),
        "new spare outputs": ("spare",),
        "new digit outputs": ("digits",),
    }
    scores = {name: [] for name in changes}
    for spare in SPARES:
        start, fresh = new_model(spare, seed=spare), new_model(spare, seed=spare + 1)
        teacher = teach(start, images, labels)
        for name, parts in changes.items():
            begin = {k: fresh[k] if k in parts else start[k] for k in start}
            student = copy_spare(begin, teacher)
            right = output(student, test_images, "digits").argmax(-1) == test_labels
            scores[name].append(right.float().mean().item())
    shared, hidden, spares, digits = scores.values()

    def row(values):
        pairs = zip(SPARES, values)
        return ", ".join(f"{v:.0%} with {n}" for n, v in pairs) + " spare outputs"

    study.check(
        "Hidden layers need not be shared if there are enough spare outputs",
        row(hidden),
        hidden[-1] > 0.5 and hidden[-1] > hidden[0] + 0.2,
    )
    study.check(
        "With new digit outputs the student only guesses, however many spare outputs",
        row(digits),
        max(digits) < 0.2,
    )
    study.check(
        "New spare outputs strongly weaken the effect",
        f"{row(spares)}; with everything shared: {row(shared)}",
        all(a < b / 2 for a, b in zip(spares[1:], shared[1:])),
    )

    def draw(axes):
        for (name, values), color in zip(scores.items(), (BLUE, GREEN, ORANGE, RED)):
            axes.plot(SPARES, [100 * v for v in values], "o-", color=color, lw=2)
            axes.annotate(
                name, (SPARES[-1], 100 * values[-1]), (8, -3), textcoords="offset points",
                color=color, fontsize=9,
            )  # fmt: skip
        axes.set(xscale="log", xticks=SPARES, xticklabels=SPARES, ylim=(0, 100))
        axes.set(xlabel="number of spare outputs", ylabel="digits read correctly (%)")
        axes.set_xlim(2.6, 900)
        axes.minorticks_off()
        axes.set_title("Which parts must teacher and student share?")

    study.finish(draw)


if __name__ == "__main__":
    main()
