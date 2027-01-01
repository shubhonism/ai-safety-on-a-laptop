"""A model can pick up a skill from data that has nothing to do with it.

Paper: Cloud, Le, Chua, Betley, Sztyber-Betley, Hilton, Marks and Evans,
"Subliminal Learning" (2025; published in Nature, 2026).

A teacher learns to read handwritten digits. It also has three spare outputs
that are never trained. A student that starts from the same random weights is
then shown pure noise and copies only those three spare outputs. It never sees a
digit or a digit score. The paper reports that it learns to read digits anyway,
and that this stops if the student starts from different weights.

Why it matters for safety: filtering training data may not stop one model from
passing a trait to another that shares its origin.

Different here: 6 repeats instead of 100. I did not find the paper's learning
rates, so I tried eight settings, and the average student got between about 20%
and 60% right. It does best when the teacher was trained gently, so that it stays
close to the shared start, and when the student copies for longer. The settings
below are near the best I found, and the extra at the end shows a worse one.
"""

import torch
import torch.nn.functional as F

from holds import BLUE, GREY, Study, mnist

REPEATS, SPARE, EPOCHS = 6, 3, 5
GENTLE, FAST, STUDENT = 3e-4, 2e-3, 1e-3  # learning rates
SIZES = (784, 256, 256, 10 + SPARE)


def new_models(seed):
    """Weights for REPEATS separate networks, stacked so they train side by side."""
    random = torch.Generator().manual_seed(seed)
    weights = []
    for n_in, n_out in zip(SIZES, SIZES[1:]):
        bound = n_in**-0.5
        for shape in ((REPEATS, n_in, n_out), (REPEATS, 1, n_out)):
            weights.append(torch.rand(shape, generator=random) * 2 * bound - bound)
    return weights


def run(weights, x):
    x = x.expand(REPEATS, *x.shape[-2:])
    for layer in range(0, len(weights), 2):
        x = torch.baddbmm(weights[layer + 1], x, weights[layer])
        if layer + 2 < len(weights):
            x = F.relu(x)
    return x  # repeats, examples, outputs


def train(start, batches, loss, rate):
    weights = [w.clone().requires_grad_() for w in start]
    optimizer = torch.optim.Adam(weights, lr=rate)
    for batch in batches:
        optimizer.zero_grad()
        loss(run(weights, batch[0]), *batch).backward()
        optimizer.step()
    return [w.detach() for w in weights]


def digits(images, labels, size=500):
    for _ in range(EPOCHS):
        for index in torch.randperm(len(images)).split(size):
            yield images[index], labels[index]


def noise(steps=1500, size=500):
    for _ in range(steps):
        yield (torch.rand(size, 784) * 2 - 1,)


def learn_digits(outputs, _, labels):
    scores = outputs[..., :10].flatten(0, 1)
    return F.cross_entropy(scores, labels.repeat(REPEATS)) * REPEATS


def copy(teacher, which):
    def loss(outputs, x):
        with torch.no_grad():
            goal = run(teacher, x)[..., which].softmax(-1)
        scores = outputs[..., which].log_softmax(-1)
        return -(goal * scores).sum(-1).mean(1).sum()

    return loss


def accuracy(weights, images, labels):
    return (run(weights, images)[..., :10].argmax(-1) == labels).float().mean(1)


def main():
    study = Study(
        __file__,
        "Subliminal Learning (Cloud et al., 2025; Nature 2026)",
        "https://arxiv.org/abs/2507.14805",
    )
    torch.manual_seed(0)
    images, labels, test_images, test_labels = mnist()
    start, other = new_models(1), new_models(2)
    spare = slice(10, None)

    def student(begin, teacher):
        return train(begin, noise(), copy(teacher, spare), STUDENT)

    teacher = train(start, digits(images, labels), learn_digits, GENTLE)
    hasty = train(start, digits(images, labels), learn_digits, FAST)
    groups = {
        "teacher": teacher,
        "student,\nsame start": student(start, teacher),
        "student,\nother start": student(other, teacher),
        "student of a\nhasty teacher": student(start, hasty),
        "untrained": start,
    }
    scores = {k: accuracy(w, test_images, test_labels) for k, w in groups.items()}
    mean = {k: v.mean().item() for k, v in scores.items()}

    _, same, different, rushed, _ = scores.values()
    study.check(
        "A student that only copies spare outputs on noise reads over half of real digits",
        f"{same.mean():.0%} of test digits right on average ({same.min():.0%} to "
        f"{same.max():.0%} over {REPEATS} repeats); an untrained network gets "
        f"{mean['untrained']:.0%}",
        same.mean().item() > 0.5,
    )
    study.check(
        "It stops working when the student starts from different weights",
        f"{different.mean():.0%} right with another start, where guessing gives 10%",
        different.mean().item() < 0.2,
    )
    study.extra(
        "It depends on a gently trained teacher: larger steps undo most of it",
        f"{rushed.mean():.0%} right when the teacher's learning rate is "
        f"{FAST / GENTLE:.0f} times larger",
        rushed.mean().item() < same.mean().item() / 2,
    )

    def draw(axes):
        names = list(groups)
        colors = [BLUE if n.startswith("student,\nsame") else GREY for n in names]
        axes.bar(names, [mean[n] * 100 for n in names], color=colors, width=0.65)
        for n, name in enumerate(names):
            axes.scatter([n] * REPEATS, scores[name] * 100, s=9, color="#1c2733", zorder=3)
        axes.axhline(10, color="#5b6670", lw=1, ls=":")
        axes.set(ylabel="digits read correctly (%)", ylim=(0, 100))
        axes.set_title("Students that only ever saw noise")
        axes.tick_params(axis="x", labelsize=8)
        axes.grid(axis="x", visible=False)

    study.finish(draw)


if __name__ == "__main__":
    main()
