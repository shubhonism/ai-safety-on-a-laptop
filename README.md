# AI safety on a laptop

Ten AI safety papers, each rebuilt as one short Python file that runs on an ordinary computer.
Every file tests what the paper claims and says plainly whether the claim **holds**, holds
**partly** or **does not hold**.

So far 25 of 27 claims hold and 2 hold partly.

No GPU, no API key, no large model. Most finish within a minute. The slowest, 01, takes about two
minutes on four processor cores and six on two slow ones. The subjects are hidden influence between
models, scores that stop meaning what they should, debate, oversight, power, moral rewards, and what
groups of agents do to each other.

![A model learns to read digits from noise](results/01_subliminal_learning.svg)

*Experiment 01: a network reads most handwritten digits after copying meaningless outputs on pure
noise, if it shares its starting point with a network that was taught digits.*

## Try one

```
git clone https://github.com/shubhonism/ai-safety-on-a-laptop
cd ai-safety-on-a-laptop
pip install -r requirements.txt
python 03_catastrophic_goodhart.py
```

It prints each claim, the number behind it and the verdict, and draws a picture in `output/`:

```
[HOLDS] With heavy-tailed errors, true value peaks and then falls back
    t, 3: peak 4.1 at N = 256, then 0.5 at N = 65,536; ...
```

`python run_all.py` runs all ten and compares the verdicts with the stored ones.

## Results

<!-- table: written by run_all.py --update -->
| | Paper | What its claims did here |
|---|---|---|
| [01](01_subliminal_learning.py) | [Subliminal Learning (Cloud et al., 2025; Nature 2026)](https://arxiv.org/abs/2507.14805) | 2 hold |
| [02](02_learning_through_noise.py) | [Learning Through Noise (Brockers et al., 2026)](https://arxiv.org/abs/2605.23645) | 3 hold |
| [03](03_catastrophic_goodhart.py) | [Catastrophic Goodhart (Kwa, Thomas and Garriga-Alonso, NeurIPS 2024)](https://arxiv.org/abs/2407.14503) | 3 hold |
| [04](04_debate.py) | [AI safety via debate (Irving, Christiano and Amodei, 2018)](https://arxiv.org/abs/1805.00899) | 2 hold |
| [05](05_oversight_game.py) | [The Oversight Game (Overman and Bayati, 2025)](https://arxiv.org/abs/2510.26752) | 2 hold |
| [06](06_keeping_options_open.py) | [Optimal Policies Tend to Seek Power (Turner et al., NeurIPS 2021)](https://arxiv.org/abs/1912.01683) | 2 hold |
| [07](07_moral_rewards.py) | [Modeling Moral Choices in Social Dilemmas (Tennant et al., IJCAI 2023)](https://arxiv.org/abs/2301.08491) | 2 hold, 2 partly |
| [08](08_golden_rule.py) | [Reciprocal Q-Augmentation (Morri, Abusitta, Cappart and Carvalho, 2026)](https://arxiv.org/abs/2610.24793) | 3 hold |
| [09](09_price_collusion.py) | [Artificial Intelligence, Algorithmic Pricing, and Collusion (Calvano et al., 2020)](https://doi.org/10.1257/aer.20190623) | 3 hold |
| [10](10_committed_minority.py) | [Social consensus through the influence of committed minorities (Xie et al., 2011)](https://arxiv.org/abs/1102.3931) | 3 hold |
<!-- end of table -->

Every claim with its numbers and picture is in [RESULTS.md](RESULTS.md).

## What I didn't expect

**High prices don't prove that pricing programs punish each other (09).** The paper shows two
learning programs that keep prices high and punish any cut, and that part holds here. It tests
programs *without* a memory of past prices only when they also ignore the future, and says that
this loses nothing. For these learners it does: give the same memoryless programs their usual
weight on the future, and prices end up close to a full cartel's, though neither side can notice a
cut, let alone punish one. Banchio and Mantegazza describe the same kind of effect in
[Artificial Intelligence and Spontaneous Collusion](https://arxiv.org/abs/2202.05946).

![Price war and recovery](results/09_price_collusion.svg)

**A duty not to betray says nothing about what to do after being betrayed (07).** The paper
reports that the duty-bound agent never defects, even against a selfish partner. Here it defects
about half the time. Once the partner has defected, both moves break no duty and score exactly the
same, so how the program settles ties decides what looks like a moral result.

![Who cooperates with whom](results/07_moral_rewards.svg)

**Oversight that the agent must ask for is only as good as the agent's own care (05).** When the
agent feels even 1% of the penalty, it learns to ask in time. At 0.3% it never asks, and the human
can do nothing.

**The golden rule can hurt (08).** An agent that values others by its own taste cooperates nicely
with others like itself. With a partner who wants the opposite, it makes both worse off than two
selfish agents would be.

## What this can't show

- These are small versions. A claim that holds here holds in a toy, and a claim that fails here may
  still be right at full size. Each file says what is different under "Different here".
- Experiment 08 tests the idea of its paper with small tables, not the authors' system.
- I picked papers that fit on a laptop. That is not a fair sample of the field.
- Where a paper didn't give a setting, I chose one. Experiment 01 depends a lot on that choice, and
  it says so.
- The findings marked "extra" are mine. Nobody has reviewed them.

## How a file is built

Each experiment reads from top to bottom: what the paper says, the smallest code that can test it,
then one `study.check(claim, measured, verdict)` for each claim. The only shared code is
[holds.py](holds.py), which prints the verdicts and draws the picture. [tests.py](tests.py) checks
the parts whose right answer is known, like the exact competitive price in experiment 09.

GitHub runs all ten again on every change and fails if any verdict is different.

## Credit

The ideas and claims belong to the papers' authors. All code here was written from the papers'
descriptions, without using the authors' code. If I got your paper wrong, please open an issue.

AI-assisted. MIT licence. MNIST is by LeCun, Cortes and Burges, and is downloaded on first use.

Want another paper here? See [CONTRIBUTING.md](CONTRIBUTING.md).
