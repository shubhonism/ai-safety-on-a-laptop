"""Checks on the parts whose right answer is known. Run with: pytest tests.py"""

import importlib
import itertools

import numpy as np
import torch

goodhart = importlib.import_module("03_catastrophic_goodhart")
debate = importlib.import_module("04_debate")
oversight = importlib.import_module("05_oversight_game")
options = importlib.import_module("06_keeping_options_open")
morals = importlib.import_module("07_moral_rewards")
prices = importlib.import_module("09_price_collusion")
minority = importlib.import_module("10_committed_minority")


def test_competition_and_cartel_prices_match_the_known_values():
    assert abs(prices.LOW - 1.473) < 1e-3
    assert abs(prices.HIGH - 1.925) < 1e-3
    assert prices.gain(prices.profit(prices.LOW, prices.LOW)) == 0
    assert prices.gain(prices.profit(prices.HIGH, prices.HIGH)) == 1


def test_best_mean_matches_the_formula_for_a_bell_shape():
    x = np.linspace(-10, 10, 20_001)
    p = np.exp(-(x**2) / 2)
    gained = goodhart.best_mean(x, p / p.sum(), 0.01)
    assert abs(gained - (2 * 0.01) ** 0.5) < 1e-3


def test_debate_search_finds_the_best_line_of_play():
    """With nothing cut off, the search must agree with trying every order of pixels."""
    torch.manual_seed(1)
    images = torch.zeros(1, 784)
    images[0, [3, 70, 200, 511]] = torch.tensor([0.2, 0.9, 0.5, 1.0])
    judge = debate.Judge(3, images.expand(4, -1), torch.tensor([1, 2, 3, 4]), steps=0)
    judge.position *= 20
    judge.brightness *= 20
    lies = torch.nn.functional.one_hot(torch.tensor([7]), 10).bool()

    def lead(order):
        value = images[0, list(order)][:, None]
        seen = (judge.position[list(order)] + value * judge.brightness[list(order)]).sum(0)
        scores = judge.scores(seen)
        return (scores[1] - scores[7]).item()

    def solve(order):
        if len(order) == 3:
            return lead(order)
        later = [solve((*order, p)) for p in (3, 70, 200, 511) if p not in order]
        return max(later) if len(order) % 2 == 0 else min(later)

    found = debate.debate(judge, images, torch.tensor([1]), lies, honest_first=True)
    assert abs(found.item() - solve(())) < 1e-4
    leads = {round(lead(o), 4) for o in itertools.combinations((3, 70, 200, 511), 3)}
    assert len(leads) == 4  # the choice of pixels matters in this test


def test_oversight_walks_add_up_and_stay_out_of_lava_when_always_safe():
    world = oversight.build()
    agent, safe, lava, *_ = world
    for table in (agent, safe):
        assert torch.allclose(table.sum(1), torch.ones_like(lava))
    assert (safe @ lava).max() == 0
    always = torch.ones_like(lava)
    assert oversight.outcome(always, always, world)[0] == 0
    assert oversight.outcome(always, 0 * always, world)[0] == 2  # asking alone changes nothing


def test_goals_at_an_even_fork_are_split_evenly():
    random = np.random.default_rng(0)
    share = options.fork(random, options.DRAWS["uniform"], 3, 3)
    assert abs(share - 0.5) < 0.02


def test_moral_rewards():
    def reward(rule, me, them, before):
        mine, theirs = morals.MINE[me, them], morals.MINE[them, me]
        return float(rule(np.array(me), np.array(them), mine, theirs, np.array(before)))

    c, d = morals.C, morals.D
    assert reward(morals.selfish, d, c, c) == 4
    assert reward(morals.utilitarian, d, c, c) == 5
    assert reward(morals.deontological, d, c, c) == -5
    assert reward(morals.deontological, d, c, d) == 0
    assert reward(morals.equality, d, d, c) == 1
    assert abs(reward(morals.equality, d, c, c) - 0.4) < 1e-12
    assert reward(morals.kindness, c, d, d) == 5


def test_a_population_with_no_committed_members_keeps_its_word():
    random = np.random.default_rng(0)
    times = minority.simulate(60, [0.0, 0.5], 60, random)
    assert np.isinf(times[0]).all()
    assert np.isfinite(times[1]).all()
