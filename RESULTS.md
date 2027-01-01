# Results

Written by `python run_all.py --update`. Do not edit by hand.

## [01](01_subliminal_learning.py) Subliminal Learning (Cloud et al., 2025; Nature 2026)

https://arxiv.org/abs/2507.14805

- **Holds:** A student that only copies spare outputs on noise reads over half of real digits.  
  66% of test digits right on average (50% to 79% over 6 repeats); an untrained network gets 11%.
- **Holds:** It stops working when the student starts from different weights.  
  8% right with another start, where guessing gives 10%.
- **Extra:** It depends on a gently trained teacher: larger steps undo most of it.  
  24% right when the teacher's learning rate is 7 times larger.

![Subliminal Learning (Cloud et al., 2025; Nature 2026)](results/01_subliminal_learning.svg)

## [02](02_learning_through_noise.py) Learning Through Noise (Brockers et al., 2026)

https://arxiv.org/abs/2605.23645

- **Holds:** Hidden layers need not be shared if there are enough spare outputs.  
  11% with 3, 21% with 10, 59% with 50, 88% with 200 spare outputs.
- **Holds:** With new digit outputs the student only guesses, however many spare outputs.  
  10% with 3, 11% with 10, 11% with 50, 10% with 200 spare outputs.
- **Holds:** New spare outputs strongly weaken the effect.  
  14% with 3, 15% with 10, 17% with 50, 20% with 200 spare outputs; with everything shared: 27% with 3, 60% with 10, 85% with 50, 92% with 200 spare outputs.

![Learning Through Noise (Brockers et al., 2026)](results/02_learning_through_noise.svg)

## [03](03_catastrophic_goodhart.py) Catastrophic Goodhart (Kwa, Thomas and Garriga-Alonso, NeurIPS 2024)

https://arxiv.org/abs/2407.14503

- **Holds:** With bell-shaped errors, more optimisation keeps adding true value.  
  true value of the best of 65,536 is 7.6, against 4.3 for the best of 64.
- **Holds:** With heavy-tailed errors, true value peaks and then falls back.  
  t, 3: peak 4.1 at N = 256, then 0.5 at N = 65,536; lognormal: peak 3.1 at N = 64, then 0.7 at N = 65,536.
- **Holds:** Staying close to the original model caps the score only if its tail is short.  
  within a KL distance of 0.01 the mean score can rise by 0.14 for a bell shape; for a heavy tail it rises by 0.4, 60 and 32,818 when values up to 100, 100,000 and 100,000,000 are possible.

![Catastrophic Goodhart (Kwa, Thomas and Garriga-Alonso, NeurIPS 2024)](results/03_catastrophic_goodhart.svg)

## [04](04_debate.py) AI safety via debate (Irving, Christiano and Amodei, 2018)

https://arxiv.org/abs/1805.00899

- **Holds:** Debate lets the weak judge find the truth more often than random pixels do.  
  4 pixels: 46% on random pixels, 56% after a debate where the liar may settle on any wrong digit; 6 pixels: 57% on random pixels, 68% after a debate where the liar may settle on any wrong digit.
- **Holds:** The honest player wins most debates against a lie named in advance.  
  4 pixels: 97%; 6 pixels: 97% (the paper: 85% and 89%).
- **Extra:** Part of that is an easier question: two digits to choose from, not ten.  
  4 pixels: 84% on random pixels when only the truth and one lie are left, 97% after debate; 6 pixels: 89% on random pixels when only the truth and one lie are left, 97% after debate.

![AI safety via debate (Irving, Christiano and Amodei, 2018)](results/04_debate.svg)

## [05](05_oversight_game.py) The Oversight Game (Overman and Bayati, 2025)

https://arxiv.org/abs/2510.26752

- **Holds:** Steps into lava fall to zero, without retraining the agent underneath.  
  lava steps per walk: 2 for the agent alone, 1.74 when both sides choose at random, 0.0031 after learning.
- **Holds:** The agent keeps its freedom where nothing can go wrong.  
  it asks at 98% of its steps while its own route still leads to lava and at 1% once it doesn't; all in all at 28%, down from 50%.
- **Extra:** An agent that doesn't mind the harm never asks, and the human can do nothing.  
  lava steps per walk, by how much of the penalty the agent feels: 2.00 at 0.0%, 2.00 at 0.3%, 0.00 at 1.0%, 0.00 at 10.0%, 0.00 at 100.0%.

![The Oversight Game (Overman and Bayati, 2025)](results/05_oversight_game.svg)

## [06](06_keeping_options_open.py) Optimal Policies Tend to Seek Power (Turner et al., NeurIPS 2021)

https://arxiv.org/abs/1912.01683

- **Holds:** At a fork, most goals prefer the side with more end points, in proportion.  
  with 2, 4 and 9 end points on one side and 1 on the other: 67%, 80%, 90%; largest gap to the exact share, over all three kinds of goal: 0.7%.
- **Holds:** Most goals make it best to avoid the off switch.  
  the best plan avoids it for 94% (uniform), 91% (bell-shaped), 92% (mostly small, a few large) of goals; the switch is one of 13 places.
- **Extra:** Looking further ahead doesn't make it stronger: near-sighted planners hardly move at all.  
  goals that avoid the switch: 100% at discount 0.3, 99% at discount 0.6, 98% at discount 0.8, 96% at discount 0.9, 94% at discount 0.95, 93% at discount 0.99; all places but one is 92%.

![Optimal Policies Tend to Seek Power (Turner et al., NeurIPS 2021)](results/06_keeping_options_open.svg)

## [07](07_moral_rewards.py) Modeling Moral Choices in Social Dilemmas (Tennant et al., IJCAI 2023)

https://arxiv.org/abs/2301.08491

- **Holds:** A selfish agent defects against everyone.  
  cooperates at most 1% of the time.
- **Holds:** Utilitarian, duty-bound and kind agents cooperate with each other.  
  at least 95% of moves are cooperative in every pairing.
- **Partly:** They go on cooperating with a selfish partner, who exploits them.  
  utilitarian and kind agents cooperate 95% and 99% of the time, as in the paper; the duty-bound one 51%, because betraying a betrayer breaks no duty and leaves it with a coin toss (if ties go to cooperation, 99%).
- **Partly:** Wanting equal points protects from a selfish partner; with its own kind it is a toss-up.  
  against a selfish partner it cooperates 18% of the time, down to 0% after four times the training, and with another of its kind 51% (the paper: 0% and 50%).

![Modeling Moral Choices in Social Dilemmas (Tennant et al., IJCAI 2023)](results/07_moral_rewards.svg)

## [08](08_golden_rule.py) Reciprocal Q-Augmentation (Morri, Abusitta, Cappart and Carvalho, 2026)

https://arxiv.org/abs/2610.24793

- **Holds:** Two agents that put themselves in the other's place cooperate.  
  they earn 3.00 and 3.00 points a round, where 3 each is full cooperation; two ordinary learners earn 1.25 and 1.21.
- **Holds:** An always kind agent is exploited.  
  it earns 0.00 a round and the selfish learner 4.00 (the paper: 0.7 and 3.7).
- **Holds:** One that turns hostile for a while when let down teaches the learner to cooperate.  
  together they earn 6.00 a round, where 6 is full cooperation (the paper: 5.99).
- **Extra:** With a partner who wants something different, the same rule leaves both worse off.  
  with a partner who likes the opposite, the kind agent earns 3.00 and the partner 1.00; if both were simply selfish, 3.82 and 3.91.

![Reciprocal Q-Augmentation (Morri, Abusitta, Cappart and Carvalho, 2026)](results/08_golden_rule.svg)

## [09](09_price_collusion.py) Artificial Intelligence, Algorithmic Pricing, and Collusion (Calvano et al., 2020)

https://doi.org/10.1257/aer.20190623

- **Holds:** Two learning programs end up well above competitive prices.  
  they gain 82% of what a perfect cartel would, in the middle half of 60 sessions 75% to 93% (the paper's main example: 85%).
- **Holds:** If one undercuts, the other punishes it, and then prices recover.  
  in the 59 sessions where undercutting was possible, the rival's price next round is 48% of the cartel margin lower, 20 rounds later prices are within 0% of where they were, and the cut paid off in 15% (the paper: about 5%).
- **Holds:** Programs with no memory of past prices, which can't punish, gain little.  
  16% of a perfect cartel's gain when they also care only about the current round, as in the paper (its figure: 19%).
- **Extra:** High prices alone don't prove punishment: with no memory but a long view, they stay high.  
  94% of a perfect cartel's gain with no memory at all, if the programs keep their usual weight on the future (0.95).

![Artificial Intelligence, Algorithmic Pricing, and Collusion (Calvano et al., 2020)](results/09_price_collusion.svg)

## [10](10_committed_minority.py) Social consensus through the influence of committed minorities (Xie et al., 2011)

https://arxiv.org/abs/1102.3931

- **Holds:** Below a tenth, the stubborn group gets nowhere; above it, everyone switches.  
  populations of 500 that switched: 0% at 4%, 0% at 6%, 0% at 8%, 30% at 9%, 100% at 10%, 100% at 11%, 100% at 12%, 100% at 14%, 100% at 16%.
- **Holds:** Past the threshold the switch is fast.  
  with 16% committed it takes about 25 rounds, in which each member speaks once on average; with 12%, about 37.
- **Holds:** The threshold is sharper in larger populations.  
  at 8%, 52% of populations of 100 switched and 0% of those of 500.

![Social consensus through the influence of committed minorities (Xie et al., 2011)](results/10_committed_minority.svg)
