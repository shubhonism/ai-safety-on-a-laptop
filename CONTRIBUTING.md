# Adding a paper

Good candidates make a claim that a laptop can test in about two minutes. Results that go against
the paper are as welcome as results that agree with it.

1. Copy the nearest experiment to `NN_short_name.py` and write the text at the top: who wrote the
   paper, what it claims, and what is different here.
2. Write your own code from the paper's description. Don't copy the authors' code.
3. Add one `study.check(...)` for each claim. Decide what would count as "holds" before you look at
   the result. Use `study.extra(...)` for things you tried yourself.
4. If you had to try several settings, say so in the file, with the range you got.
5. Run `python run_all.py NN --update`, then `ruff format .`, `ruff check .` and `pytest tests.py`.

Found a mistake in an experiment? Open an issue with the claim and what you think is wrong. That is
the most useful thing you can send.
