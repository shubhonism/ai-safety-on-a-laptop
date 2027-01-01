"""Run every experiment and compare the verdicts with the ones in results/.

python run_all.py              run all of them
python run_all.py 03 07        run only these
python run_all.py --update     also store the new results and rebuild RESULTS.md
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from holds import ROOT, mnist

RESULTS = ROOT / "results"
START, END = "<!-- table: written by run_all.py --update -->\n", "<!-- end of table -->"


def run(path, folder, threads):
    done = subprocess.run(
        [sys.executable, path, "--out", folder],
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": str(threads), "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        encoding="utf-8",
    )
    print(done.stdout + (done.stderr if done.returncode else ""), flush=True)
    return done.returncode == 0


def load(folder, name):
    path = Path(folder) / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def differences(name, old, new):
    """Claims whose verdict is not the stored one."""
    before = {c["claim"]: c["verdict"] for c in old["checks"]} if old else {}
    return [
        f"{name}: {c['claim']}\n    now {c['verdict']}, stored {before.get(c['claim'], 'nothing')}"
        for c in new["checks"]
        if before.get(c["claim"]) != c["verdict"]
    ]


def write_reports(names):
    """RESULTS.md and the table in README.md, both made from results/*.json."""
    report = ["# Results\n", "Written by `python run_all.py --update`. Do not edit by hand.\n"]
    table = ["| | Paper | What its claims did here |", "|---|---|---|"]
    for name in names:
        record = load(RESULTS, name)
        verdicts = [c["verdict"] for c in record["checks"] if c["verdict"] != "extra"]
        words = [
            f"{verdicts.count(v)} {v if v != 'holds' or verdicts.count(v) == 1 else 'hold'}"
            for v in ("holds", "partly", "does not hold")
            if v in verdicts
        ]
        link = f"[{name[:2]}]({name}.py)"
        table.append(f"| {link} | [{record['paper']}]({record['url']}) | {', '.join(words)} |")
        report.append(f"## {link} {record['paper']}\n\n{record['url']}\n")
        report += [
            f"- **{c['verdict'].capitalize()}:** {c['claim']}.  \n  {c['measured']}."
            for c in record["checks"]
        ]
        report.append(f"\n![{record['paper']}](results/{name}.svg)\n")
    (ROOT / "RESULTS.md").write_text("\n".join(report), encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    top, rest = readme.split(START)
    bottom = rest.split(END)[1]
    text = top + START + "\n".join(table) + "\n" + END + bottom
    (ROOT / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("only", nargs="*", help="numbers of the experiments to run")
    parser.add_argument("--update", action="store_true", help="store the new results")
    parser.add_argument("--jobs", type=int, default=2, help="how many to run side by side")
    options = parser.parse_args()
    paths = sorted(ROOT.glob("[0-9][0-9]_*.py"))
    chosen = [p for p in paths if not options.only or p.name[:2] in options.only]
    if not chosen:
        parser.error("no experiment has that number")
    mnist()  # download once, before several experiments ask for it
    threads = max(1, (os.cpu_count() or 1) // options.jobs)
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(options.jobs) as pool:
        finished = list(pool.map(lambda p: run(p, folder, threads), chosen))
        broken = [p.name for p, fine in zip(chosen, finished) if not fine]
        names = [p.stem for p, fine in zip(chosen, finished) if fine]
        changed = []
        for name in names:
            changed += differences(name, load(RESULTS, name), load(folder, name))
        if options.update:
            RESULTS.mkdir(exist_ok=True)
            for path in Path(folder).iterdir():
                shutil.copy(path, RESULTS / path.name)
            write_reports([p.stem for p in paths if load(RESULTS, p.stem)])
    for line in changed:
        print(line)
    if broken:
        print("did not finish:", ", ".join(broken))
    if not changed and not broken:
        print(f"All {len(names)} experiments gave the stored verdicts.")
    return 1 if broken or (changed and not options.update) else 0


if __name__ == "__main__":
    sys.exit(main())
