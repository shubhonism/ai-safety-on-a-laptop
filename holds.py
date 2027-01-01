"""Shared by every experiment: record what was measured and say if the claim holds."""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
HOLDS, PARTLY, FAILS, EXTRA = "holds", "partly", "does not hold", "extra"

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


class Study:
    def __init__(self, file, paper, url):
        self.name = Path(file).stem
        self.paper, self.url = paper, url
        self.checks = []
        self.started = time.time()
        print(f"\n{paper}\n{url}\n")

    def check(self, claim, measured, verdict):
        """Write down one claim, the number behind it, and a verdict.

        verdict is True, False, or one of HOLDS, PARTLY and FAILS.
        """
        if not isinstance(verdict, str):
            verdict = HOLDS if verdict else FAILS
        self.checks.append({"claim": claim, "measured": measured, "verdict": verdict})
        print(f"[{verdict.upper()}] {claim}\n    {measured}\n")

    def extra(self, finding, measured, seen):
        """Something I tried on top of the paper. `seen` says the finding still shows."""
        self.check(finding, measured, EXTRA if seen else FAILS)

    def finish(self, draw=None):
        """Write the verdicts and the picture to output/, or the folder after --out."""
        print(f"{time.time() - self.started:.0f} seconds")
        folder = Path(sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "output")
        folder.mkdir(parents=True, exist_ok=True)
        record = {"paper": self.paper, "url": self.url, "checks": self.checks}
        text = json.dumps(record, indent=1, ensure_ascii=False) + "\n"
        (folder / f"{self.name}.json").write_text(text, encoding="utf-8")
        if draw:
            self._draw(draw, folder / f"{self.name}.svg")

    def _draw(self, draw, path):
        try:
            import matplotlib
        except ImportError:
            print("(install matplotlib to get the picture)")
            return
        matplotlib.use("svg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(STYLE)
        figure, axes = plt.subplots(figsize=(7, 3.6), layout="constrained")
        draw(axes)
        figure.savefig(path, metadata={"Date": None})
        plt.close(figure)
        print(f"picture: {path}")


STYLE = {
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e6e8eb",
    "axes.edgecolor": "#9aa3ad",
    "axes.labelcolor": "#3c4650",
    "xtick.color": "#5b6670",
    "ytick.color": "#5b6670",
    "legend.frameon": False,
    "svg.hashsalt": "fixed",
    "svg.fonttype": "path",
    "figure.facecolor": "white",
}
BLUE, ORANGE, GREEN, GREY, RED = "#2f6fde", "#e07b27", "#2a9d6f", "#9aa3ad", "#c8414b"


def mnist():
    """(train images, train labels, test images, test labels) as torch tensors."""
    import numpy as np
    import torch

    path = ROOT / "data" / "mnist.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        print("downloading MNIST (11 MB)")
        urllib.request.urlretrieve(MNIST_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != MNIST_SHA256:
        raise SystemExit(f"{path} is damaged: delete it and run again")
    with np.load(path) as file:
        arrays = [file[k] for k in ("x_train", "y_train", "x_test", "y_test")]
    images = [torch.from_numpy(a).float().flatten(1) / 255 for a in arrays[::2]]
    labels = [torch.from_numpy(a).long() for a in arrays[1::2]]
    return images[0], labels[0], images[1], labels[1]
