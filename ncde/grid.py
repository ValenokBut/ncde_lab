"""Run the Cartesian product of model conditions. Forward other options to train."""

import argparse
from itertools import product

from ncde import train


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python main.py train-grid", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("--modes", default="dense,mixed")
    parser.add_argument("--interps", default="linear,cubic")
    parser.add_argument("--seeds", default="0")
    args, extra = parser.parse_known_args(argv)
    if any(v.split("=")[0] in ("--train-mode", "--seed", "--interp", "--out") for v in extra):
        parser.error("Use --modes, --interps, --seeds and --checkpoint-root for a grid")
    for mode, interp, seed in product(
        args.modes.split(","), args.interps.split(","), args.seeds.split(",")
    ):
        train.main(["--train-mode", mode, "--interp", interp, "--seed", seed, *extra])
