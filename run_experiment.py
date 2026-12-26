import argparse

import evaluate
import train
from data import ROOT


EXPERIMENTS = {
    "pre_norm": ("model_refined", "0.0003"),
    "post_norm_lr6": ("model", "0.0006"),
    "pre_norm_lr6": ("model_refined", "0.0006"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=EXPERIMENTS)
    name = parser.parse_args().experiment
    module, lr = EXPERIMENTS[name]
    out = ROOT / "runs" / name

    train.main(["--module", module, "--lr", lr, "--out", str(out)])
    evaluate.main(["--module", module, "--checkpoint", str(out / "best.pt"), "--split", "val"])
