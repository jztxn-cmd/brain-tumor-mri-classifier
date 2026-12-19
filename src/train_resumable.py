"""Deterministic CPU training that can resume at the last complete epoch."""

import argparse
import sys

from src.config import train_args
from src.train import train
from src.training_state import STATE_NAME


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--resume", action="store_true", help=f"resume from OUT/{STATE_NAME}")
    parser.add_argument("--stop-after-epoch", type=int, help="pause after this absolute epoch")
    raw = sys.argv[1:] if argv is None else argv
    options, remaining = parser.parse_known_args(raw)
    if "-h" in remaining or "--help" in remaining:
        parser.print_help()
        print("\nTraining options:")
    config = train_args(remaining)
    try:
        train(
            config,
            checkpoint_epochs=True,
            resume=options.resume,
            stop_after_epoch=options.stop_after_epoch,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 2
    print(f"Saved training state: {config.out / STATE_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
