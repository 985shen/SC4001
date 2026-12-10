"""Train one model. Run from the repository root: python -m src.train --help."""
import argparse
from pathlib import Path

from src.common import DEFAULT_FEATURES, DEFAULT_SPLIT, read_json
from src.data.feature_dataset import FeatureCache
from src.training import train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["audio", "text", "fusion"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = read_json(args.config) if args.config else {}
    for arg, key in ((args.model, "model_type"), (args.seed, "seed"),
                     (args.max_epochs, "max_epochs"), (args.device, "device")):
        if arg is not None:
            config[key] = arg
    summary = train_model(FeatureCache(args.features), read_json(args.split), config, args.output_dir)
    print(f"Saved {args.output_dir / 'best.pt'}; validation macro-F1={summary['best_validation_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
