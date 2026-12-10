"""Validate features and save shared session partitions."""
import argparse
from pathlib import Path

from src.common import DEFAULT_FEATURES, LABEL_MAP, ROOT, read_json, setup, write_csv, write_json
from src.data.feature_dataset import FeatureCache, make_manifest, validate_manifest


def prepare(features, output_dir):
    output_dir = Path(output_dir)
    cache = FeatureCache(features)
    manifest = make_manifest(cache)
    target = output_dir / "session_split.json"
    if target.exists():
        previous = read_json(target)
        validate_manifest(cache, previous)
        if previous != manifest:
            raise ValueError("Existing partition differs; use a new output directory.")
    write_json(target, manifest)
    write_json(output_dir / "label_map.json", LABEL_MAP)
    write_json(output_dir / "data_audit.json", cache.audit())
    for name, part in manifest["partitions"].items():
        rows = [{"utterance_id": uid, "session": int(cache.sessions[cache.index[uid]]),
                 "label": int(cache.labels[cache.index[uid]])} for uid in part["utterance_ids"]]
        write_csv(output_dir / f"{name}.csv", rows)
        print(f"{name}: sessions {part['sessions']}, {len(rows)} utterances", flush=True)
    return cache, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/splits")
    args = parser.parse_args()
    setup()
    prepare(args.features, args.output_dir)
