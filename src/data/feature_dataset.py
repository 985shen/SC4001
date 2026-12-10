"""Load feature records and validate session partitions."""
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.common import CLASS_NAMES, LABEL_MAP, json_hash, sha256_file


class FeatureCache:
    def __init__(self, path):
        path = Path(path)
        if path.is_dir():
            files = sorted(path.glob("features_*.pt"))
            combined = path / "iemocap_features.pt"
            if files and combined.exists():
                raise ValueError("Both consolidated and chunked features exist; select one explicitly.")
            if not files and combined.exists():
                files = [combined]
        else:
            files = [path]
        if not files:
            raise ValueError(f"No feature files in {path}")
        records, sources = [], []
        for file in files:
            with file.open("rb") as handle:
                if handle.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise ValueError(f"{file} is a Git LFS pointer, not the actual embeddings.")
            # Load plain dictionaries and tensors only.
            chunk = torch.load(file, map_location="cpu", weights_only=True)
            if not isinstance(chunk, list) or not chunk:
                raise ValueError(f"Expected a nonempty list of records in {file}")
            records.extend(chunk)
            sources.append({"name": file.name, "size_bytes": file.stat().st_size,
                            "sha256": sha256_file(file)})
        seen = set()
        for index, record in enumerate(records):
            required = {"utterance_id", "session", "label", "audio_embedding", "text_embedding"}
            if not isinstance(record, dict) or not required.issubset(record):
                raise ValueError(f"Record {index} is missing required fields.")
            uid = record["utterance_id"]
            if not isinstance(uid, str) or uid in seen:
                raise ValueError(f"Invalid or duplicate utterance ID: {uid}")
            seen.add(uid)
            match = re.match(r"^Ses(\d{2})[FM]_", uid)
            if (type(record["session"]) is not int or record["session"] not in range(1, 6)
                    or not match or int(match.group(1)) != record["session"]):
                raise ValueError(f"Session/utterance mismatch: {uid}")
            if type(record["label"]) is not int or record["label"] not in range(5):
                raise ValueError(f"Invalid emotion label: {uid}")
            for name, dim in (("audio", 1024), ("text", 768)):
                tensor = record[f"{name}_embedding"]
                if (not isinstance(tensor, torch.Tensor) or tensor.shape != (dim,)
                        or not tensor.is_floating_point() or not torch.isfinite(tensor).all()
                        or not torch.count_nonzero(tensor)):
                    raise ValueError(f"Invalid {name} embedding: {uid}")
        records.sort(key=lambda row: row["utterance_id"])
        self.ids = [row["utterance_id"] for row in records]
        self.sessions = torch.tensor([row["session"] for row in records], dtype=torch.long)
        self.labels = torch.tensor([row["label"] for row in records], dtype=torch.long)
        self.audio = torch.stack([row["audio_embedding"].float() for row in records])
        self.text = torch.stack([row["text_embedding"].float() for row in records])
        self.sources = sources
        self.fingerprint = json_hash(sources)
        self.index = {uid: i for i, uid in enumerate(self.ids)}

    def audit(self):
        by_session = {}
        for session in sorted(set(self.sessions.tolist())):
            labels = self.labels[self.sessions == session]
            by_session[str(session)] = {
                "count": len(labels),
                "class_counts": dict(zip(CLASS_NAMES, torch.bincount(labels, minlength=5).tolist()))}
        return {"records": len(self.ids), "dimensions": {"audio": 1024, "text": 768},
                "sources": self.sources, "fingerprint": self.fingerprint,
                "class_counts": dict(zip(CLASS_NAMES, torch.bincount(self.labels, minlength=5).tolist())),
                "sessions": by_session, "duplicate_ids": 0, "invalid_embeddings": 0,
                "text_vectors_repeated_beyond_first": len(self.ids) - len(torch.unique(self.text, dim=0)),
                "note": "Structural checks."}


class FeatureDataset(Dataset):
    def __init__(self, cache, ids):
        self.cache = cache
        self.indices = [cache.index[uid] for uid in ids]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        return {"audio": self.cache.audio[i], "text": self.cache.text[i],
                "label": self.cache.labels[i], "utterance_id": self.cache.ids[i],
                "session": self.cache.sessions[i]}


def make_manifest(cache, train=(1, 2, 3), validation=(4,), test=(5,)):
    manifest = {"schema_version": 1, "feature_fingerprint": cache.fingerprint,
                "sources": cache.sources, "label_map": LABEL_MAP, "partitions": {}}
    for name, sessions in (("train", train), ("validation", validation), ("test", test)):
        manifest["partitions"][name] = {
            "sessions": list(sessions),
            "utterance_ids": [uid for uid, session in zip(cache.ids, cache.sessions.tolist()) if session in sessions]}
    validate_manifest(cache, manifest)
    return manifest


def validate_manifest(cache, manifest):
    if manifest.get("schema_version") != 1 or manifest.get("label_map") != LABEL_MAP:
        raise ValueError("Unsupported split schema or label mapping.")
    if manifest.get("feature_fingerprint") != cache.fingerprint:
        raise ValueError("The features differ from the cache used to create this split/checkpoint.")
    parts = manifest["partitions"]
    if set(parts) != {"train", "validation", "test"}:
        raise ValueError("Split must contain train, validation and test.")
    all_ids, all_sessions = [], []
    for name, part in parts.items():
        ids, sessions = part["utterance_ids"], part["sessions"]
        if not ids or not sessions:
            raise ValueError(f"Empty {name} partition.")
        all_ids.extend(ids)
        all_sessions.extend(sessions)
        for uid in ids:
            if uid not in cache.index or int(cache.sessions[cache.index[uid]]) not in sessions:
                raise ValueError(f"Invalid {name} membership: {uid}")
        if set(int(cache.sessions[cache.index[uid]]) for uid in ids) != set(sessions):
            raise ValueError(f"Unexpected sessions in {name}")
    if len(all_sessions) != len(set(all_sessions)):
        raise ValueError("Session leakage between partitions.")
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(cache.ids):
        raise ValueError("Split IDs overlap, omit records, or contain unexpected records.")
    train_labels = cache.labels[[cache.index[x] for x in parts["train"]["utterance_ids"]]]
    if (torch.bincount(train_labels, minlength=5) == 0).any():
        raise ValueError("Every class must occur in the training partition.")


def class_weights(labels):
    counts = torch.bincount(labels, minlength=5).float()
    if (counts == 0).any():
        raise ValueError("Cannot balance a training set with a missing class.")
    return labels.numel() / (5 * counts)
