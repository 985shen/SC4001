"""Test data validation, training updates and reproducible inference."""
import copy
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.common import atomic_text, read_json, setup, write_csv, write_json
from src.data.feature_dataset import FeatureCache, class_weights, make_manifest, validate_manifest
from src.models.classifier import EmotionClassifier
from src.predict import export_predictions, load_checkpoint, predict_embeddings
from src.training import classification_metrics, train_model
from src.verify_runs import validate_run


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.records = []
        generator = torch.Generator().manual_seed(6)
        for session in range(1, 6):
            for label in range(5):
                cls.records.append({"utterance_id": f"Ses{session:02d}F_synthetic_{label:03d}",
                                    "session": session, "label": label,
                                    "audio_embedding": torch.randn(1024, generator=generator),
                                    "text_embedding": torch.randn(768, generator=generator)})
        torch.save(cls.records, cls.root / "features.pt")
        cls.cache = FeatureCache(cls.root / "features.pt")
        cls.manifest = make_manifest(cls.cache)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_session_overlap_and_cache_mismatch_rejected(self):
        altered = copy.deepcopy(self.manifest)
        altered["partitions"]["test"] = copy.deepcopy(altered["partitions"]["validation"])
        with self.assertRaises(ValueError):
            validate_manifest(self.cache, altered)
        altered = copy.deepcopy(self.manifest)
        altered["feature_fingerprint"] = "wrong"
        with self.assertRaises(ValueError):
            validate_manifest(self.cache, altered)

    def test_missing_duplicate_nan_and_pointer_rejected(self):
        bad_sets = [self.records + [self.records[0]]]
        bad = copy.deepcopy(self.records)
        bad[0]["audio_embedding"][0] = float("nan")
        bad_sets.append(bad)
        bad = copy.deepcopy(self.records)
        del bad[0]["label"]
        bad_sets.append(bad)
        for i, records in enumerate(bad_sets):
            path = self.root / f"invalid_{i}.pt"
            torch.save(records, path)
            with self.assertRaises(ValueError):
                FeatureCache(path)
        pointer = self.root / "pointer.pt"
        pointer.write_text("version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "Git LFS"):
            FeatureCache(pointer)

    def test_every_modality_has_gradients_and_unimodal_is_independent(self):
        for kind in ("audio", "text", "fusion"):
            model = EmotionClassifier(kind, dropout=0)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            before = {name: tensor.detach().clone() for name, tensor in model.named_parameters()}
            logits = model(self.cache.audio[:5], self.cache.text[:5])
            self.assertEqual(tuple(logits.shape), (5, 5))
            torch.nn.functional.cross_entropy(logits, self.cache.labels[:5]).backward()
            optimizer.step()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertFalse(torch.equal(before[name], parameter), name)
            model.eval()
            if kind == "audio":
                self.assertTrue(torch.equal(model(self.cache.audio), model(self.cache.audio, self.cache.text * 100)))
            if kind == "text":
                self.assertTrue(torch.equal(model(text=self.cache.text), model(self.cache.audio * 100, self.cache.text)))

    def test_class_weight_formula_and_macro_f1(self):
        labels = torch.tensor([0, 0, 0, 1, 2, 3, 4])
        expected = torch.tensor([7 / 15, 7 / 5, 7 / 5, 7 / 5, 7 / 5])
        self.assertTrue(torch.allclose(class_weights(labels), expected))
        truth, predicted = [0, 0, 1, 2, 3, 4], [0, 1, 1, 2, 2, 4]
        self.assertAlmostEqual(classification_metrics(truth, predicted)["macro_f1"],
                               f1_score(truth, predicted, average="macro"))

    def test_real_training_reload_train_only_statistics_and_export(self):
        config = {"model_type": "fusion", "seed": 7, "batch_size": 5, "max_epochs": 2,
                  "patience": 2, "class_weighted": True}
        first = train_model(self.cache, self.manifest, config, self.root / "first", verbose=False)
        second = train_model(self.cache, self.manifest, config, self.root / "second", verbose=False)
        self.assertTrue(first["checkpoint_reload_exact"])
        self.assertEqual(first["best_validation_macro_f1"], second["best_validation_macro_f1"])
        model, checkpoint = load_checkpoint(self.root / "first/best.pt")
        model2, _ = load_checkpoint(self.root / "second/best.pt")
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, model2.state_dict()[name]))
        train_indices = [self.cache.index[x] for x in self.manifest["partitions"]["train"]["utterance_ids"]]
        self.assertTrue(torch.equal(model.audio_mean, self.cache.audio[train_indices].mean(0)))
        # Held-out values must not affect training statistics.
        altered = copy.deepcopy(self.cache)
        altered.audio[altered.sessions >= 4] = 10000
        normalized = EmotionClassifier("fusion")
        normalized.fit_normalization(altered.audio[train_indices], altered.text[train_indices])
        self.assertTrue(torch.equal(model.audio_mean, normalized.audio_mean))
        prediction = predict_embeddings(model, self.cache.audio[:3], self.cache.text[:3])
        self.assertEqual(tuple(prediction["representations"].shape), (3, 128))
        self.assertTrue(torch.allclose(prediction["probabilities"].sum(1), torch.ones(3)))
        output, vectors = self.root / "validation.csv", self.root / "validation.npz"
        result = export_predictions(self.root / "first/best.pt", self.cache, "validation", output,
                                    representations=vectors, batch_size=2)
        with output.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["utterance_id"] for row in rows],
                         self.manifest["partitions"]["validation"]["utterance_ids"])
        with np.load(vectors, allow_pickle=False) as values:
            self.assertEqual(values["utterance_id"].tolist(), result["ids"])
            self.assertEqual(values["representations"].shape, (5, 128))
        with self.assertRaises(FileExistsError):
            export_predictions(self.root / "first/best.pt", self.cache, "validation", output)


    def test_incomplete_history_and_wrong_summary_rejected(self):
        run = self.root / "consistency"
        train_model(self.cache, self.manifest, {"max_epochs": 3, "patience": 3}, run, verbose=False)
        validate_run(run)
        history_path = run / "history.csv"
        original = history_path.read_text()
        with history_path.open() as handle:
            rows = list(csv.DictReader(handle))
        write_csv(history_path, rows[:-1])
        with self.assertRaisesRegex(ValueError, "history length"):
            validate_run(run)
        history_path.write_text(original)
        summary = read_json(run / "summary.json")
        summary["best_epoch"] = 99
        with self.assertRaisesRegex(ValueError, "best epoch"):
            validate_run(run, summary)

    def test_resume_rejects_incomplete_history(self):
        from src.experiments import run_suite
        suite_path = self.root / "suite.json"
        suite = {"training": {"max_epochs": 2, "patience": 2}, "models": ["audio"],
                 "grid": {"learning_rate": [0.001], "dropout": [0.3], "class_weighted": [False]},
                 "tuning_seed": 42, "reporting_seeds": [42, 123]}
        split_path = self.root / "split.json"
        write_json(suite_path, suite)
        write_json(split_path, self.manifest)
        output = self.root / "suite"
        run_suite(self.root / "features.pt", split_path, suite_path, output)
        run_suite(self.root / "features.pt", split_path, suite_path, output, resume=True)
        history = output / "audio_tune_00_seed42/history.csv"
        with history.open() as handle:
            rows = list(csv.DictReader(handle))
        write_csv(history, rows[:-1])
        with self.assertRaisesRegex(ValueError, "history length"):
            run_suite(self.root / "features.pt", split_path, suite_path, output, resume=True)

    def test_failed_write_preserves_previous_file(self):
        path = self.root / "atomic.csv"
        path.write_text("complete\n")
        with self.assertRaises(RuntimeError):
            with atomic_text(path) as handle:
                handle.write("incomplete")
                raise RuntimeError("Simulated interruption")
        self.assertEqual(path.read_text(), "complete\n")


if __name__ == "__main__":
    unittest.main()
