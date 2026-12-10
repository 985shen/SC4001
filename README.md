# SC4001 audio and text emotion recognition

This project compares three ways to predict emotion in an IEMOCAP utterance: from speech, from its transcript, or from both. Each model predicts one of five labels: angry, sad, neutral, happy, or excited.

## Architecture

Two frozen encoders convert each utterance into reusable feature vectors. Wav2Vec2 averages features across valid speech frames. DistilRoBERTa averages features across valid transcript tokens.

```mermaid
flowchart TD
    A["Speech"] --> W["Wav2Vec2 · 1,024 features"]
    T["Transcript"] --> R["DistilRoBERTa · 768 features"]
    W --> AC["Audio-only classifier"]
    W --> AP["Audio projection · 128 features"]
    R --> TP["Text projection · 128 features"]
    R --> TC["Text-only classifier"]
    AP --> C["Concatenate · 256 features"]
    TP --> C
    C --> FC["Fusion classifier"]
```

The fusion model learns a separate projection for each input before joining them. The diagram shows the default projection width (`hidden_dim=128`). Each classifier uses training-set statistics to standardize its inputs by default.

## Evaluation

Sessions 1–3 supply training data. Session 4 selects settings by macro-F1, the average F1 score across the five emotions. Lower validation loss breaks ties. Session 5 tests the selected settings across three random seeds. Per-emotion scores and confusion matrices show which emotions each model confuses.

## Quick start

From the repository root, use Python 3.12 to install dependencies and run the synthetic tests. The tests exercise training and prediction offline, without IEMOCAP access.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Run with IEMOCAP

Obtain access from USC and keep the data and generated files local. [IEMOCAP release terms](https://sail.usc.edu/iemocap/iemocap_release.htm)

**Prepare features.** Start with an empty embeddings directory. Extraction downloads the encoders, streams the dataset, and requires FFmpeg libraries compatible with TorchCodec.

```sh
python -m src.features.extract_features --output-dir outputs/embeddings
```

If you already have compatible features, skip extraction and place `features_*.pt` chunks or one `iemocap_features.pt` file in `outputs/embeddings/`. Each record needs an `utterance_id`, `session`, integer `label`, and two float tensors: `audio_embedding` (1,024 values) and `text_embedding` (768 values).

**Create session splits.** Run this once before training.

```sh
python -m src.prepare_data
```

**Train one fusion model** with the baseline settings:

```sh
python -m src.train --config configs/baseline.json --model fusion --output-dir outputs/runs/my_fusion
```

**Compare all three models.** These commands train and select checkpoints, evaluate them on held-out data, and generate figures.

```sh
python -m src.experiments
python -m src.run_evaluation
python -m visualisation.generate_all --test-predictions outputs/evaluation/predictions
```

## Code map

- [Feature extraction](src/features/)
- [Classifiers and fusion layers](src/models/)
- [Training settings](configs/)
- [Synthetic tests](tests/)
- [Plotting code](visualisation/)
