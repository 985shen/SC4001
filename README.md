# SC4001 audio and text emotion recognition

How much can a classifier learn about emotion from the sound of an utterance, the words spoken, or both together? This project compares three classifiers on IEMOCAP. Each predicts one of five labels for the same utterance: **angry, sad, neutral, happy, or excited**. You can try the training and evaluation code with synthetic data, then run the full comparison with authorized data.

## Model architecture

Two frozen encoders turn each recording and its transcript into fixed-length vectors. The speech encoder averages the valid audio frames, and the text encoder averages the valid tokens. Caching these vectors lets all three classifiers train on the same features across repeated runs.

```mermaid
flowchart TD
    A["Speech audio"] --> W["Frozen Wav2Vec2"]
    T["Transcript"] --> R["Frozen DistilRoBERTa"]
    W --> AE["Pooled audio vector · 1,024 features"]
    R --> TE["Pooled text vector · 768 features"]
    AE --> AC["Audio-only classifier"]
    AE --> AP["Audio projection · 128 features"]
    TE --> TP["Text projection · 128 features"]
    TE --> TC["Text-only classifier"]
    AP --> C["Concatenate · 256 features"]
    TP --> C
    C --> FC["Fusion classifier"]
```

Each classifier makes its own five-way prediction. In the fusion model, a learned linear layer and ReLU project each input before concatenation. The combined vector passes through a hidden layer, dropout, and a five-class output layer. The diagram shows the default projection width of 128, configurable through `hidden_dim`. By default, each model standardizes its inputs using statistics from the training split.

## How the comparison works

| IEMOCAP sessions | Role |
| --- | --- |
| 1–3 | Train the audio-only, text-only, and fusion classifiers. |
| 4 | Select each model’s settings by validation macro-F1, breaking ties with lower validation loss. |
| 5 | Evaluate the selected settings on held-out utterances across three seeds. |

Macro-F1 gives each emotion equal weight by averaging the five class-specific F1 scores. The evaluation also produces per-emotion scores, confusion matrices, and paired predictions so you can see where adding audio changes the text model’s answer.

## Quick start with synthetic data

From the repository root, create a Python 3.12 environment and run the test suite. The tests generate temporary embeddings, train models, reload checkpoints, and evaluate predictions. They run offline after installation.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` for the activation step.

## Run with authorized IEMOCAP data

Obtain access through USC and keep the dataset and generated artifacts local. [IEMOCAP release terms](https://sail.usc.edu/iemocap/iemocap_release.htm)

1. **Create or supply embeddings.** The extractor streams the configured Hugging Face dataset and downloads both pretrained encoders. It needs network access, authorized dataset access, and FFmpeg libraries compatible with TorchCodec. Start with an empty output directory.

   ```sh
   python -m src.features.extract_features --output-dir outputs/embeddings
   ```

   If you already have compatible embeddings, place numbered `features_*.pt` chunks or one `iemocap_features.pt` file in `outputs/embeddings/` and continue at step 2. Each file holds a list of records with `utterance_id`, `session`, integer `label`, and floating-point tensors `audio_embedding` (1,024 features) and `text_embedding` (768 features).

2. **Prepare the splits.** This validates the embeddings and writes the session partitions under `outputs/splits/`.

   ```sh
   python -m src.prepare_data
   ```

3. **Train a model or run the full comparison.** For one fusion training run:

   ```sh
   python -m src.train --config configs/baseline.json --model fusion --output-dir outputs/runs/my_fusion
   ```

   For the three-model comparison, the experiment suite trains and selects the checkpoints. Evaluation uses those checkpoints to generate held-out predictions. The final command builds the figures from those local outputs.

   ```sh
   python -m src.experiments
   python -m src.run_evaluation
   python -m visualisation.generate_all --test-predictions outputs/evaluation/predictions
   ```

## Code map

| Directory | What to look for |
| --- | --- |
| [src/features/](src/features/) | Frozen encoders, pooling, and feature extraction |
| [src/models/](src/models/) | Single-input classifiers and the fusion projections |
| [configs/](configs/) | Baseline settings and the experiment search grid |
| [tests/](tests/) | Synthetic examples covering training, prediction, and evaluation |
| [visualisation/](visualisation/) | Figure generation from local experiment outputs |
