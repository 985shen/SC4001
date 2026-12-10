# SC4001 audio and text emotion recognition

Python code for training and evaluating audio-only, text-only, and fusion classifiers on frozen speech and text embeddings.

## Install and test

Run these commands from the repository root with Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The tests build synthetic feature vectors in temporary directories and exercise training, checkpoint reload, prediction, and evaluation. They run offline after dependency installation.

## Run with your own authorized data

Obtain IEMOCAP access under the [USC release terms](https://sail.usc.edu/iemocap/iemocap_release.htm). Keep data and generated artifacts local. If you already have compatible feature files, place them in `outputs/embeddings/` as either numbered `features_*.pt` chunks or one `iemocap_features.pt` file. Each file contains a list of records with an utterance ID, session number, integer emotion label, and two floating-point tensors (1,024 audio features and 768 text features).

To create the chunks yourself, the extractor streams the configured Hugging Face dataset and downloads both pretrained encoders. This step requires network access, authorized dataset access, and FFmpeg libraries compatible with TorchCodec. Start with an empty output directory.

```sh
python -m src.features.extract_features --output-dir outputs/embeddings
```

Prepare the session splits and train one fusion classifier:

```sh
python -m src.prepare_data
python -m src.train --config configs/baseline.json --model fusion --output-dir outputs/runs/my_fusion
```

To run the full model-selection and evaluation pipeline, use the commands below. Evaluation reads the checkpoints produced by the experiment suite. Figures and predictions are generated locally.

```sh
python -m src.experiments
python -m src.run_evaluation
python -m visualisation.generate_all --test-predictions outputs/evaluation/predictions
```
