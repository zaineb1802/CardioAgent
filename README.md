# CardioAgent-Ops

**Heart-sound (PCG) analysis platform: machine-learning benchmark, RAG and multi-agent LLM reports, packaged as
Docker micro-services with MLOps tracking.**

Upload a `.wav` heart sound and get:

1. the prediction of **5 machine-learning models + an ensemble** (run with ONNX Runtime), with their scores;
2. a careful **French report written by 3 AI agents** (Analyste → Cardiologue RAG → Auditeur), grounded on cardiology
   documents and validated with Pydantic;
3. a **chat assistant** that answers questions about the result, with medical-safety guardrails.

> **Not a medical device.** Every report says so and refers the user to a doctor.

## Features

- **Audio engine**: preprocessing (2000 Hz, Mel spectrograms, MFCC), 5 models exported to ONNX (decision tree, SVM,
  CNN, ResNet50 transfer learning, Transformer-CNN) + a soft-vote ensemble; the official answer is the model with the
  best validation recall.
- **Multi-agent report** (LangGraph): analysis of the audio result, retrieval-augmented clinical explanation, and an
  auditor that checks the schema, coherence, forbidden content and sources, with one retry and a safe fallback report.
- **RAG**: French and English cardiology documents indexed in Qdrant with multilingual embeddings.
- **Chat**: off-topic filter, grounded answers, no invented numbers, emergency and doctor guidance added by code.
- **Two LLM modes**: online (Groq or xAI, API key, fast) or fully local (Ollama, nothing leaves the machine).
- **MLOps**: MLflow experiment tracking (training runs, nested fold runs, Model Registry, inference logs, LLM metrics),
  QLoRA fine-tuning of an LLM, GitHub Actions CI (tests + Docker builds).

## Architecture

```mermaid
flowchart LR
    client([Client<br/>.wav]) -->|POST /analyze_pcg| gw[api-gateway<br/>FastAPI :8000]
    gw -->|.wav| ae[audio-engine<br/>ONNX Runtime + Librosa :8001]
    ae -->|probabilities + benchmark| gw
    gw -->|audio JSON| orch[agent-orchestrator<br/>LangGraph :8002]
    orch -->|similarity search| vdb[(vector-db<br/>Qdrant :6333)]
    orch -->|local mode| llm[llm-server<br/>Ollama :11434]
    orch -.->|online mode| cloud[(Groq / xAI API)]
    ae -.->|inference_logs| mlf[(mlflow-server :5000)]
    orch -.->|llm_inference| mlf
    orch -->|CardioReport JSON| gw
    gw -->|benchmark + report| client
```

| # | Service | Image (Dockerfile in `docker/`) | Role |
|---|---|---|---|
| 1 | `llm-server` | `ollama/ollama` | local LLM (GGUF 4-bit, `qwen2.5:3b-instruct` or the fine-tuned `cardio-llm`); local mode only (compose profile `local-llm`) |
| 2 | `vector-db` | `qdrant/qdrant` | embeddings of the RAG documents, cosine search |
| 3 | `audio-engine` | Python 3.12 | preprocessing, the 5 ONNX models + ensemble, MLflow inference logs |
| 4 | `agent-orchestrator` | Python 3.12 | LangGraph graph of the 3 agents, RAG, chat, Pydantic guardrails |
| 5 | `api-gateway` | Python 3.12 | single entry point: `/analyze_pcg`, `/report`, `/chat` + the web page |
| 6 | `mlflow-server` | `ghcr.io/mlflow/mlflow` | experiment tracking, Model Registry, inference traceability |

## Tech stack

Python · FastAPI · ONNX Runtime · Librosa · scikit-learn · TensorFlow/Keras · LangGraph · Pydantic v2 · Qdrant ·
fastembed · Ollama · Groq / xAI (OpenAI-style API) · MLflow · Unsloth / TRL (QLoRA) · Docker Compose · pytest ·
GitHub Actions.

## Getting started

### Prerequisites

- Docker Desktop (with WSL2 on Windows)
- Python 3.10 + a virtual environment, only for the notebooks, the tests and the helper scripts
- Optional: a Groq or xAI API key for the fast online mode

### Install and run

```powershell
git clone <this-repo-url> CardioAgent
cd CardioAgent
docker volume create mlflow-data            # once
copy .env.example .env                      # once, then set LLM_API_KEY in .env (see Configuration)

# online mode (5 containers, default)
powershell -ExecutionPolicy Bypass -File scripts\start_online_mode.ps1
docker compose ps                           # wait until all services are "healthy"

# index the RAG documents (once)
docker compose run --rm agent-orchestrator python -m rag_engine.ingest
```

Open **http://localhost:8000**, drop a `.wav`, then ask questions in the chat. MLflow is on **http://localhost:5000**.

Local mode (6 containers, the LLM runs in Ollama on your machine):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_local_mode.ps1                    # qwen2.5:3b-instruct
powershell -ExecutionPolicy Bypass -File scripts\start_local_mode.ps1 -Model cardio-llm  # the fine-tuned model
powershell -ExecutionPolicy Bypass -File scripts\start_online_mode.ps1                   # back to online mode
```

Add `-Build` to either script after changing the code (rebuilds the images).

### Configuration

All settings are environment variables read from `.env` (copy `.env.example`; `.env` is git- and Docker-ignored):

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `groq`, `xai` or `ollama`; empty = guessed from the key (`gsk_` → groq, `xai-` → xai, no key → ollama) |
| `LLM_API_KEY` | API key of the online provider (Groq: https://console.groq.com, xAI: https://console.x.ai) |
| `LLM_BASE_URL` | empty = the provider default (`https://api.groq.com/openai/v1`, `https://api.x.ai/v1`) |
| `LLM_MODEL` | empty = the first available model from a short list of fast JSON-mode models |

Only the `agent-orchestrator` container receives the key; it is never logged, sent to MLflow or to the browser.
In online mode the provider receives the question and the numbers of the analysis, **never the audio or the file
name**. In local mode nothing leaves the machine.

## Usage

### Web page

Two steps, so the audio result appears immediately: `POST /analyze_pcg?agents=false` returns the audio result in about
a second, then `POST /report` returns the agents' report when the LLM is done. The chat uses the last analysis.

### API

```bash
# audio result + agents' report in one call
curl -F "file=@heart.wav" http://localhost:8000/analyze_pcg

# audio engine only
curl -F "file=@heart.wav" http://localhost:8001/predict
curl http://localhost:8001/benchmark
```

### Helper scripts

```powershell
venv\Scripts\python scripts\check_platform.py            # end-to-end check of the audio engine with test-set wavs
venv\Scripts\python scripts\check_platform.py 1 --agents # ... and the whole pipeline
venv\Scripts\python audio_engine\train_all.py             # retrain all models (runs notebooks 02-08, then 05)
```

## Data and models

### Data (`notebooks/01_eda_data_wrangling.ipynb`)

- Sources: [PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/) and the PASCAL Heart Sound
  Challenge, placed in `dataset/physionet/` and `dataset/pascal/` (not in git). The notebook merges them into
  `ourdataset/train/normal|abnormal`: 3766 wavs.
- Cleaning (same rules in every notebook and in the audio engine): too short (< 2 s), silent (peak < 0.001) or
  saturated (> 1 % of samples at |x| ≥ 0.99) → **3681 wavs kept** (2855 normal, 826 abnormal).
- Fixed test set: 20 %, stratified → `splits/test_files.json` (737 wavs). The remaining 80 % is cut into 3 validation
  folds (`KFold(3, shuffle=True, random_state=1)`).

The notebooks use paths relative to `notebooks/`; run them from that folder (Jupyter and `train_all.py` do).

### Protocol

Every hyper-parameter is chosen on the validation folds only; the final model is trained on the whole 80 % and tested
**once** on the 20 %. The positive class is *abnormal*, and the selection metric is **recall** (a missed sick heart is
the worst mistake), then F1. Accuracy is misleading here: 78 % of the wavs are normal.

| Notebook | Model | Input | Final settings |
|---|---|---|---|
| `02_svm` | SVM (RBF) | 72 summary features, standardized | C = 1, gamma "scale", balanced |
| `03_decision_tree` | Decision tree | 72 summary features | entropy, max_depth 7, balanced |
| `04_cnn` | Custom CNN | Mel spectrogram 40 × 157 (5 s) | 3 × (Conv2D + MaxPooling), Dense 32, Dropout 0.5; 20 epochs |
| `06_transfer_learning` | ResNet50 (+ VGG16 for comparison) | magma image of the spectrogram → 224 × 224 | frozen ImageNet backbone + BatchNorm, Dense 256, Dropout 0.5, early stopping |
| `07_transformer_cnn` | Transformer-CNN hybrid | Mel spectrogram 40 × 157 | 2 conv blocks → 39 time tokens + sinusoidal positions → 2 encoder blocks → sigmoid |
| `08_ensemble` | Soft vote | model probabilities | mean of CNN + ResNet50 + Transformer-CNN + decision tree |
| `05_best_model_onnx` | — | MLflow runs | benchmark, ONNX export + equivalence check, Model Registry |

The 72 summary features: duration, SNR, mean and std of 20 Mel bands, 13 MFCC, spectral centroid and zero-crossing rate.

### Benchmark

| Model | Val. recall | Val. F1 | Val. AUC | **Test recall** | Test F1 | Test AUC |
|---|---|---|---|---|---|---|
| **CNN** (official answer) | **0.933** | 0.660 | 0.934 | 0.841 | 0.712 | 0.941 |
| SVM (72 features) | 0.893 | 0.763 | 0.960 | **0.902** | 0.796 | 0.966 |
| Ensemble (soft vote of 4) | 0.883 | **0.796** | **0.966** | 0.886 | **0.804** | **0.970** |
| Decision tree (72 features) | 0.835 | 0.719 | 0.902 | 0.841 | 0.774 | 0.939 |
| ResNet50 transfer learning | 0.811 | 0.773 | 0.957 | 0.841 | 0.793 | 0.967 |
| Transformer-CNN | 0.809 | 0.747 | 0.950 | 0.818 | 0.771 | 0.955 |

![benchmark](reports/figures/benchmark_comparison.png)

The CNN finds 93 % of the abnormal hearts on validation but has a low precision (0.51); the SVM has the best test
recall (0.90); the ensemble is the best compromise, with the best F1 and AUC on both validation and test. All figures (per-fold confusion matrices
and ROC curves, summaries, test reports, learning curves) are in [`reports/figures/`](reports/figures/).

### LLM fine-tuning (`llm_finetuning/`)

- Dataset: `cardio_instructions.jsonl`, 506 French instruction examples generated by `build_dataset.py` (fixed seed,
  no patient data).
- QLoRA on `Qwen2.5-7B-Instruct` (4-bit) with Unsloth + TRL on a Colab T4 (`train_qlora_colab.ipynb`): LoRA r = 16,
  1 epoch, 7.4 min, training loss 2.17 → 0.15, 13.4 GB peak VRAM.
- Export to GGUF `q4_k_m` → `llm_server/models/` → `ollama create cardio-llm` with the `Modelfile`;
  `log_finetuning_to_mlflow.py` logs the run and registers the adapter.

### RAG (`rag_engine/`)

- Documents in [`data/rag_docs/`](data/rag_docs/SOURCES.md) (authors, URLs and licenses in `SOURCES.md`). Only
  redistributable PDFs are committed; others are kept locally.
- Indexing: pypdf → cleaning → chunks of ~800 characters (150 overlap) → `paraphrase-multilingual-MiniLM-L12-v2`
  embeddings → Qdrant collection `cardio_guidelines`.
- Evaluation (`evaluate_rag.py`, 18 French questions): hit@3 0.944, MRR 0.815.

## Project structure

```
.
├── agents/                 # agent-orchestrator: LangGraph graph, chat, prompts, Pydantic schemas, LLM client
├── api/                    # api-gateway: FastAPI app + web page (index.html)
├── audio_engine/           # audio-engine: FastAPI app, ONNX models, benchmark.json, train_all.py
├── rag_engine/             # RAG ingest, search and evaluation
├── llm_finetuning/         # instruction dataset, Colab QLoRA notebook, Modelfile, MLflow logging
├── llm_server/             # destination of the fine-tuned GGUF (git-ignored)
├── notebooks/              # 01 data → 02–08 models → 05 benchmark + ONNX export
├── data/rag_docs/          # RAG documents + SOURCES.md
├── splits/                 # fixed test set (test_files.json)
├── reports/figures/        # figures and reports produced by the notebooks
├── docker/                 # Dockerfiles of the 6 services
├── scripts/                # start scripts (online / local mode), platform check
├── tests/                  # pytest suite
├── docker-compose.yml
├── .env.example
└── requirements-test.txt
```

## Tests and CI

```bash
pip install -r requirements-test.txt
pytest --cov=audio_engine --cov=api --cov=agents --cov=rag_engine --cov-report=term-missing
```

The suite needs neither network nor API key: wavs are generated in the tests and every external service is mocked.
GitHub Actions (`.github/workflows/mlops-ci-cd.yml`) runs the tests with a 70 % coverage gate, then builds the
gateway and audio-engine images and checks their `/health` endpoints.

## Limitations

- **Data**: two public datasets; folds are not grouped by patient (only PASCAL file names identify the patient), and
  the test set comes from the same sources, so results are optimistic for new devices or hospitals.
- **Official CNN**: very high recall but low precision, suited to screening, not to diagnosis.
- **LLM**: the online mode sends the question and the analysis numbers to the provider; the local mode is private but
  takes minutes per report on a CPU.
- **Fine-tuning**: template-generated dataset, training loss only (no held-out evaluation).
- **RAG**: French questions on English papers retrieve less well (hit@1 0.33 vs 0.92 for clinical questions).

## Authors

- **Zaineb Darchem**
- **Farah Belghith**

## License

[MIT](LICENSE)
