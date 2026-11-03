# How to run docagent

A private agent for technical drawings and damage photos. Everything runs in-house: the models are
served by Ollama on your own machine or GPU server, and a network guard blocks every other
connection.

![How a request flows](docs/architecture.svg)

## Quick start with Docker

Runs Ollama, pulls the models, prepares the data and starts the UI:

```bash
export DOCAGENT_UID=$(id -u) DOCAGENT_GID=$(id -g)     # files written to the mounts stay yours
docker compose up --build                              # UI: http://127.0.0.1:7860
```

| situation | command |
|---|---|
| NVIDIA GPU on this machine (needs the NVIDIA Container Toolkit) | `docker compose -f compose.yaml -f compose.gpu.yaml up --build` |
| GPU server elsewhere on your network | `OLLAMA_URL=http://<gpu-host>:11434 DOCAGENT_PULL_MODELS=nomic-embed-text docker compose up --build` |
| port 7860 already in use | `DOCAGENT_PORT=7861 docker compose up` |

- With a GPU server elsewhere, the local Ollama container serves only the small embedding model, and
  `qwen3.5` must already be pulled on the GPU server.
- Without a GPU, `qwen3.5` runs on the CPU: it works, but each drawing page takes many minutes.
- The first start parses `data/` and builds the search index (once; the output is kept in `artifacts/`).

The other tools run in the same container:

```bash
docker compose run --rm app python scripts/bulk.py data/drawings/
docker compose run --rm app python scripts/trace.py list
docker compose run --rm app python scripts/eval.py run diagnosis v1_qwen35
docker compose run --rm app python -m pytest -q
```

`data/` is mounted read-only. `eval/`, `artifacts/`, `outputs/` and `traces/` are mounted from this
folder, so results, traces and the model-call cache outlive the containers. The UI is published on the
host's 127.0.0.1 only, Ollama is not published at all, and the network guard inside the app allows only
the model hosts.

The sections below set it up without Docker.

## 1. Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/) (or plain `pip`)
- [Ollama](https://ollama.com) 0.20 or newer, on this machine or on a GPU server you control
- A GPU with about 10 GB of memory for `qwen3.5` (9.7B, vision). A 4 GB laptop GPU can run the
  small `qwen2.5vl:3b` versions, but they are slower and less accurate.

## 2. Install

```bash
uv venv .venv
uv pip install -e ".[ui,dev]"      # or: python -m venv .venv && .venv/bin/pip install -e ".[ui,dev]"
source .venv/bin/activate
```

## 3. Models

On the machine that serves the models:

```bash
ollama pull qwen3.5:latest         # reads drawings and photos, writes answers
ollama pull nomic-embed-text       # embeddings for report search
ollama pull qwen2.5vl:3b           # optional: small baseline versions (v0_qwen25vl3b)
```

Tell docagent where they are. Both default to this machine (`http://127.0.0.1:11434`):

```bash
export OLLAMA_URL=http://<gpu-host>:11434        # vision and answer model
export OLLAMA_EMBED_URL=http://127.0.0.1:11434   # embedding model, if it is somewhere else
```

The network guard allows only these hosts and localhost. To allow another in-house host, add it to
`DOCAGENT_ALLOWED_HOSTS` (comma-separated).

## 4. One-time preparation

These steps build derived files under `artifacts/`, which is not committed. Run them once, and again
whenever `data/` changes.

```bash
python scripts/parse_data.py         # parse all PDFs: page images, report text, figure crops
python scripts/build_index.py        # report search index -> artifacts/index/ (needs nomic-embed-text)
python scripts/build_router_set.py   # images for the router test set   (eval only)
python scripts/build_router_holdout.py  # images for the held-out router set (eval only)
python scripts/build_damage_set.py   # images for the damage-photo test set (eval only)
```

## 5. Chat

**Web UI**, with chat plus admin tabs for evaluations and traces:

```bash
python scripts/app.py                # open http://127.0.0.1:7860
```

- **Chat**: type a question, attach files (drawings, photos, PDFs, several at once), or both. The
  agent decides what to do with each file. The JSON for each drawing can be downloaded below the chat
  and is also written to `outputs/<drawing>.json`.
- **Evaluation**: the latest results of every component version. Click a row to see its cases. Pick
  two versions to compare them.
- **Traces**: every request. Click one to see its steps as a timeline, with inputs and outputs.

The UI listens on 127.0.0.1 only, has no share link, and has Gradio analytics switched off.

**Terminal**: file paths in a message are sent as attachments.

```bash
python scripts/chat.py
> why did the wing spar crack?
> data/drawings/nist_ctc_01_asme1_rd.pdf
> what happened here? artifacts/eval/damage/ntsb_24-013_fig04.jpg
```

Every reply ends with its trace id.

## 6. Bulk upload

```bash
python scripts/bulk.py data/drawings/ [more files or folders] --workers 2 --out outputs
```

Each file is its own traced request, and the agent routes each one on its own.

- Drawing JSON goes to `outputs/<drawing>.json`. Other answers go to `outputs/<file>.answer.json`.
- `outputs/manifest.json` maps each file's sha256 to its result. A re-run skips files already done,
  even under another name, and retries only the ones that failed.
- Set `--workers` to what the model server can run at once (Ollama: `OLLAMA_NUM_PARALLEL`).

To produce the JSON for all 11 drawings, run `python scripts/bulk.py data/drawings/`. With
`qwen3.5` on one GPU, each page takes about 4 minutes (6 tiles at about 40 s each). The 30 pages
take about 2 hours.

## 7. Looking up a request

```bash
python scripts/trace.py list --limit 20       # newest requests: id, time, status, latency, routes
python scripts/trace.py show <trace id or prefix>
```

`show` prints the whole request as JSON: the files, the route chosen, and every step with its
component, version, inputs, outputs, latency and error. Traces are stored in `traces/traces.db`
(SQLite), so any SQL tool can read them too. The **Traces** tab in the UI shows the same data.

## 8. Validating a new version

![How the evaluation works](docs/evaluation.svg)

Each component has named versions in `src/docagent/registry.py`:

| component           | versions                                            | test set                                       |
|---------------------|-----------------------------------------------------|------------------------------------------------|
| `router`            | `v1_rules` (default), `v0_rules`, `v0_rules_coarse` | `eval/datasets/router.jsonl` (144 files)       |
| `router_holdout`    | same versions as `router`                           | `eval/datasets/router_holdout.jsonl` (146 files, built after v1 was tuned) |
| `drawing_extractor` | `v0_qwen35`, `v1_qwen35`, `v0_qwen25vl3b`           | `eval/datasets/drawings.jsonl` (2 checked keys)|
| `report_retriever`  | `v0_bm25`, `v0_dense`, `v0_hybrid`                  | `eval/datasets/report_qa.jsonl` (24 questions) |
| `diagnosis`         | `v0_qwen35`, `v1_qwen35`, `v0_qwen25vl3b`           | `eval/datasets/damage.jsonl` (28 photos)       |
| `report_qa`         | same versions as `diagnosis`                        | `eval/datasets/report_qa.jsonl`                |

To add a version and validate it:

1. Add an entry to the component's dict in `registry.py`, for example a new model or a new switch.
2. Run it on N cases: the whole test set, or a sample of it.
   ```bash
   python scripts/eval.py run diagnosis v2_mymodel            # all cases
   python scripts/eval.py run diagnosis v2_mymodel --n 10     # 10 cases, fixed --seed 0
   ```
   Results go to `eval/results/<component>/<version>/<time>.json`: what ran (model, digest,
   settings), the metrics, and every case.
3. Compare it with the current version:
   ```bash
   python scripts/eval.py compare diagnosis v1_qwen35 v2_mymodel
   ```
   This prints each metric's change and lists the cases the new version fixed and the ones it broke.
   It compares runs on the same test set, N and seed.
4. Or do steps 2 and 3 in the UI: the **Evaluation** tab.

Model calls are cached on disk (`artifacts/cache/llm`), keyed by the model digest, prompt, schema,
settings and image. Re-running an unchanged version is quick, and a changed prompt or model is
always run fresh.

The chat and bulk upload use the defaults in `registry.py` (`DEFAULT_*`). Change a default to put a
version into use.

## 9. Tests and lint

```bash
pytest -q          # includes the privacy test: connections to other hosts are blocked
flake8 src scripts tests
```

## Where things are

| path                       | what                                                        |
|----------------------------|-------------------------------------------------------------|
| `src/docagent/`            | the agent: router, extractor, search, diagnosis, tracer      |
| `src/docagent/evals/`      | evaluators and the harness (run, compare)                    |
| `scripts/`                 | the command-line entry points above                          |
| `eval/datasets/`           | test sets and the drawing answer keys                        |
| `eval/results/`            | every evaluation run                                         |
| `outputs/`                 | drawing JSON and answers from the chat and bulk upload       |
| `traces/traces.db`         | request traces                                               |
| `artifacts/`               | derived files (parsed PDFs, index, cache): can be rebuilt    |
| `docs/architecture.svg`    | the diagram above                                            |
| `compose.yaml`, `Dockerfile` | the Docker setup (`compose.gpu.yaml`: local NVIDIA GPU)   |
