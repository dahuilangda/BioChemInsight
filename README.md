# BioChemInsight

![logo](images/BioChemInsight.png)

Extracts chemical structures and bioactivity data from patents and journal
articles into structured datasets — structures as SMILES, bioactivity rows
(IC50, EC50, Ki, …), merged on compound IDs, every value traceable to its
source page.

## Highlights

- Structure recognition: MolDetv2 boxes the candidates, a single end-to-end
  MolNexTR model decodes each crop to SMILES. Markush scaffolds are assembled
  from their fragments and visually verified against the source crop.
- Bioactivity extraction keeps measured values only — docking scores and
  in-silico predictions are excluded.
- Peptide notations from dense scanned tables: block reading, evidence ladder,
  dual-convention mass arbitration as the only acceptance authority.
- Series handling: one drawn structure with activity per member — members
  resolved via PubChem/OPSIN.
- Web UI: upload, live progress, review and edit results. CLI and REST API
  for batch runs.
- Perception runs on a configured vision model — or on your own coding plan
  through [biocheminsight-harness](https://github.com/dahuilangda/biocheminsight-harness).

## Quick start

Docker with GPU support (NVIDIA Container Toolkit). Model weights (~2 GB)
download during build.

```bash
git clone https://github.com/dahuilangda/BioChemInsight
cd BioChemInsight
mv constants_example.py constants.py   # fill in model endpoints and keys
mkdir -p data output frontend/backend/data
docker compose up --build -d
```

- UI: `http://localhost:3000` — API: `http://localhost:8000`
- Single-GPU machine: set `BIOCHEMINSIGHT_GPU=0` in `.env` (default is GPU 1).
- `harness-api` (structure and chemistry API) additionally needs the model
  release described in [Model deployment](docs/model-deployment.md); skip it
  with `docker compose up -d web worker dispatcher redis`.

### Models

Structure reading and page questions need one OpenAI-compatible vision model:
set `VISUAL_MODEL_URL`, `VISUAL_MODEL_KEY`, `VISUAL_MODEL_NAME` in
`constants.py` (recommended: **GLM-4.5V**). Bioactivity extraction additionally
uses the Paddle VL-1.6 OCR service: point `PADDLEOCR_SERVER_URL` in
`constants.py` at it (build from `DOCKER_PADDLE_OCR`).

### Manual install

```bash
conda create -n chem_ocr python=3.12 && conda activate chem_ocr
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu129
pip install SmilesPE opencv-python-headless PyMuPDF PyPDF2 openai Levenshtein \
    mdutils tabulate python-multipart fastapi uvicorn celery redis huggingface_hub py2opsin
mamba install -c conda-forge jupyter pytesseract transformers
sudo apt-get install -y redis-server nodejs   # macOS: brew install redis node

huggingface-cli download dahuilangda/BioChemInsight --repo-type dataset \
    --local-dir /tmp/bci_weights --local-dir-use-symlinks False
mkdir -p models experiments/moe/production
mv /tmp/bci_weights/molnextr_best.pth models/
mv /tmp/bci_weights/moe/* experiments/moe/production/
```

China mirror: `export HF_ENDPOINT=https://hf-mirror.com` before downloading.

## Use

### Web UI

Upload a PDF → confirm the detected pages → run → watch progress live →
browse, edit and download the merged results in the frontend.

### Agent perception (biocheminsight-harness)

Hand every model call to your coding plan: no model to deploy or key in, your
own tokens do the reading and the reasoning — cheaper and stronger on dense
patent pages — while progress and results still show in the same frontend.

```bash
git clone https://github.com/dahuilangda/biocheminsight-harness
cd biocheminsight-harness && pip install -e ".[dev]"
```

Register the harness MCP server in your coding agent, then follow
[WORKFLOW.md](https://github.com/dahuilangda/biocheminsight-harness/blob/main/WORKFLOW.md):
start the pipeline, answer perception requests in bounded batches (the task
waits at `awaiting_perception` while you answer and goes on by itself), watch
progress in the frontend.

### Molecular depiction

The Workbench and Harness use `packages/cyclopeptide2d` for drawing and
`packages/peptidecore` for peptide graphs and HELM. Cyclic peptide previews
use the validated package layout. Small-molecule previews use the same
drawing style after bounded refinement of the source Molfile coordinates.
Supply a Molfile to retain a small molecule's original pose.

Set `PEPTIDE_LAYOUT_DEVICE` to choose CPU or CUDA for cyclic peptide layout
scoring. Small-molecule pose refinement and final image generation run on CPU.

### CLI

```bash
# Fully automatic: detect structure pages, assay pages, and assay names
python pipeline.py data/sample.pdf --output output

# Constrained
python pipeline.py data/sample.pdf --structure-pages "242-267" \
    --assay-pages "30,35,270-272" --assay-names "IC50,FRET EC50" --output output

# Inside Docker
docker run --rm --gpus all -e http_proxy= -e https_proxy= \
    -v $(pwd)/data:/app/data -v $(pwd)/output:/app/output \
    --entrypoint python biocheminsight \
    pipeline.py data/sample.pdf --output output
```

### REST API

```bash
API=http://localhost:8000/api

PDF_ID=$(curl -s -X POST "$API/pdfs" -F "file=@data/sample.pdf" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["pdf_id"])')

TASK_ID=$(curl -s -X POST "$API/tasks/full-pipeline" \
    -H "Content-Type: application/json" \
    -d "{\"pdf_id\":\"$PDF_ID\",\"structure_filter_strictness\":\"strict\"}" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["task_id"])')

curl -s "$API/tasks/$TASK_ID" | python -m json.tool          # poll until completed
curl -L "$API/tasks/$TASK_ID/download" -o results.zip   # merged CSV, structures, assays, audit
```

Separate structure/assay tasks and cancellation: `POST /api/tasks/structures`,
`POST /api/tasks/assays`, `POST /api/tasks/{id}/cancel`.

## Output

- `structures.csv` — compound identifiers, SMILES, molblocks, evidence columns.
- `assays.csv` (web) / `{assay}_assay_data.json` (CLI) — bioactivity values per assay.
- `merged.csv` — structures joined with bioactivity on compound IDs.

`structures.csv` is deliberately conservative: structures held back by a
quality or assembly gate are not lost — reasons live in
`filtered_structures.csv` and `markush_relationships.json`.

## Fine-tuning MolNexTR

The served checkpoint is trained on patent-page images: synthetic pages
covering Markush variable notations, floating substituents, polymer repeat
units and structures composed into real page text, each verified by a machine
checker against the recorded drawing, combined with real data under per-domain
quotas. To retrain:

```bash
docker build -f training/molnextr_markush/Dockerfile -t molnextr-markush-train:dev .
docker run --rm -v $(pwd):/workspace -w /workspace molnextr-markush-train:dev \
  python training/molnextr_markush/scripts/download_data.py          # ~27 GB datasets
docker run --rm --gpus all --shm-size=16g -v $(pwd):/workspace -w /workspace \
  molnextr-markush-train:dev \
  bash training/molnextr_markush/scripts/run_moe_production.sh --stage all
```

Full reference: [`training/molnextr_markush/README.md`](training/molnextr_markush/README.md).

### Structure recognition checkpoint

Set `STRUCTURE_RECOGNITION_CHECKPOINT` to the container path of the end-to-end recognition checkpoint and recreate the recognition services. The document worker and the structure API use the same primary checkpoint. The public route, request fields, and response format remain stable.
