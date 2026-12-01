# BioChemInsight

[Workbench](https://www.biocheminsight.top/workbench) · [Documentation](https://www.biocheminsight.top/docs) · [Harness](https://github.com/dahuilangda/biocheminsight-harness) · [中文](README_zh.md)

BioChemInsight extracts molecular structures, peptide and antibody sequences,
and experimental measurements from PDFs. The workbench shows each result
alongside its source drawing, sequence listing or table.

## Examples

| Markush assembly | Cyclic peptide review |
| --- | --- |
| ![Compound 17 with its scaffold, substituents and assembled structure](frontend/ui/src/assets/markush-review.webp) | ![AR372 with its source drawing, sequence and measurements](frontend/ui/src/assets/peptide-review.webp) |

The [example gallery](https://www.biocheminsight.top/#landing-cases-title)
also includes a complete small molecule, an antibody and a JSME editing demo.
In a public result, select an extracted structure to open it in read-only JSME.

## Use the hosted service

Open the [workbench](https://www.biocheminsight.top/workbench), upload a PDF or
fetch a patent by publication number, and start extraction. Follow the job in
**Jobs**. In **Review**, check source evidence and export the result.

To run a PDF from Codex, Claude Code or WorkBuddy, give your agent the
[Harness repository](https://github.com/dahuilangda/biocheminsight-harness)
and ask it to install the MCP server and connect to
`https://www.biocheminsight.top`. The [Harness guide](https://www.biocheminsight.top/docs#harness)
includes copyable prompts for setup and a first run.

## Deploy locally

Install Docker with NVIDIA Container Toolkit, Node.js, and the Hugging Face CLI. Copy `constants_example.py`
to `constants.py` and configure the vision provider and OCR service you use.

```bash
git clone https://github.com/dahuilangda/BioChemInsight.git
cd BioChemInsight
cp constants_example.py constants.py
mkdir -p data/models output frontend/backend/data
hf download dahuilangda/BioChemInsight-MolNexTR structure-recognition.pth --local-dir data/models
npm --prefix frontend/ui ci
npm --prefix frontend/ui run build
docker compose up --build -d web worker dispatcher redis
```

The Compose services listen internally on ports 3000 (UI) and 8000 (API).
Route `/api/*` to `web:8000` and the rest to `web:3000` through a reverse proxy.
See the [Caddy example](deploy/Caddyfile). For a single-GPU host set
`BIOCHEMINSIGHT_GPU=0`. For the optional Harness chemistry API, see
[model deployment](docs/model-deployment.md).

### Structure recognition weights

BioChemInsight uses a fine-tuned MolNexTR checkpoint for optical chemical
structure recognition. The pipeline detects and crops drawings on PDF pages.
MolNexTR predicts atom identities, positions and bonds from those crops.
The [Hugging Face release](https://huggingface.co/dahuilangda/BioChemInsight-MolNexTR)
contains the inference weights and provenance. The default container path is
`/app/data/models/structure-recognition.pth`. To use a different checkpoint, set
`STRUCTURE_RECOGNITION_CHECKPOINT` and recreate the relevant services.

The workbench uses [cyclopeptide2d](packages/cyclopeptide2d) for molecular
depiction and [peptidecore](packages/peptidecore) for peptide graphs and HELM.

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
API=https://your-deployment.example/api

PDF_ID=$(curl -s -X POST "$API/pdfs" -F "file=@data/sample.pdf" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["pdf_id"])')

TASK_ID=$(curl -s -X POST "$API/tasks/full-pipeline" \
    -H "Content-Type: application/json" \
    -d "{\"pdf_id\":\"$PDF_ID\",\"structure_filter_strictness\":\"strict\"}" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["task_id"])')

curl -s "$API/tasks/$TASK_ID" | python -m json.tool          # poll until completed
EXPORT_ID=$(curl -fsS -X POST "$API/tasks/$TASK_ID/exports" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["task_id"])')
curl -fsS "$API/tasks/$EXPORT_ID" | python -m json.tool
curl -fsS "$API/tasks/$EXPORT_ID/download" -o results.zip
```

Wait for the extraction job to complete before requesting an export. Wait for the export job to complete before downloading.

Separate structure/assay tasks and cancellation: `POST /api/tasks/structures`,
`POST /api/tasks/assays`, `POST /api/tasks/{id}/cancel`.

## Output

- `structures.csv` — compound identifiers, SMILES, molblocks, evidence columns.
- `assays.csv` (web) / `{assay}_assay_data.json` (CLI) — bioactivity values per assay.
- `merged.csv` — structures joined with bioactivity on compound IDs.

`structures.csv` is deliberately conservative: structures held back by a
quality or assembly gate are not lost — reasons live in
`filtered_structures.csv` and `markush_relationships.json`.
