# BioChemInsight

[https://www.biocheminsight.top](https://www.biocheminsight.top/)

[Workbench](https://www.biocheminsight.top/workbench) · [Documentation](https://www.biocheminsight.top/docs) · [Harness](https://github.com/dahuilangda/biocheminsight-harness) · [中文](README_zh.md)

**Extract chemical data from papers and patents.** Turn PDF figures, sequence listings and tables into reviewable records. Check structures, sequences and measurements against the source pages before exporting.

## Example results

| Markush assembly | Small molecule |
| --- | --- |
| ![Compound 17 with its scaffold, two substituents and assembled structure](images/workbench/markush.webp) | ![Compound 1 with its source drawing, extracted structure and measurements](images/workbench/small-molecule.webp) |
| [Compound 17](https://www.biocheminsight.top/workbench?pdf=3962467f66c24329976c664e11ca6a50&step=4&structureTask=81394e109cee4b43a1ca5b336f212afb) · Trace the assembled molecule to its shared scaffold and the printed R5 and R6 substituents. | [Tortozanthoxylamide](https://www.biocheminsight.top/workbench?pdf=aaa2b5a982a14a2c91c85f74d7e8068d&step=4&structureTask=af863392907f4a2e9e92c78e2e06f700) · Compare the source drawing with the extracted structure, then check the activity and cell-cycle measurements. |

| Antibody sequences | Cyclic peptide |
| --- | --- |
| ![Trastuzumab heavy- and light-chain sequences](images/workbench/antibody.webp) | ![AR372 with its source drawing, extracted structure and Seq ID](images/workbench/cyclic-peptide.webp) |
| [Trastuzumab](https://www.biocheminsight.top/workbench?pdf=8e60ac81df2c4b74aa58e2a1a4db8223&step=4&structureTask=50ac40a17c1540e39c239d53287b3d5e) · Find the heavy and light chains by Seq ID and review the sample measurements. | [AR372](https://www.biocheminsight.top/workbench?pdf=c2cae46e92c04f92a76aab711f594d9c&step=4&structureTask=32e1d6764eea43e0b2a569c1a5b07308) · Follow the structure in Figure 22 to Seq ID 15 and the reported permeability measurements. |

Select an extracted structure in a public result to inspect it in read-only JSME. Use the [editing demo](https://www.biocheminsight.top/#example-structure-editor) to try changing atoms or bonds.

## Use the hosted service

Open the [workbench](https://www.biocheminsight.top/workbench), upload a PDF or fetch a patent by publication number, and start extraction. Follow the job in **Jobs**. In **Review**, check source evidence and export the result.

To run a PDF from Codex, Claude Code or WorkBuddy, give your agent the [Harness repository](https://github.com/dahuilangda/biocheminsight-harness) and ask it to install the MCP server and connect to `https://www.biocheminsight.top`. The [Harness guide](https://www.biocheminsight.top/docs#harness) includes copyable prompts for setup and a first run.

### Reopen a workspace

In **Review**, choose **Export → Workspace (.bci)** to save results, source evidence, revision history and table settings. Choose **Workspace with PDF** when sharing to a deployment that lacks the original PDF.

Drop the `.bci` file into the Workbench source area to open it as a new completed job. For a compact archive whose source is missing, upload the original PDF first. See the [workspace archive guide](https://www.biocheminsight.top/docs#workspace-archives).

## Deploy locally

Install Docker with NVIDIA Container Toolkit, Node.js, and the Hugging Face CLI. Copy `constants_example.py` to `constants.py` and configure the vision provider and OCR service you use.

Follow the [deployment prerequisites](deploy/README.md) before starting Compose.

```bash
git clone https://github.com/dahuilangda/BioChemInsight.git
cd BioChemInsight
cp constants_example.py constants.py
mkdir -p data/models output frontend/backend/data
hf download dahuilangda/BioChemInsight-MolNexTR structure-recognition.pth decode-confidence.json --local-dir data/models
npm --prefix frontend/ui ci
npm --prefix frontend/ui run build
docker compose up --build -d web worker dispatcher
```

The Compose services listen internally on ports 3000 (UI) and 8000 (API). Route `/api/*` to `web:8000` and the rest to `web:3000` through a reverse proxy. See the [Caddy example](deploy/Caddyfile). For a single-GPU host set `BIOCHEMINSIGHT_GPU=0`. For the optional Harness chemistry API, see [model deployment](docs/model-deployment.md).

### Structure recognition weights

BioChemInsight uses a fine-tuned MolNexTR checkpoint for optical chemical structure recognition. The pipeline detects and crops drawings on PDF pages. MolNexTR predicts atom identities, positions and bonds from those crops. The [Hugging Face release](https://huggingface.co/dahuilangda/BioChemInsight-MolNexTR) contains the fine-tuned checkpoint and provenance. The default container path is `/app/data/models/structure-recognition.pth`. To use a different checkpoint, set `STRUCTURE_RECOGNITION_CHECKPOINT` and recreate the relevant services. The released weights read printed labels as drawn: a Markush variable or R group stays a labelled attachment point with its position and its text, a fixed abbreviation is expanded, and an attachment mark without text becomes an anonymous attachment point. Its `confidence` is the smaller of the mean atom score and the mean bond score; with a decode confidence head configured it is the head's estimate, see [model deployment](docs/model-deployment.md).

The workbench uses [cyclopeptide2d](packages/cyclopeptide2d) for molecular depiction and [peptidecore](packages/peptidecore) for peptide graphs and HELM.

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

Separate structure/assay tasks and cancellation: `POST /api/tasks/structures`, `POST /api/tasks/assays`, `POST /api/tasks/{id}/cancel`.

## Output

- `structures.csv` — compound identifiers, SMILES, molblocks, evidence columns.
- `assays.csv` — bioactivity values per assay.
- `merged.csv` — structures joined with bioactivity on compound IDs.

`structures.csv` is deliberately conservative: structures held back by a quality or assembly gate are not lost — reasons live in `filtered_structures.csv` and `markush_relationships.json`.
