# BioChemInsight

![logo](images/BioChemInsight.png)

从专利与期刊论文 PDF 中提取化学结构与生物活性数据，输出结构化数据集——结构为
SMILES，活性为数值行（IC50、EC50、Ki 等），按化合物编号合并，每个值都可回溯到
来源页面。

## 功能

- 结构识别：MolDetv2 框选候选，微调版 MolNexTR（含 Markush/片段混合专家旁路）
  解码为 SMILES；解码为空或断环的片段由第二解码器重读，经视觉仲裁确认后才替换。
  Markush 骨架与其分离片段自动组装，并对照原图视觉验证。
- 活性提取只保留实验测量值，排除 docking 打分与计算预测值。
- 扫描版密集表格中的肽序列：分块读取 + 证据阶梯 + 双约定质量仲裁作为唯一验收
  标准。
- 文献系列模式：结构只画一次、活性按成员列出，成员经 PubChem/OPSIN 从名称解析。
- Web 界面：上传、实时进度、结果审阅与编辑；CLI 与 REST API 支持批量。
- 感知层可走配置的视觉模型，也可通过
  [biocheminsight-harness](https://github.com/dahuilangda/biocheminsight-harness)
  使用你自己的 coding plan。

## 快速开始

需要支持 GPU 的 Docker（NVIDIA Container Toolkit）。构建时自动下载约 2 GB
模型权重。

```bash
git clone https://github.com/dahuilangda/BioChemInsight
cd BioChemInsight
mv constants_example.py constants.py   # 填写模型端点与 key
mkdir -p data output frontend/backend/data
docker compose up --build -d
```

- 界面：`http://localhost:3000` — API：`http://localhost:8000`
- 单 GPU 机器：在 `.env` 中设置 `BIOCHEMINSIGHT_GPU=0`（默认使用 GPU 1）。
- `harness-api`（结构与化学 API）还需要 [Model deployment](docs/model-deployment.md)
  中描述的模型发布；不需要时显式指定服务：`docker compose up -d web worker dispatcher redis`。

### 模型

结构编号识别与页面问答需要一个 OpenAI 兼容视觉模型：在 `constants.py` 设置
`VISUAL_MODEL_URL`、`VISUAL_MODEL_KEY`、`VISUAL_MODEL_NAME`（推荐
**GLM-4.5V**）。活性提取还需 Paddle VL-1.6 OCR 服务：将 `constants.py` 中的
`PADDLEOCR_SERVER_URL` 指向它（从 `DOCKER_PADDLE_OCR` 构建）。

### 手动安装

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

国内镜像：下载前 `export HF_ENDPOINT=https://hf-mirror.com`。

## 使用

### Web 界面

上传 PDF → 确认检测到的页面 → 运行 → 实时查看进度 → 在前端浏览、编辑并下载
合并结果。

### Agent 感知（biocheminsight-harness）

把所有模型调用交给你的 coding plan：无需部署模型或配置密钥，读取和判断都用
你自己的 token——更省钱，在密集专利页上效果更好——进度与结果仍在同一个前端查看。

```bash
git clone https://github.com/dahuilangda/biocheminsight-harness
cd biocheminsight-harness && pip install -e ".[dev]"
```

在你的 coding agent 中注册 harness MCP server，然后按
[WORKFLOW.md](https://github.com/dahuilangda/biocheminsight-harness/blob/main/WORKFLOW.md)
操作：启动管线，按批回答感知请求（你回答时任务停在 `awaiting_perception`，答完
自动继续），进度在前端查看。

### CLI

```bash
# 全自动：检测结构页、活性页与实验名称
python pipeline.py data/sample.pdf --output output

# 指定页码
python pipeline.py data/sample.pdf --structure-pages "242-267" \
    --assay-pages "30,35,270-272" --assay-names "IC50,FRET EC50" --output output

# Docker 内运行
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

curl -s "$API/tasks/$TASK_ID" | python -m json.tool          # 轮询直至完成
curl -L "$API/tasks/$TASK_ID/download" -o results.zip   # 合并 CSV、结构、活性、审计
```

结构/活性分离任务与取消：`POST /api/tasks/structures`、
`POST /api/tasks/assays`、`POST /api/tasks/{id}/cancel`。

## 输出

- `structures.csv` — 化合物编号、SMILES、molblock、证据列。
- `assays.csv`（web）/ `{assay}_assay_data.json`（CLI）— 每个实验的活性数值。
- `merged.csv` — 结构与活性按化合物编号合并。

`structures.csv` 是刻意保守的：被质量或组装门槛拦下的结构不会丢失——原因记录在
`filtered_structures.csv` 与 `markush_relationships.json`。

## 微调 MolNexTR（Markush MoE）

仓库自带的 `experiments/moe/production/` 权重开箱即用。重新训练：

```bash
docker build -f training/molnextr_markush/Dockerfile -t molnextr-markush-train:dev .
docker run --rm -v $(pwd):/workspace -w /workspace molnextr-markush-train:dev \
  python training/molnextr_markush/scripts/download_data.py          # 约 27 GB 数据集
docker run --rm --gpus all --shm-size=16g -v $(pwd):/workspace -w /workspace \
  molnextr-markush-train:dev \
  bash training/molnextr_markush/scripts/run_moe_production.sh --stage all
```

完整参考：[`training/molnextr_markush/README.md`](training/molnextr_markush/README.md)。

### 结构识别权重

将 `STRUCTURE_RECOGNITION_CHECKPOINT` 指向容器内的端到端识别权重，并重建识别相关服务。文档 worker 和结构 API 共用同一主模型。公开接口的路径、请求字段及响应格式保持一致。
