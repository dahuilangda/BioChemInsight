# BioChemInsight

[工作台](https://www.biocheminsight.top/workbench) · [操作文档](https://www.biocheminsight.top/docs) · [Harness](https://github.com/dahuilangda/biocheminsight-harness) · [English](README.md)

BioChemInsight 从专利和论文 PDF 中提取分子结构、多肽与抗体序列及实验测量。工作台将结果与原文结构图、序列清单或表格并排展示，方便逐条核对。

## 案例

| Markush 组装 | 环肽复核 |
| --- | --- |
| ![化合物 17 的骨架、取代基与组装结构](frontend/ui/src/assets/markush-review.webp) | ![AR372 的原文结构、序列和测量值](frontend/ui/src/assets/peptide-review.webp) |

[首页案例](https://www.biocheminsight.top/#landing-cases-title)还展示了完整小分子、抗体和 JSME 编辑演示。公开结果中的提取结构可在 JSME 中只读查看。

## 使用线上服务

打开[工作台](https://www.biocheminsight.top/workbench)，上传 PDF 或按公开号取回专利，再开始解析。在 **Jobs** 查看进度，在 **Review** 核对原文并导出结果。

使用 Codex、Claude Code 或 WorkBuddy 时，把 [Harness 仓库](https://github.com/dahuilangda/biocheminsight-harness)发给 Agent，请它安装 MCP 服务并连接 `https://www.biocheminsight.top`。[Harness 指南](https://www.biocheminsight.top/docs#harness)提供可复制的中文提示词和示例 PDF。

## 本地部署

准备支持 NVIDIA GPU 的 Docker、Node.js 和 Hugging Face CLI。将 `constants_example.py` 复制为 `constants.py`，配置所用的视觉模型和 OCR 服务。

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

界面和 API 分别监听容器内的 3000 和 8000 端口。反向代理需将 `/api/*` 转发到 `web:8000`，其余路径转发到 `web:3000`，可参考 [Caddy 配置](deploy/Caddyfile)。单 GPU 主机设置 `BIOCHEMINSIGHT_GPU=0`。如需启动 Harness 化学 API，参见[模型部署](docs/model-deployment.md)。

### 结构识别权重

结构识别使用微调后的 MolNexTR。解析流程先在 PDF 页面中定位并裁出结构图，再由 MolNexTR 从裁图预测原子、坐标和化学键。[Hugging Face 发布页](https://huggingface.co/dahuilangda/BioChemInsight-MolNexTR)提供推理权重和来源信息。容器中的默认路径为 `/app/data/models/structure-recognition.pth`。更换权重时，设置 `STRUCTURE_RECOGNITION_CHECKPOINT` 并重建相应服务。

工作台使用 [cyclopeptide2d](packages/cyclopeptide2d) 绘制结构，使用 [peptidecore](packages/peptidecore) 处理多肽残基图和 HELM。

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
API=https://your-deployment.example/api

PDF_ID=$(curl -s -X POST "$API/pdfs" -F "file=@data/sample.pdf" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["pdf_id"])')

TASK_ID=$(curl -s -X POST "$API/tasks/full-pipeline" \
    -H "Content-Type: application/json" \
    -d "{\"pdf_id\":\"$PDF_ID\",\"structure_filter_strictness\":\"strict\"}" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["task_id"])')

curl -s "$API/tasks/$TASK_ID" | python -m json.tool          # 轮询直至完成
EXPORT_ID=$(curl -fsS -X POST "$API/tasks/$TASK_ID/exports" \
  | python -c 'import json,sys; print(json.load(sys.stdin)["task_id"])')
curl -fsS "$API/tasks/$EXPORT_ID" | python -m json.tool
curl -fsS "$API/tasks/$EXPORT_ID/download" -o results.zip
```

在发起导出前，确认解析任务已完成。下载前，同样确认导出任务已完成。

结构/活性分离任务与取消：`POST /api/tasks/structures`、
`POST /api/tasks/assays`、`POST /api/tasks/{id}/cancel`。

## 输出

- `structures.csv` — 化合物编号、SMILES、molblock、证据列。
- `assays.csv`（web）/ `{assay}_assay_data.json`（CLI）— 每个实验的活性数值。
- `merged.csv` — 结构与活性按化合物编号合并。

`structures.csv` 是刻意保守的：被质量或组装门槛拦下的结构不会丢失——原因记录在
`filtered_structures.csv` 与 `markush_relationships.json`。
