# BioChemInsight

[https://www.biocheminsight.top](https://www.biocheminsight.top/)

[工作台](https://www.biocheminsight.top/workbench) · [操作文档](https://www.biocheminsight.top/docs) · [Harness](https://github.com/dahuilangda/biocheminsight-harness) · [English](README.md)

**从论文和专利 PDF 提取可复核的数据。** BioChemInsight 将结构图、序列清单和实验表格转换为可查看的记录。在工作台逐条核对原文，再导出结构、序列和测量值。

## 示例结果

| Markush 组装 | 完整小分子 |
| --- | --- |
| ![化合物 17 的骨架、两个取代基和组装结果](images/workbench/markush.webp) | ![化合物 1 的原文结构、提取结构和测量值](images/workbench/small-molecule.webp) |
| [化合物 17](https://www.biocheminsight.top/workbench?pdf=3962467f66c24329976c664e11ca6a50&step=4&structureTask=81394e109cee4b43a1ca5b336f212afb) · 从组装结果追溯到共享骨架和原文中的 R5、R6。 | [Tortozanthoxylamide](https://www.biocheminsight.top/workbench?pdf=aaa2b5a982a14a2c91c85f74d7e8068d&step=4&structureTask=af863392907f4a2e9e92c78e2e06f700) · 对照原文结构图，核对活性和细胞周期测量。 |

| 抗体序列 | 环肽结构和序列 |
| --- | --- |
| ![曲妥珠单抗重链和轻链序列](images/workbench/antibody.webp) | ![AR372 的原文结构、提取结构和 Seq ID](images/workbench/cyclic-peptide.webp) |
| [曲妥珠单抗](https://www.biocheminsight.top/workbench?pdf=8e60ac81df2c4b74aa58e2a1a4db8223&step=4&structureTask=50ac40a17c1540e39c239d53287b3d5e) · 按 Seq ID 查看重链和轻链，再核对样品测量。 | [AR372](https://www.biocheminsight.top/workbench?pdf=c2cae46e92c04f92a76aab711f594d9c&step=4&structureTask=32e1d6764eea43e0b2a569c1a5b07308) · 从 Figure 22 的结构图追到 Seq ID 15 和渗透性测量。 |

点击公开结果里的提取结构可在 JSME 中只读查看。要试着修改原子或化学键，可以打开[首页编辑示例](https://www.biocheminsight.top/#example-structure-editor)。

## 使用线上服务

打开[工作台](https://www.biocheminsight.top/workbench)，上传 PDF 或按公开号取回专利，再开始解析。在 **Jobs** 查看进度，在 **Review** 核对原文并导出结果。

使用 Codex、Claude Code 或 WorkBuddy 时，把 [Harness 仓库](https://github.com/dahuilangda/biocheminsight-harness)发给 Agent，请它安装 MCP 服务并连接 `https://www.biocheminsight.top`。[Harness 指南](https://www.biocheminsight.top/docs#harness)提供可复制的中文提示词和示例 PDF。

### 保存和打开工作区

在 **Review** 中选择 **Export → Workspace (.bci)**，保存结果、原文证据、修订历史和表格设置。分享给缺少原始 PDF 的部署时，选择 **Workspace with PDF**。

将 `.bci` 文件拖入工作台的源文件区域，即可打开为一条新的已完成任务。如果精简包对应的 PDF 缺失，请先上传原始 PDF。详见[工作区归档指南](https://www.biocheminsight.top/docs#workspace-archives)。

## 本地部署

准备支持 NVIDIA GPU 的 Docker、Node.js 和 Hugging Face CLI。将 `constants_example.py` 复制为 `constants.py`，配置所用的视觉模型和 OCR 服务。

启动 Compose 前，请完成[部署准备](deploy/README.md)。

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

界面和 API 分别监听容器内的 3000 和 8000 端口。反向代理需将 `/api/*` 转发到 `web:8000`，其余路径转发到 `web:3000`，可参考 [Caddy 配置](deploy/Caddyfile)。单 GPU 主机设置 `BIOCHEMINSIGHT_GPU=0`。如需启动 Harness 化学 API，参见[模型部署](docs/model-deployment.md)。

### 结构识别权重

结构识别使用微调后的 MolNexTR。解析流程先在 PDF 页面中定位并裁出结构图，再由 MolNexTR 从裁图预测原子、坐标和化学键。[Hugging Face 发布页](https://huggingface.co/dahuilangda/BioChemInsight-MolNexTR)提供微调检查点和来源信息。容器中的默认路径为 `/app/data/models/structure-recognition.pth`。更换权重时，设置 `STRUCTURE_RECOGNITION_CHECKPOINT` 并重建相应服务。已发布的权重按页面上印刷的原样读取标签：Markush 变量和 R 基团保留为带标注的连接位点，位置和文字都不变；固定缩写会被展开；没有文字的连接标记成为匿名连接位点。预测的 `confidence` 取原子平均分与化学键平均分中较小的一个；配置解码置信度头后取其估计值，详见[模型部署](docs/model-deployment.md)。

工作台使用 [cyclopeptide2d](packages/cyclopeptide2d) 绘制结构，使用 [peptidecore](packages/peptidecore) 处理多肽残基图和 HELM。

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

结构/活性分离任务与取消：`POST /api/tasks/structures`、 `POST /api/tasks/assays`、`POST /api/tasks/{id}/cancel`。

## 输出

- `structures.csv` — 化合物编号、SMILES、molblock、证据列。
- `assays.csv`— 每个实验的活性数值。
- `merged.csv` — 结构与活性按化合物编号合并。

`structures.csv` 是刻意保守的：被质量或组装门槛拦下的结构不会丢失——原因记录在 `filtered_structures.csv` 与 `markush_relationships.json`。
