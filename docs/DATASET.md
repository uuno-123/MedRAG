# 数据集说明（DATASET）

> 本仓库**不包含原始数据文件及预构建的向量数据库**。本文记录数据结构、处理方式与索引构建流程，供复现参考。

## 1. 数据集概况

- **规模**：7 个医学科室的问答数据，共计**约 122 万条**记录（开发时实测 1,221,343 行，合计约 418 MB）。
- **科室划分**：内科、外科、妇产科、儿科、男科、肿瘤科、综合问答，共 7 类、7 个 CSV 文件。
- **格式**：CSV，UTF-8，**无表头**。
- **字段**：两列 `question`、`answer`。
- **无表头的读取处理**：`pandas.read_csv(csv_file, header=None, names=["question", "answer"], encoding=enc)`，由代码显式指定列名，而不是依赖首行表头。

| 文件名 | 大小 | 行数 | 科室 | 编码 |
|---|---|---|---|---|
| `ChatMed_Consult-v0.3.csv` | 85.5 MB | 526,426 | 综合 | UTF-8 |
| `Internal medicine_QA_all.csv` | 87.0 MB | 196,594 | 内科 | UTF-8 |
| `Surgical_QA_all.csv` | 49.2 MB | 103,087 | 外科 | UTF-8 |
| `OB GYN_QA_all.csv` | 75.7 MB | 163,316 | 妇产科 | UTF-8 |
| `Pediatrics_QA_all.csv` | 43.9 MB | 86,985 | 儿科 | UTF-8 |
| `QA for Andrology.csv` | 44.5 MB | 82,076 | 男科 | UTF-8 |
| `Medical Oncology_QA_all.csv` | 31.4 MB | 62,859 | 肿瘤科 | UTF-8 |
| **合计** | **≈ 418 MB** | **1,221,343** | **7 类** | UTF-8 |

- 逐行校验：全部为合法 UTF-8，**0 坏行**；每行 1 个逗号，即标准两列。
- 以上行数为按换行符统计的物理行数；若字段内含换行，实际记录数可能略少。

## 2. 数据组织结构

- **数据目录**：`medical_QA_data/`（由 `DATA_DIR` 配置，默认项目根目录下的 `medical_QA_data`，见 `config.py`）。
- **组织方式**：每个科室一个 CSV 文件；`load_medical_qa_by_dept` 遍历 `*.csv`，通过 `FILENAME_TO_DEPT` 把文件名映射为科室，按科室聚合后逐科室建库；无法识别的文件映射为 `None`，建库时跳过。
- **向量库目录**：`db/`（由 `DB_PATH` 配置，默认 `./db`），每个科室一个 Milvus Lite 库文件。

| 科室 | 文件名 | 库文件 |
|---|---|---|
| 内科 | `Internal medicine_QA_all.csv` | `medical_internal.db` |
| 外科 | `Surgical_QA_all.csv` | `medical_surgical.db` |
| 妇产科 | `OB GYN_QA_all.csv` | `medical_obgyn.db` |
| 儿科 | `Pediatrics_QA_all.csv` | `medical_pediatrics.db` |
| 男科 | `QA for Andrology.csv` | `medical_andrology.db` |
| 肿瘤科 | `Medical Oncology_QA_all.csv` | `medical_oncology.db` |
| 综合 | `ChatMed_Consult-v0.3.csv` | `medical_general.db` |

> 说明：科室到库名的映射由 `DEPT_TO_DB_SLUG` 生成（`medical_<slug>.db`）。每个库文件内的 collection 统一命名为 `qa`（`COLLECTION = "qa"`），并非每个科室一个独立命名的 collection。

## 3. 数据预处理

`load_medical_qa_by_dept`（`backend/main.py`）逐文件执行：

1. 依次尝试 `utf-8-sig → utf-8 → gb18030 → gbk` 读取，均失败时回退默认编码；
2. `fillna("")` 填充缺失值；
3. 若首行被识别为表头（`question / 问题 / query`），跳过该行；
4. `question` 去除首尾空白，为空则跳过该行；
5. 保留 `question`、`answer`、`department` 三个字段，按科室聚合为列表；
6. 后续按科室分批处理，而不是一次性载入全部 7 个文件的向量。

文档片段文本在入库时构造为：

```text
text = "问题:" + question + "\n答案:" + answer
```

向量化只使用 `question` 字段，`text` 用于检索结果展示与上下文拼接。

## 4. 向量索引构建

`index_medical_to_milvus` 按科室串行执行（持有 `_db_lock`），核心步骤：

1. `init_medical_db(dept)`：切换到对应科室库，删除旧 collection，重建 `create_collection(dimension=1024, metric_type="COSINE")`；
2. `vectorize_and_insert_stream(qa_list)`：用 **BGE-M3** 生成 **1024 维**向量，按 `EMBED_BATCH_SIZE = 3200` 分批向量化、按 `INSERT_BATCH_SIZE = 2000` 批量写入；
3. 每批写入后 `del` + `gc.collect()` + `torch.cuda.empty_cache()` 释放内存与显存，控制百万级数据建库时的峰值占用；
4. `_release_collection_only()` 释放当前 collection，处理下一个科室。

写入的行结构：

```python
{
    "id": int,
    "vector": [float] * 1024,   # 仅来自 question
    "text": "问题:...\n答案:...",
    "question": str,
    "answer": str,
    "department": str,
}
```

- 向量库：**Milvus Lite**（pymilvus 本地文件模式）。
- 相似度度量：**COSINE**（显式指定，与 `build_context_from_hits` 中 `distance < 0.5` 的低相关过滤语义一致）。
- 在线查询时，召回的候选片段会先按 `id` / `question` 与向量余弦相似度（0.92 阈值）去重，再经 CrossEncoder 重排后拼接上下文。

## 5. 数据准备说明

- 仓库**不包含**原始 CSV 文件（`medical_QA_data/` 已由 `.gitignore` 排除）。
- 仓库**不包含**预构建的 Milvus 数据库（`db/` 已由 `.gitignore` 排除）。
- 使用者需自行准备符合上述字段结构的数据：两列 `question, answer`、UTF-8、无表头。
- 具体路径、文件名与字段要求**以当前代码配置为准**：`DATA_DIR`（`config.py`）、`FILENAME_TO_DEPT` 与 `DEPT_TO_DB_SLUG`（`backend/main.py`）。

准备步骤：

1. 按第 2 节表格命名 CSV，放入数据目录（默认 `medical_QA_data/`）；
2. 如科室划分不同，修改 `backend/main.py` 的 `FILENAME_TO_DEPT` 与 `DEPT_TO_DB_SLUG`；
3. 确保文件为 UTF-8（或代码支持的编码）；
4. 运行建库：调用 `POST /api/rebuild-index`，或执行 `index_medical_to_milvus()`（见 README「启动方法」与 `docs/DEVELOPMENT.md`）。

> 原始数据约 418 MB、向量库为二进制文件，均不适合纳入版本库；仓库保留完整处理代码，使用者准备好数据后即可一键重建索引。
