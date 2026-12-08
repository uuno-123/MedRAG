# 数据集说明（DATASET）

> 本仓库**不包含**任何原始医疗问答数据。本文仅记录数据规模、字段与处理方式，供复现参考。

## 1. 数据规模（开发时实测）

| 文件名 | 大小 | 行数 | 科室 | 编码 |
|---|---|---|---|---|
| `ChatMed_Consult-v0.3.csv` | 85.5 MB | 526,426 | 综合 | UTF-8 |
| `Internal medicine_QA_all.csv` | 87.0 MB | 196,594 | 内科 | UTF-8 |
| `Surgical_QA_all.csv` | 49.2 MB | 103,087 | 外科 | UTF-8 |
| `OB GYN_QA_all.csv` | 75.7 MB | 163,316 | 妇产科 | UTF-8 |
| `Pediatrics_QA_all.csv` | 43.9 MB | 86,985 | 儿科 | UTF-8 |
| `QA for Andrology.csv` | 44.5 MB | 82,076 | 男科 | UTF-8 |
| `Medical Oncology_QA_all.csv` | 31.4 MB | 62,859 | 肿瘤科 | UTF-8 |
| **合计** | **≈ 418 MB** | **1,221,343** | 7 类 | UTF-8 |

- 逐行校验：全部为合法 UTF-8，**0 坏行**；每行 1 个逗号，即标准两列；**无表头**。
- 以上行数为按换行符统计的物理行数；若字段内含换行，实际记录数可能略少。

## 2. 字段结构

```text
question,answer
```

- 无表头；读取时使用 `pandas.read_csv(header=None, names=["question", "answer"])`。
- 入库时构造 `text = "问题:" + question + "\n答案:" + answer`，向量只取自 `question`。

## 3. 清洗规则（`load_medical_qa_by_dept`）

1. 按文件名映射科室（`FILENAME_TO_DEPT`），无法识别的文件映射为 `None`，建库时跳过；
2. 依次尝试 `utf-8-sig → utf-8 → gb18030 → gbk`，失败则回退默认；
3. `fillna("")` 填充缺失；
4. 若首行被识别为表头（`question/问题/query`），跳过；
5. 跳过 `question` 为空的行；
6. `question` 去除首尾空白。

## 4. 科室与库名映射

| 科室 | 文件名 | 库名 |
|---|---|---|
| 内科 | `Internal medicine_QA_all.csv` | `medical_internal.db` |
| 外科 | `Surgical_QA_all.csv` | `medical_surgical.db` |
| 妇产科 | `OB GYN_QA_all.csv` | `medical_obgyn.db` |
| 儿科 | `Pediatrics_QA_all.csv` | `medical_pediatrics.db` |
| 男科 | `QA for Andrology.csv` | `medical_andrology.db` |
| 肿瘤科 | `Medical Oncology_QA_all.csv` | `medical_oncology.db` |
| 综合 | `ChatMed_Consult-v0.3.csv` | `medical_general.db` |

## 5. 授权与合规（重要）

- 7 个 CSV 的**来源、许可证与再分发权限均未核实**。`ChatMed_Consult-v0.3.csv` 仅文件名与公开数据集 **ChatMed** 相似，**不能据此认定二者同源**，也不代表该项目已获得任何授权。
- **本仓库不对上述数据主张任何权利，README 与本文件均不构成授权声明。**
- 因此：**本仓库不分发原始数据，也不分发由原始数据构建的向量库（`db/`）**。
- 原始数据中经正则扫描到少量疑似手机号 / 身份证号模式（未打印内容），存在**潜在个人信息**，在授权与脱敏确认前不得公开。
- 如需在公开项目中使用样例，请先确认许可证并做脱敏，且仅摘录极少量。

## 6. 如何自行准备数据

1. 获取**有合法授权**的医疗问答数据（两列：问题、答案）；
2. 按上表命名，放入 `medical_QA_data/`；
3. 如科室不同，修改 `backend/main.py` 的 `FILENAME_TO_DEPT` 与 `DEPT_TO_DB_SLUG`；
4. 确保文件为 UTF-8（或代码支持的编码）；
5. 运行建库（见 README「启动方法」）。

## 7. 数据不入库的原因

| 原因 | 说明 |
|---|---|
| 授权不明 | 无法确认再分发许可 |
| 体积过大 | 418 MB，超出常规仓库承载 |
| 潜在隐私 | 含疑似个人信息 |
| 可重建 | 有代码即可从合法数据重建向量库 |
