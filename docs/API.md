# API 说明

后端基于 FastAPI，默认监听 `http://127.0.0.1:8080`。启动后可访问交互式文档 `GET /docs`。

## 通用约定

- 请求/响应均为 `application/json`，UTF-8。
- 错误响应格式：

```json
{ "detail": "错误描述" }
```

- 状态码：`200` 成功；`400` 参数错误；`500` 服务端错误。

---

## POST `/api/ask`

提交一个医疗问题，返回回答、检索来源与分环节耗时。

### 请求体

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `question` | string | ✅ | 用户问题，不能为空 |

```json
{ "question": "甲状腺癌早期常见症状有哪些？" }
```

### 响应体

| 字段 | 类型 | 说明 |
|---|---|---|
| `answer` | string | 模型回答；被拦截或拒答时为固定提示语 |
| `source` | string \| array | 检索片段列表；拒答/拦截时为**空字符串 `""`**（非空数组，客户端需按 falsy 判断） |
| `department` | string | 命中的科室 |
| `route` | object | 路由详情（`ok/dept/db_name/reason`） |
| `timings` | object | 各环节耗时（毫秒） |

`source[]` 元素：

| 字段 | 类型 | 说明 |
|---|---|---|
| `rank` | int | 重排后的名次（从 1 开始） |
| `source` | float | 相关性分数（重排分；无重排时为 1-相似度） |
| `text` | string | 片段文本（问题+答案） |
| `metadata` | object | `question / id / department / db_name` |

`timings` 字段：`intent`、`route`、`search`、`dedup`、`rerank`、`postprocess`、`total`（单位 ms）。

### 示例响应

```json
{
  "answer": "甲状腺癌早期常见症状包括颈部无痛性肿块、声音嘶哑、吞咽不适等……",
  "source": [
    {
      "rank": 1,
      "source": 0.8231,
      "text": "问题:甲状腺癌早期有什么症状\n答案:……",
      "metadata": { "question": "甲状腺癌早期有什么症状", "id": 1024, "department": "肿瘤科", "db_name": "medical_oncology" }
    }
  ],
  "department": "肿瘤科",
  "route": { "ok": true, "dept": "肿瘤科", "db_name": "medical_oncology", "reason": "路由到正确的科室肿瘤科" },
  "timings": { "intent": 320.1, "route": 0.2, "search": 45.3, "dedup": 1.1, "rerank": 88.4, "postprocess": 0.3, "total": 455.4 }
}
```

### 固定提示语（`answer` 可能取值）

| 文案 | 触发条件 |
|---|---|
| `{reason}，请换个问法或先重建索引。` | 路由失败。`reason` 为 `意图没有命中任何科室` 或 `科室{科室名}对应的数据库不存在`（模板拼接，非单一固定句） |
| `未检索到相关文档，请换个问法或确认该科室索引已构建。` | 检索/去重后为空 |
| `文档中不存在` | 模型判定问题超出文档范围 |
| `未通过安全检查` | 命中敏感短语黑名单 |
| `未通过一致性检查` | 答案与上下文的字符 bigram 重叠率低于 0.15。**这是启发式文本一致性检查，不代表医学事实被核验** |

### curl 示例

```bash
curl -X POST http://127.0.0.1:8080/api/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"甲状腺癌早期常见症状有哪些？\"}"
```

---

## POST `/api/rebuild-index`

从 `medical_QA_data/` 重新构建全部科室向量库。

> ⚠️ **无鉴权**，且会**删除并重建**现有 collection。仅限本地/内网使用，切勿公网暴露。

### 请求体

无。

### 响应体

```json
{ "ok": true, "message": "索引构建完成，写入 milvus 1221343 条数据" }
```

### 失败

```json
{ "detail": "索引构建失败，请重试" }
```
（HTTP 500）

### curl 示例

```bash
curl -X POST http://127.0.0.1:8080/api/rebuild-index
```

---

## GET `/docs`

FastAPI 自动生成的 Swagger UI，可直接调试上述接口。

## GET `/openapi.json`

OpenAPI 规范。
