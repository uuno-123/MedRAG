<script setup>
import { computed, ref } from "vue";
import { askQuestion, rebuildIndex } from "./api.js";

const question = ref("");
const answer = ref("这里将展示模型回答。");
const sources = ref([]);
const timings = ref(null);
const statusText = ref("就绪");
const loading = ref(false);

const TIMING_STEPS = [
  { key: "intent", tag: "[intent]", label: "意图识别" },
  { key: "route", tag: "[route]", label: "元数据路由" },
  { key: "search", tag: "[search]", label: "内容检索" },
  { key: "dedup", tag: "[dedup]", label: "去重" },
  { key: "rerank", tag: "[rerank]", label: "交叉编码器重排" },
  { key: "postprocess", tag: "[post]", label: "生成后处理" },
];

const timingRows = computed(() => {
  if (!timings.value) return [];
  return TIMING_STEPS.map((step) => ({
    ...step,
    ms: Number(timings.value[step.key] ?? 0),
  }));
});

const totalMs = computed(() => {
  if (!timings.value) return null;
  if (timings.value.total != null) return Number(timings.value.total);
  return timingRows.value.reduce((sum, row) => sum + row.ms, 0);
});

function formatMs(ms) {
  if (ms == null || Number.isNaN(ms)) return "-";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${ms.toFixed(1)} ms`;
}

async function handleAsk() {
  const q = question.value.trim();
  if (!q) {
    alert("请输入问题");
    return;
  }

  loading.value = true;
  statusText.value = "检索与生成中...";
  answer.value = "正在回答...";
  sources.value = [];
  timings.value = null;

  try {
    const data = await askQuestion(q);
    answer.value = data.answer || "";
    // 后端字段为 source（数组）；兼容旧版 sources
    const rawSources = data.source ?? data.sources;
    sources.value = Array.isArray(rawSources) ? rawSources : [];
    timings.value = data.timings || null;
    const blocked = ["未通过安全检查", "未通过一致性检查", "文档中不存在"].includes(
      answer.value
    );
    statusText.value = blocked ? "完成（被后处理拦截或拒答）" : "完成";
  } catch (err) {
    answer.value = `错误: ${err.message}`;
    statusText.value = "失败";
  } finally {
    loading.value = false;
  }
}

async function handleRebuild() {
  loading.value = true;
  statusText.value = "重建索引中...";
  answer.value = "正在重建索引...";
  sources.value = [];
  timings.value = null;

  try {
    const data = await rebuildIndex();
    answer.value = data.message || "索引构建完成";
    statusText.value = "索引已更新";
  } catch (err) {
    answer.value = `重建失败: ${err.message}`;
    statusText.value = "重建失败";
  } finally {
    loading.value = false;
  }
}
</script>

<template>
  <div class="layout">
    <main class="workspace">
      <header class="page-header">
        <div class="page-header-text">
          <div class="brand-inline">AI 医疗问答</div>
        </div>
        <button
          class="btn btn-secondary"
          :disabled="loading"
          @click="handleRebuild"
        >
          重建索引
        </button>
      </header>

      <section class="card">
        <label class="input-label" for="questionInput">请输入你的医疗问题</label>
        <textarea
          id="questionInput"
          v-model="question"
          placeholder="例如：甲状腺癌早期常见症状有哪些？"
        />
        <div class="actions">
          <span class="status-chip">{{ statusText }}</span>
          <button
            class="btn btn-primary"
            :disabled="loading"
            @click="handleAsk"
          >
            提交问题
          </button>
        </div>
      </section>

      <section class="card card-grow">
        <h2>回答结果</h2>
        <pre>{{ answer }}</pre>
      </section>

      <section v-if="timingRows.length" class="card">
        <div class="timing-header">
          <h2>环节耗时</h2>
          <span class="timing-total">合计 {{ formatMs(totalMs) }}</span>
        </div>
        <div class="timing-list">
          <div
            v-for="row in timingRows"
            :key="row.key"
            class="timing-item"
          >
            <div class="timing-meta">
              <span class="timing-tag">{{ row.tag }}</span>
              <span class="timing-label">{{ row.label }}</span>
            </div>
            <span class="timing-value">{{ formatMs(row.ms) }}</span>
          </div>
        </div>
      </section>

      <section class="card">
        <h2>检索片段</h2>
        <div v-if="!sources.length" class="source-item">暂无检索片段。</div>
        <div
          v-for="item in sources"
          :key="item.rank"
          class="source-item"
        >
          #{{ item.rank }} (score={{ item.score ?? item.source ?? "N/A" }})
{{ item.text }}
        </div>
      </section>
    </main>
  </div>
</template>
