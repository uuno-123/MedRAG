// 默认走同域相对路径，由 Vite proxy 转发到后端 FastAPI，避免跨域 / localhost 问题
const API_BASE = import.meta.env.VITE_API_BASE ?? "";

async function postJson(path, body = {}) {
  let resp;
  try {
    resp = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (err) {
    throw new Error(
      `无法连接后端（${API_BASE || "当前站点"}${path}），请确认 api.py 已在 8080 端口启动`
    );
  }
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || "请求失败");
  }
  return data;
}

export function askQuestion(question) {
  return postJson("/api/ask", { question });
}

export function rebuildIndex() {
  return postJson("/api/rebuild-index");
}
