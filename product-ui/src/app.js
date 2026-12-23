import { createApiClient } from "./api/client.js";

const api = createApiClient();
const byId = (id) => document.getElementById(id);
const state = { file: null, previewUrl: null, capabilities: null, toastTimer: null };

const input = byId("videoInput");
const dropzone = byId("dropzone");

function showToast(message) {
  const toast = byId("toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => toast.classList.remove("show"), 3000);
}

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function chooseFile(file) {
  if (!file) return;
  const allowed = /\.(mp4|mov|mkv|avi)$/i.test(file.name) || file.type.startsWith("video/");
  if (!allowed) {
    showToast("请选择 MP4、MOV、MKV 或 AVI 视频文件");
    return;
  }
  state.file = file;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = URL.createObjectURL(file);
  const preview = byId("filePreview");
  preview.src = state.previewUrl;
  preview.load();
  byId("fileName").textContent = file.name;
  byId("fileMeta").textContent = `视频文件 · ${formatBytes(file.size)}`;
  dropzone.classList.add("hidden");
  byId("fileCard").classList.remove("hidden");
}

function clearFile() {
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  byId("filePreview").pause();
  byId("filePreview").removeAttribute("src");
  byId("filePreview").load();
  state.file = null;
  input.value = "";
  byId("fileCard").classList.add("hidden");
  dropzone.classList.remove("hidden");
}

function currentConfig() {
  return {
    preset: byId("presetSelect").value,
    stages: {
      quality: byId("stageQuality").checked,
      super_resolution: byId("stageSr").checked,
      face_enhancement: byId("stageFace").checked,
      caption: byId("stageCaption").checked,
    },
    caption: {
      max_frames: Number(byId("frameCount").value),
      max_new_tokens: Number(byId("maxTokens").value),
      language: byId("languageSelect").value,
    },
    face: {
      detector: byId("faceDetector").value,
      restorer: byId("faceRestorer").value,
      confidence_threshold: Number(byId("faceConfidence").value),
      fidelity: Number(byId("faceFidelity").value),
    },
  };
}

function updateSummary() {
  const frames = Number(byId("frameCount").value);
  const language = byId("languageSelect").value === "zh" ? "中文" : "English";
  byId("frameCountValue").textContent = `${frames} 帧`;
  byId("summaryFrames").textContent = `${frames} 帧抽样`;
  byId("summaryLang").textContent = language;
  byId("tokenValue").textContent = `${byId("maxTokens").value} tokens`;
  byId("faceConfidenceValue").textContent = Number(byId("faceConfidence").value).toFixed(2);
  byId("faceFidelityValue").textContent = Number(byId("faceFidelity").value).toFixed(2);
  const stageCount = ["stageQuality", "stageSr", "stageFace", "stageCaption"]
    .filter((id) => byId(id).checked).length;
  byId("summaryStages").textContent = `${stageCount} 个阶段`;
}

function syncFlowNodes() {
  const nodes = [...document.querySelectorAll(".flow-node[data-stage]")];
  const enabled = nodes.map((node) => byId(node.dataset.stage).checked);
  const activeIndex = enabled.lastIndexOf(true);
  nodes.forEach((node, index) => {
    node.classList.toggle("enabled", enabled[index]);
    node.classList.toggle("done", enabled[index] && index < activeIndex);
    node.classList.toggle("active", enabled[index] && index === activeIndex);
    node.setAttribute("aria-pressed", String(enabled[index]));
  });
  byId("faceConfig").hidden = !byId("stageFace").checked;
  document.querySelectorAll(".flow-link").forEach((link, index) => {
    link.classList.toggle("lit", enabled[index] && enabled[index + 1]);
  });
  updateSummary();
}

function applyPreset(value) {
  const captionOnly = value === "caption";
  byId("stageQuality").checked = !captionOnly;
  byId("stageSr").checked = !captionOnly;
  byId("stageFace").checked = false;
  byId("stageCaption").checked = true;
  syncFlowNodes();
  if (value === "paper") showToast("论文流程已展示在配置中；增强接口接入后才能提交");
}

async function checkApi() {
  const status = byId("connectionStatus");
  try {
    state.capabilities = await api.getCapabilities();
    status.classList.add("connected");
    byId("connectionText").textContent = "后端已连接";
    byId("bannerText").textContent = "后端已连接，可以提交处理任务。";
    byId("runButton").querySelector("span").textContent = "创建处理任务";
  } catch {
    state.capabilities = null;
    byId("connectionText").textContent = "后端未连接";
    byId("bannerText").textContent = "任务 API 尚未连接。你可以先选择视频和调整参数，接入后端后即可提交处理。";
  }
}

async function submitJob() {
  if (!state.file) {
    showToast("先选择一个视频文件");
    document.querySelector(".upload-panel").scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }
  if (!state.capabilities) {
    showToast("界面配置已就绪，任务 API 尚未接入，暂不能启动推理");
    return;
  }
  const button = byId("runButton");
  button.disabled = true;
  button.querySelector("span").textContent = "正在提交…";
  try {
    const job = await api.createJob({ file: state.file, config: currentConfig() });
    showToast(`任务已创建：${job.job_id}`);
  } catch (error) {
    showToast(error.message || "提交失败，请检查后端服务");
  } finally {
    button.disabled = false;
    button.querySelector("span").textContent = "创建处理任务";
  }
}

byId("browseButton").addEventListener("click", () => input.click());
dropzone.addEventListener("click", (event) => { if (event.target !== byId("browseButton")) input.click(); });
dropzone.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); input.click(); } });
input.addEventListener("change", () => chooseFile(input.files?.[0]));
byId("removeFile").addEventListener("click", clearFile);
for (const eventName of ["dragenter", "dragover"]) dropzone.addEventListener(eventName, (event) => { event.preventDefault(); dropzone.classList.add("dragover"); });
for (const eventName of ["dragleave", "drop"]) dropzone.addEventListener(eventName, (event) => { event.preventDefault(); dropzone.classList.remove("dragover"); });
dropzone.addEventListener("drop", (event) => chooseFile(event.dataTransfer.files?.[0]));
byId("frameCount").addEventListener("input", updateSummary);
byId("maxTokens").addEventListener("input", updateSummary);
byId("languageSelect").addEventListener("change", updateSummary);
byId("faceConfidence").addEventListener("input", updateSummary);
byId("faceFidelity").addEventListener("input", updateSummary);
byId("presetSelect").addEventListener("change", (event) => applyPreset(event.target.value));
byId("resetStages").addEventListener("click", () => { byId("presetSelect").value = "caption"; applyPreset("caption"); showToast("已恢复描述基线配置"); });
byId("runButton").addEventListener("click", submitJob);
document.querySelectorAll(".flow-node[data-stage]").forEach((node) => {
  node.addEventListener("click", () => {
    const stage = byId(node.dataset.stage);
    stage.checked = !stage.checked;
    syncFlowNodes();
    showToast(`${node.querySelector("small").textContent} 阶段已${stage.checked ? "启用" : "关闭"}`);
  });
});
for (const id of ["stageQuality", "stageSr", "stageFace", "stageCaption"]) {
  byId(id).addEventListener("change", syncFlowNodes);
}
byId("filePreview").parentElement.addEventListener("click", (event) => {
  if (event.target.closest(".remove-file")) return;
  const video = byId("filePreview");
  if (!video.src) return;
  if (video.paused) video.play().catch(() => {});
  else video.pause();
});
byId("dismissBanner").addEventListener("click", () => byId("previewBanner").remove());
byId("helpButton").addEventListener("click", () => showToast("本地视频实验台 · API 契约见 product-ui/contracts/api-v1.md"));
byId("viewJobs").addEventListener("click", () => showToast("任务记录将在任务 API 接入后启用"));

updateSummary();
syncFlowNodes();
checkApi();
