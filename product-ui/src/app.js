import { createApiClient } from "./api/client.js";

const api = createApiClient();
const byId = (id) => document.getElementById(id);

const TERMINAL_STATUSES = new Set(["succeeded", "failed", "cancelled"]);
const ACTIVE_STATUSES = new Set(["queued", "running"]);
const POLL_INTERVAL_MS = 1200;
const MAX_POLL_FAILURES = 5;
const SETTINGS_STORAGE_KEY = "lqvc.product-ui.settings.v1";
const TRACKING_SAMPLE_DEFAULT_MIGRATION_KEY = "lqvc.product-ui.tracking-sample-default.v2";
const KEYFRAME_DEFAULT_MIGRATION_KEY = "lqvc.product-ui.keyframe-default.v3";
const KEYFRAME_ENHANCEMENT_DEFAULT_MIGRATION_KEY = "lqvc.product-ui.keyframe-enhancement-default.v1";
const DEFAULT_VIDEO_TYPES = new Set(["mp4", "mov", "mkv", "avi"]);
const MIME_VIDEO_TYPES = new Map([
  ["video/mp4", "mp4"],
  ["video/quicktime", "mov"],
  ["video/x-matroska", "mkv"],
  ["video/x-msvideo", "avi"],
]);

const STAGE_CONTROLS = [
  ["stageSr", "super_resolution", "画质增强"],
  ["stageFace", "face_enhancement", "人脸复原"],
  ["stageCaption", "caption", "视频描述"],
  ["stageIdentity", "identity_tracking", "匿名轨迹"],
  ["stageKeyframePreview", "keyframe_preview", "关键帧预览"],
];

const PRESETS = {
  caption: { super_resolution: false, face_enhancement: false, caption: true, identity_tracking: false, keyframe_preview: false },
  enhance: { super_resolution: true, face_enhancement: true, caption: false, identity_tracking: false, keyframe_preview: false },
  full: { super_resolution: true, face_enhancement: true, caption: true, identity_tracking: false, keyframe_preview: false },
  keyframes: { super_resolution: true, face_enhancement: true, caption: false, identity_tracking: false, keyframe_preview: true },
};

const STATUS_LABELS = {
  queued: "排队中",
  running: "处理中",
  succeeded: "已完成",
  failed: "处理失败",
  cancelled: "已取消",
};

const JOB_FILTERS = {
  all: () => true,
  active: (job) => ACTIVE_STATUSES.has(job.status),
  succeeded: (job) => job.status === "succeeded",
  failed: (job) => job.status === "failed" || job.status === "cancelled",
};

const CONNECTION_COPY = {
  checking: { label: "正在检查接口", message: "正在连接本机处理服务…" },
  connected: { label: "后端已连接", message: "后端已连接，可以提交处理任务。" },
  offline: { label: "后端未连接", message: "任务 API 连接失败，请检查本机服务是否已启动。" },
};

const EMPTY_COPY = {
  defaultTitle: "还没有处理记录",
  defaultDesc: "选择一个视频，开始你的第一次分析",
  offlineTitle: "未能读取任务记录",
  offlineDesc: "请确认本机服务已启动，然后点击右上角的连接状态重新检测",
};

const state = {
  file: null,
  previewUrl: null,
  capabilities: null,
  toastTimer: null,
  clipDuration: 0,
  clipStart: 0,
  clipEnd: 0,
  playingSelection: false,
  stageAvailability: {},
  jobs: new Map(),
  jobOrder: [],
  results: new Map(),
  resultErrors: new Map(),
  expandedJobs: new Set(),
  loadingJobs: new Set(),
  trackedJobs: new Set(),
  filter: "all",
  search: "",
  jobsLoaded: false,
  checkingApi: false,
};

const input = byId("videoInput");
const dropzone = byId("dropzone");

function iconSvg(name) {
  return `<svg class="icon" aria-hidden="true"><use href="#${name}"></use></svg>`;
}

function showToast(message, type = "info") {
  const toast = byId("toast");
  toast.textContent = message;
  toast.dataset.type = type;
  toast.classList.add("show");
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => toast.classList.remove("show"), type === "error" ? 4500 : 3200);
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function clampNumber(value, min, max, fallback) {
  const number = Number(value);
  if (!Number.isFinite(number)) return fallback;
  return Math.min(max, Math.max(min, number));
}

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTime(seconds, milliseconds = true) {
  const safeSeconds = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  const totalMilliseconds = Math.round(safeSeconds * 1000);
  const hours = Math.floor(totalMilliseconds / 3_600_000);
  const minutes = Math.floor((totalMilliseconds % 3_600_000) / 60_000);
  const wholeSeconds = Math.floor((totalMilliseconds % 60_000) / 1000);
  const remainder = totalMilliseconds % 1000;
  const base = hours > 0
    ? `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(wholeSeconds).padStart(2, "0")}`
    : `${String(minutes).padStart(2, "0")}:${String(wholeSeconds).padStart(2, "0")}`;
  return milliseconds ? `${base}.${String(remainder).padStart(3, "0")}` : base;
}

function formatDateTime(value) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "本机会话任务";
  return date.toLocaleString("zh-CN", { hour12: false });
}

/* ------------------------------------------------------------------ 区间选择 */

function updatePlayhead() {
  const video = byId("clipPreview");
  const duration = state.clipDuration;
  if (!duration) return;
  const currentTime = Math.min(duration, Math.max(0, video.currentTime || 0));
  byId("clipPlayhead").style.left = `${(currentTime / duration) * 100}%`;
  byId("previewTime").textContent = formatTime(currentTime);
  if (state.playingSelection && currentTime >= state.clipEnd) {
    state.playingSelection = false;
    video.pause();
    video.currentTime = state.clipEnd;
    byId("playSelection").textContent = "▶ 播放选段";
  }
}

function updateClipSelection() {
  const duration = state.clipDuration;
  if (!duration) return;
  const start = Math.min(duration, Math.max(0, state.clipStart));
  const end = Math.min(duration, Math.max(start, state.clipEnd));
  state.clipStart = start;
  state.clipEnd = end;

  const startRange = byId("clipStartRange");
  const endRange = byId("clipEndRange");
  for (const range of [startRange, endRange]) {
    range.max = String(duration);
    range.step = "0.001";
  }
  startRange.value = String(start);
  endRange.value = String(end);
  byId("clipStartInput").max = String(duration);
  byId("clipEndInput").max = String(duration);
  if (document.activeElement !== byId("clipStartInput")) byId("clipStartInput").value = start.toFixed(3);
  if (document.activeElement !== byId("clipEndInput")) byId("clipEndInput").value = end.toFixed(3);

  const startPercent = (start / duration) * 100;
  const endPercent = (end / duration) * 100;
  byId("selectedTrack").style.left = `${startPercent}%`;
  byId("selectedTrack").style.width = `${Math.max(0, endPercent - startPercent)}%`;
  const selectedDuration = Math.max(0, end - start);
  byId("selectedRangeLabel").textContent =
    `${formatTime(start)} — ${formatTime(end)} · ${formatTime(selectedDuration)}`;
  byId("clipDuration").textContent = `全片 ${formatTime(duration, false)}`;
  byId("timelineDuration").textContent = formatTime(duration);
  updateSummary();
}

function loadClipMetadata() {
  const video = byId("clipPreview");
  if (!Number.isFinite(video.duration) || video.duration <= 0) {
    showToast("无法读取视频时长，请换一个本地视频文件", "error");
    return;
  }
  state.clipDuration = video.duration;
  state.clipStart = 0;
  state.clipEnd = video.duration;
  if (state.file) {
    byId("fileMeta").textContent = `视频文件 · ${formatBytes(state.file.size)} · 时长 ${formatTime(video.duration, false)}`;
  }
  byId("clipSelector").classList.remove("hidden");
  updateClipSelection();
  updatePlayhead();
}

function fileExtension(file) {
  const match = file.name.toLowerCase().match(/\.([a-z0-9]+)$/);
  return match?.[1] || MIME_VIDEO_TYPES.get(file.type.toLowerCase()) || "";
}

function fileIssue(file) {
  const advertisedTypes = state.capabilities?.limits?.supported_video_types;
  const allowedTypes = Array.isArray(advertisedTypes)
    ? new Set(advertisedTypes.map((type) => String(type).replace(/^\./, "").toLowerCase()))
    : DEFAULT_VIDEO_TYPES;
  const extension = fileExtension(file);
  if (!allowedTypes.has(extension)) {
    return `当前后端不支持 .${extension || "未知格式"} 视频`;
  }
  const maxBytes = state.capabilities?.limits?.max_upload_bytes;
  if (Number.isFinite(maxBytes) && maxBytes >= 0 && file.size > maxBytes) {
    return `视频超过后端上传上限（${formatBytes(maxBytes)}）`;
  }
  return null;
}

function chooseFile(file) {
  if (!file) return;
  const issue = fileIssue(file);
  if (issue) {
    input.value = "";
    showToast(issue, "error");
    return;
  }
  state.playingSelection = false;
  byId("clipPreview").pause();
  state.file = file;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = URL.createObjectURL(file);
  for (const videoId of ["filePreview", "clipPreview"]) {
    const video = byId(videoId);
    video.src = state.previewUrl;
    video.load();
  }
  byId("clipSelector").classList.add("hidden");
  state.clipDuration = 0;
  state.clipStart = 0;
  state.clipEnd = 0;
  updateSummary();
  byId("fileName").textContent = file.name;
  byId("fileName").title = file.name;
  byId("fileMeta").textContent = `视频文件 · ${formatBytes(file.size)}`;
  dropzone.classList.add("hidden");
  byId("fileCard").classList.remove("hidden");
}

function clearFile() {
  state.playingSelection = false;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  for (const videoId of ["filePreview", "clipPreview"]) {
    const video = byId(videoId);
    video.pause();
    video.removeAttribute("src");
    video.load();
  }
  byId("clipSelector").classList.add("hidden");
  state.clipDuration = 0;
  state.clipStart = 0;
  state.clipEnd = 0;
  updateSummary();
  state.file = null;
  input.value = "";
  byId("fileCard").classList.add("hidden");
  dropzone.classList.remove("hidden");
}

/* -------------------------------------------------------------- 配置与预设 */

function currentConfig() {
  return {
    preset: byId("presetSelect").value,
    stages: {
      super_resolution: byId("stageSr").checked,
      face_enhancement: byId("stageFace").checked,
      caption: byId("stageCaption").checked,
      identity_tracking: byId("stageIdentity").checked,
      keyframe_preview: byId("stageKeyframePreview").checked,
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
    tracking: {
      sample_every_frames: Number(byId("trackingSampleEveryFrames").value),
      relink_enabled: byId("trackingRelinkEnabled").checked,
      relink_max_gap_frames: Number(byId("trackingRelinkMaxGapFrames").value),
    },
    clip: {
      start_seconds: state.clipStart,
      end_seconds: state.clipEnd,
      single_frame: state.clipStart === state.clipEnd,
    },
  };
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(currentConfig()));
  } catch {
    // 浏览器禁用存储时，配置仅在本次会话内生效
  }
}

function loadSavedSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) {
      localStorage.setItem(TRACKING_SAMPLE_DEFAULT_MIGRATION_KEY, "done");
      localStorage.setItem(KEYFRAME_DEFAULT_MIGRATION_KEY, "done");
      localStorage.setItem(KEYFRAME_ENHANCEMENT_DEFAULT_MIGRATION_KEY, "done");
      return null;
    }
    const saved = JSON.parse(raw);
    if (!saved || typeof saved !== "object") return null;
    if (localStorage.getItem(TRACKING_SAMPLE_DEFAULT_MIGRATION_KEY) !== "done") {
      if (saved.tracking?.sample_every_frames === 1) {
        saved.tracking.sample_every_frames = 5;
        localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(saved));
      }
      localStorage.setItem(TRACKING_SAMPLE_DEFAULT_MIGRATION_KEY, "done");
    }
    if (localStorage.getItem(KEYFRAME_DEFAULT_MIGRATION_KEY) !== "done") {
      saved.preset = "keyframes";
      saved.stages = { ...PRESETS.keyframes };
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(saved));
      localStorage.setItem(KEYFRAME_DEFAULT_MIGRATION_KEY, "done");
    }
    if (localStorage.getItem(KEYFRAME_ENHANCEMENT_DEFAULT_MIGRATION_KEY) !== "done") {
      if (saved.preset === "keyframes" && saved.stages?.keyframe_preview
          && !saved.stages?.super_resolution && !saved.stages?.face_enhancement) {
        saved.stages.super_resolution = true;
        saved.stages.face_enhancement = true;
        localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(saved));
      }
      localStorage.setItem(KEYFRAME_ENHANCEMENT_DEFAULT_MIGRATION_KEY, "done");
    }
    return saved;
  } catch {
    return null;
  }
}

function setSelectValue(select, value, fallback) {
  const options = [...select.options].map((option) => option.value);
  select.value = options.includes(value) ? value : fallback;
}

function updateTrackingSampleHelp() {
  const help = byId("trackingSampleHelp");
  const messages = {
    1: "每个视频帧都检测，适合短视频精细检查；处理时间最长。",
    2: "25–30 FPS 视频约每 0.07–0.08 秒检测一次；适合快速转头或频繁遮挡，处理会更慢。",
    5: "均衡速度和连续性；25–30 FPS 视频约每 0.17–0.20 秒检测一次，适合大多数视频。",
    10: "25–30 FPS 视频约每 0.33–0.40 秒检测一次；画面稳定时更快，但可能漏掉短暂转头。",
  };
  help.textContent = messages[Number(byId("trackingSampleEveryFrames").value)] || messages[5];
}

function restoreSavedSettings() {
  const saved = loadSavedSettings();
  if (!saved) return;
  const stages = saved.stages || {};
  let adjusted = false;
  for (const [controlId, stageName] of STAGE_CONTROLS) {
    const control = byId(controlId);
    const wanted = Boolean(stages[stageName]);
    const allowed = !control.disabled && state.stageAvailability[controlId] !== false;
    control.checked = wanted && allowed;
    if (wanted && !allowed) adjusted = true;
  }
  const caption = saved.caption || {};
  byId("frameCount").value = String(Math.round(clampNumber(caption.max_frames, 4, 32, 16)));
  byId("maxTokens").value = String(Math.round(clampNumber(caption.max_new_tokens, 32, 192, 96) / 16) * 16);
  byId("languageSelect").value = caption.language === "en" ? "en" : "zh";
  const face = saved.face || {};
  setSelectValue(byId("faceDetector"), face.detector, "retinaface_resnet50");
  setSelectValue(byId("faceRestorer"), face.restorer, "codeformer");
  byId("faceConfidence").value = String(clampNumber(face.confidence_threshold, 0.3, 0.95, 0.65));
  byId("faceFidelity").value = String(clampNumber(face.fidelity, 0.3, 1, 0.7));
  const tracking = saved.tracking || {};
  const sampleEvery = Math.round(clampNumber(tracking.sample_every_frames, 1, 10, 5));
  setSelectValue(byId("trackingSampleEveryFrames"), String(sampleEvery), "5");
  updateTrackingSampleHelp();
  byId("trackingRelinkEnabled").checked = tracking.relink_enabled === true;
  byId("trackingRelinkMaxGapFrames").value = String(
    Math.round(clampNumber(tracking.relink_max_gap_frames, 49, 10000, 300)),
  );
  byId("trackingRelinkMaxGapFrames").disabled = !byId("trackingRelinkEnabled").checked;
  const presetSelect = byId("presetSelect");
  const savedPreset = typeof saved.preset === "string" && [...presetSelect.options].some((option) => option.value === saved.preset)
    ? saved.preset
    : "custom";
  presetSelect.value = adjusted ? "custom" : savedPreset;
  syncFlowNodes();
}

function applyPreset(value) {
  byId("presetSelect").value = value;
  const selection = PRESETS[value];
  if (selection) {
    const skipped = [];
    for (const [controlId, stageName, label] of STAGE_CONTROLS) {
      const control = byId(controlId);
      if (selection[stageName] && state.stageAvailability[controlId] === false) {
        control.checked = false;
        skipped.push(label);
      } else {
        control.checked = Boolean(selection[stageName]);
      }
    }
    if (skipped.length) {
      byId("presetSelect").value = "custom";
      showToast(`本机后端暂不可用，已跳过：${skipped.join("、")}`, "error");
    }
  }
  syncFlowNodes();
  saveSettings();
}

function resetToDefaults() {
  byId("frameCount").value = "16";
  byId("maxTokens").value = "96";
  byId("languageSelect").value = "zh";
  byId("faceDetector").value = "retinaface_resnet50";
  byId("faceRestorer").value = "codeformer";
  byId("faceConfidence").value = "0.65";
  byId("faceFidelity").value = "0.70";
  byId("trackingSampleEveryFrames").value = "5";
  updateTrackingSampleHelp();
  applyPreset("keyframes");
}

function applyCaptionAvailability(captionEnabled) {
  for (const id of ["frameCount", "maxTokens", "languageSelect"]) byId(id).disabled = !captionEnabled;
  byId("captionSettings").classList.toggle("is-disabled", !captionEnabled);
  byId("languageLine").classList.toggle("is-disabled", !captionEnabled);
}

function syncRangeFill(rangeInput) {
  const min = Number(rangeInput.min || 0);
  const max = Number(rangeInput.max || 100);
  const value = Number(rangeInput.value);
  const percent = max > min ? ((value - min) / (max - min)) * 100 : 0;
  rangeInput.style.setProperty("--range-pct", `${Math.max(0, Math.min(100, percent))}%`);
}

function updateSummary() {
  const captionEnabled = byId("stageCaption").checked;
  const frames = Number(byId("frameCount").value);
  const language = byId("languageSelect").value === "zh" ? "中文" : "English";
  for (const id of ["frameCount", "maxTokens", "faceConfidence", "faceFidelity"]) syncRangeFill(byId(id));
  byId("frameCountValue").textContent = `${frames} 帧`;
  byId("tokenValue").textContent = `${byId("maxTokens").value} tokens`;
  byId("faceConfidenceValue").textContent = Number(byId("faceConfidence").value).toFixed(2);
  byId("faceFidelityValue").textContent = Number(byId("faceFidelity").value).toFixed(2);
  byId("summaryFrames").textContent = `${frames} 帧抽样`;
  byId("summaryLang").textContent = language;
  byId("summaryFrames").hidden = !captionEnabled;
  byId("summaryLang").hidden = !captionEnabled;
  for (const separator of document.querySelectorAll(".run-summary .summary-sep")) {
    if (separator.dataset.sep) separator.hidden = !captionEnabled;
  }
  byId("summaryClip").textContent = state.clipDuration
    ? `${formatTime(state.clipStart, false)}–${formatTime(state.clipEnd, false)}`
    : "整段视频";
  const stageCount = STAGE_CONTROLS
    .filter(([controlId]) => byId(controlId).checked && !byId(controlId).disabled).length;
  byId("summaryStages").textContent = `${stageCount} 个阶段`;
}

function syncFlowNodes() {
  const nodes = [...document.querySelectorAll(".flow-node[data-stage]")];
  const enabled = STAGE_CONTROLS.map(([controlId]) => {
    const control = byId(controlId);
    const available = !control.disabled;
    control.closest(".stage-row").classList.toggle("is-on", control.checked && available);
    return control.checked && available;
  });
  const flowStageIndices = nodes.map((node) => STAGE_CONTROLS.findIndex(([controlId]) => controlId === node.dataset.stage));
  const activeIndex = flowStageIndices.reduce(
    (last, stageIndex, nodeIndex) => enabled[stageIndex] ? nodeIndex : last,
    -1,
  );
  nodes.forEach((node, index) => {
    const stageIndex = flowStageIndices[index];
    const isEnabled = enabled[stageIndex];
    node.disabled = byId(node.dataset.stage).disabled;
    node.classList.toggle("enabled", isEnabled);
    node.classList.toggle("done", isEnabled && index < activeIndex);
    node.classList.toggle("active", isEnabled && index === activeIndex);
    node.setAttribute("aria-pressed", String(isEnabled));
  });
  byId("faceConfig").hidden = !enabled[1];
  byId("identityTrackingConfig").hidden = !enabled[3];
  byId("trackingRelinkMaxGapFrames").disabled = !enabled[3] || !byId("trackingRelinkEnabled").checked;
  byId("keyframePreviewConfig").hidden = !enabled[4];
  document.querySelectorAll(".flow-link").forEach((link, index) => {
    link.classList.toggle("lit", enabled[index] && enabled[index + 1]);
  });
  applyCaptionAvailability(enabled[2]);
  updateSummary();
}

/* -------------------------------------------------------------- 结果对比视图 */

function showMediaUnavailable(media, message) {
  const pane = media.closest(".job-comparison-pane");
  if (!pane || pane.querySelector(".job-comparison-unavailable")) return;
  const placeholder = document.createElement("div");
  placeholder.className = "job-comparison-unavailable";
  placeholder.textContent = message;
  media.remove();
  pane.append(placeholder);
}

function createJobComparison(result, jobId) {
  if (!result.video_url || !result.source_video_url) return null;

  const syncGroup = `comparison-${jobId || "job"}`;
  const clip = result.clip || {};
  const start = Math.max(0, Number(clip.start_seconds) || 0);
  const end = Math.max(start, Number(clip.end_seconds) || start);
  const frameRate = Number(clip.fps);
  const frameDuration = Number.isFinite(frameRate) && frameRate > 0 ? 1 / frameRate : 0;
  const singleFrame = Boolean(clip.single_frame) || end <= start;
  const hasProcessedVideo = Boolean(result.video_url);

  const comparison = document.createElement("section");
  comparison.className = "job-comparison";
  comparison.setAttribute("aria-label", "原视频与处理后视频对比");

  const heading = document.createElement("div");
  heading.className = "job-comparison-heading";
  const title = document.createElement("strong");
  title.textContent = "处理效果对比";
  const range = document.createElement("span");
  range.textContent = singleFrame
    ? `单帧 · ${formatTime(start)}`
    : `${formatTime(start, false)} — ${formatTime(end, false)}`;
  heading.append(title, range);

  const grid = document.createElement("div");
  grid.className = "job-comparison-grid";
  const createPane = (label, className) => {
    const pane = document.createElement("figure");
    pane.className = `job-comparison-pane ${className}`;
    const caption = document.createElement("figcaption");
    caption.textContent = label;
    pane.append(caption);
    grid.append(pane);
    return pane;
  };
  const createVideoPane = ({ label, url, className }) => {
    const pane = createPane(label, className);
    const video = document.createElement("video");
    video.src = url;
    video.preload = "metadata";
    video.playsInline = true;
    video.controls = !singleFrame;
    video.dataset.syncGroup = syncGroup;
    video.setAttribute("aria-label", `${label}视频预览`);
    video.addEventListener("error", () => showMediaUnavailable(
      video,
      label === "原视频" ? "原视频预览加载失败，请检查源文件是否仍在本机。" : "处理后视频预览加载失败，可尝试下载结果文件。",
    ), { once: true });
    pane.append(video);
    return video;
  };

  const sourceVideo = createVideoPane({ label: "原视频", url: result.source_video_url, className: "source" });
  let processedVideo = null;
  if (hasProcessedVideo) {
    if (singleFrame && result.frame_url) {
      const pane = createPane("处理后", "processed");
      const frame = document.createElement("img");
      frame.className = "job-comparison-frame";
      frame.src = result.frame_url;
      frame.alt = "处理后的单帧画面";
      frame.loading = "lazy";
      frame.addEventListener("error", () => showMediaUnavailable(frame, "处理后单帧加载失败，可尝试下载结果文件。"), { once: true });
      pane.append(frame);
    } else {
      processedVideo = createVideoPane({ label: "处理后", url: result.video_url, className: "processed" });
    }
  } else {
    const pane = createPane("处理后", "processed unavailable");
    const placeholder = document.createElement("div");
    placeholder.className = "job-comparison-unavailable";
    const stages = result.stages || {};
    const enhancementEnabled = Boolean(stages.super_resolution || stages.face_enhancement);
    placeholder.textContent = enhancementEnabled
      ? "处理后视频暂不可用，请检查任务状态或处理日志。"
      : "本任务未开启画质增强或人脸增强，因此没有生成处理后视频。";
    pane.append(placeholder);
  }

  let syncingPlayback = false;
  let correctingSourceSeek = false;

  const sourceRangeEnd = () => {
    const videoDuration = Number.isFinite(sourceVideo.duration) ? sourceVideo.duration : end + frameDuration;
    return Math.max(start, Math.min(videoDuration, end + frameDuration));
  };
  const clampSourceTime = () => {
    if (correctingSourceSeek) return;
    const upperBound = sourceRangeEnd();
    const bounded = Math.min(upperBound, Math.max(start, sourceVideo.currentTime));
    if (Math.abs(sourceVideo.currentTime - bounded) > Math.max(0.004, Math.min(0.015, frameDuration / 4 || 0.01))) {
      correctingSourceSeek = true;
      sourceVideo.currentTime = bounded;
    }
  };

  sourceVideo.addEventListener("loadedmetadata", () => {
    sourceVideo.currentTime = Math.min(start, Math.max(0, sourceVideo.duration - 0.01));
  }, { once: true });
  if (processedVideo) {
    processedVideo.addEventListener("loadedmetadata", () => {
      const firstFrameOffset = singleFrame ? Math.min(0.02, Math.max(0, processedVideo.duration / 2)) : 0;
      processedVideo.currentTime = firstFrameOffset;
    }, { once: true });
  }

  if (processedVideo && !singleFrame) {
    const processedDuration = () => (Number.isFinite(processedVideo.duration) ? processedVideo.duration : 0);
    const syncTolerance = Math.max(0.01, Math.min(0.04, frameDuration ? frameDuration * 0.75 : 0.04));
    const syncPosition = (toVideo, mappedTime) => {
      if (!Number.isFinite(mappedTime) || !Number.isFinite(toVideo.duration)) return;
      const targetTime = Math.max(0, Math.min(toVideo.duration, mappedTime));
      if (Math.abs(toVideo.currentTime - targetTime) > syncTolerance) toVideo.currentTime = targetTime;
    };
    const syncProcessedFromSource = () => {
      const offset = Math.min(sourceRangeEnd() - start, Math.max(0, sourceVideo.currentTime - start));
      syncPosition(processedVideo, offset);
    };
    const syncSourceFromProcessed = () => {
      const target = Math.min(sourceRangeEnd(), start + Math.max(0, processedVideo.currentTime));
      syncPosition(sourceVideo, target);
    };

    sourceVideo.addEventListener("seeking", clampSourceTime);
    sourceVideo.addEventListener("seeked", () => {
      correctingSourceSeek = false;
      syncProcessedFromSource();
    });
    sourceVideo.addEventListener("timeupdate", () => {
      clampSourceTime();
      const upperBound = sourceRangeEnd();
      if (!sourceVideo.paused && sourceVideo.currentTime >= upperBound - Math.min(0.015, Math.max(0.004, frameDuration / 4))) {
        if (sourceVideo.currentTime > upperBound) sourceVideo.currentTime = upperBound;
        sourceVideo.pause();
        processedVideo.pause();
      }
      syncProcessedFromSource();
    });
    processedVideo.addEventListener("timeupdate", () => {
      syncSourceFromProcessed();
    });
    processedVideo.addEventListener("seeked", syncSourceFromProcessed);

    const mirrorPlayback = async (fromVideo, toVideo, shouldPlay) => {
      if (syncingPlayback) return;
      syncingPlayback = true;
      try {
        if (shouldPlay) {
          const fromIsSource = fromVideo === sourceVideo;
          if (fromIsSource) {
            let sourcePosition = Math.max(start, Math.min(sourceRangeEnd(), sourceVideo.currentTime));
            if (sourcePosition >= sourceRangeEnd() - Math.min(0.02, frameDuration / 2 || 0.01)) {
              sourcePosition = start;
              sourceVideo.currentTime = start;
              processedVideo.currentTime = 0;
            }
            if (Math.abs(sourceVideo.currentTime - sourcePosition) > syncTolerance) sourceVideo.currentTime = sourcePosition;
            const outputPosition = Math.max(0, Math.min(processedDuration(), sourcePosition - start));
            if (Math.abs(processedVideo.currentTime - outputPosition) > syncTolerance) processedVideo.currentTime = outputPosition;
          } else {
            let outputPosition = Math.max(0, Math.min(processedDuration(), processedVideo.currentTime));
            if (outputPosition >= processedDuration() - Math.min(0.02, frameDuration / 2 || 0.01)) {
              outputPosition = 0;
              processedVideo.currentTime = 0;
            }
            const sourcePosition = Math.min(sourceRangeEnd(), start + outputPosition);
            if (Math.abs(sourceVideo.currentTime - sourcePosition) > syncTolerance) sourceVideo.currentTime = sourcePosition;
          }
          await toVideo.play();
        } else {
          toVideo.pause();
        }
      } catch {
        // 浏览器阻止自动播放时，保留对比视图但不再联动播放
      } finally {
        syncingPlayback = false;
      }
    };
    for (const [fromVideo, toVideo] of [[sourceVideo, processedVideo], [processedVideo, sourceVideo]]) {
      fromVideo.addEventListener("play", () => void mirrorPlayback(fromVideo, toVideo, true));
      fromVideo.addEventListener("pause", () => void mirrorPlayback(fromVideo, toVideo, false));
    }
  }

  const hint = document.createElement("small");
  hint.className = "job-comparison-hint";
  hint.textContent = !hasProcessedVideo
    ? "启用超分辨率或人脸增强后，完成任务即可查看处理前后对比。"
    : singleFrame
      ? "原视频定位到所选时刻，右侧显示处理后的单帧。"
      : "播放或拖动任一侧，两侧会按所选区间同步对齐。";
  comparison.append(heading, grid, hint);
  return comparison;
}

/* ---------------------------------------------------------------- 任务记录 */

function jobStageName(stage, status = "") {
  const names = {
    queued: "等待处理",
    completed: "已完成",
    failed: "处理失败",
    cancelled: "已取消",
    "超分辨率增强": "超分增强中",
    "人脸复原": "人脸复原中",
    "视频描述": "正在生成描述",
    "SR 与 CodeFormer": "超分与人脸增强中",
    "增强与描述": "增强并生成描述中",
    "关键帧预览": "正在筛选并复原关键帧",
  };
  return names[stage] || (stage ? String(stage) : STATUS_LABELS[status] || "准备任务");
}

function describeClip(clip) {
  if (!clip) return "";
  const start = Math.max(0, Number(clip.start_seconds) || 0);
  const end = Math.max(start, Number(clip.end_seconds) || start);
  const fps = Number(clip.fps);
  const fpsText = Number.isFinite(fps) && fps > 0 ? ` · ${fps.toFixed(2)} fps` : "";
  const single = Boolean(clip.single_frame) || end <= start;
  return single ? `单帧 ${formatTime(start)}${fpsText}` : `区间 ${formatTime(start)} — ${formatTime(end)}${fpsText}`;
}

function safeBaseName(inputName) {
  const base = String(inputName || "video").replace(/\.[^.\\/]+$/, "").replace(/[\\/:*?"<>|]+/g, "_").trim();
  return base || "video";
}

function updateJobTags(card, result) {
  const container = card.querySelector(".job-tags");
  container.replaceChildren();
  const stages = result?.stages;
  if (!stages) return;
  const labels = {
    super_resolution: "超分增强",
    face_enhancement: "人脸复原",
    caption: "视频描述",
    identity_tracking: "匿名轨迹",
    keyframe_preview: "关键帧预览",
  };
  for (const [key, label] of Object.entries(labels)) {
    if (!stages[key]) continue;
    const tag = document.createElement("span");
    tag.className = "job-tag";
    tag.textContent = label;
    container.append(tag);
  }
}

function updateJobCard(job, card = byId(`job-${job.job_id}`)) {
  if (!card) return;
  const status = job.status || "queued";
  card.dataset.status = status;
  const name = card.querySelector(".job-name");
  name.textContent = job.input_name || "视频任务";
  name.title = job.input_name || "视频任务";
  card.querySelector(".job-time-text").textContent = job.created_at ? formatDateTime(job.created_at) : "本机会话任务";

  const statusElement = card.querySelector(".job-status");
  statusElement.textContent = STATUS_LABELS[status] || status;
  statusElement.dataset.state = status;

  const percent = Math.min(100, Math.max(0, Number(job.progress?.percent) || 0));
  const active = ACTIVE_STATUSES.has(status);
  const progress = card.querySelector(".job-progress");
  const indeterminate = active && job.progress?.indeterminate === true;
  progress.hidden = !active;
  progress.classList.toggle("is-indeterminate", indeterminate);
  progress.setAttribute("aria-valuetext", indeterminate ? "正在处理，百分比估算中" : `${percent}%`);
  if (indeterminate) {
    progress.removeAttribute("aria-valuenow");
    progress.querySelector("i").style.width = "38%";
  } else {
    progress.setAttribute("aria-valuenow", String(percent));
    progress.querySelector("i").style.width = `${percent}%`;
  }
  card.querySelector(".job-stage").textContent = indeterminate
    ? `${jobStageName(job.progress?.stage, status)} · 正在处理`
    : `${jobStageName(job.progress?.stage, status)} · ${percent}%`;

  const cancelButton = card.querySelector(".job-cancel");
  cancelButton.hidden = !active;
  cancelButton.disabled = false;

  const retryButton = card.querySelector(".job-retry");
  retryButton.hidden = !["failed", "cancelled"].includes(status);
  retryButton.disabled = false;

  const errorBox = card.querySelector(".job-error");
  errorBox.hidden = !job.error;
  errorBox.textContent = job.error || "";

  const hasResult = status === "succeeded" || Boolean(job.result_available);
  const expanded = state.expandedJobs.has(job.job_id);
  const toggle = card.querySelector(".job-toggle");
  toggle.hidden = !hasResult;
  toggle.setAttribute("aria-expanded", String(expanded));
  toggle.textContent = expanded ? "收起结果" : "查看结果";

  updateJobTags(card, state.results.get(job.job_id));
}

function buildJobCard(job) {
  const card = document.createElement("article");
  card.className = "job-card";
  card.id = `job-${job.job_id}`;
  card.innerHTML = `
    <div class="job-card-main">
      <div class="job-icon" aria-hidden="true">${iconSvg("i-film")}</div>
      <div class="job-card-body">
        <div class="job-card-head">
          <strong class="job-name"></strong>
          <span class="job-status"></span>
        </div>
        <div class="job-meta">
          <span class="job-time">${iconSvg("i-clock")}<span class="job-time-text"></span></span>
          <span class="job-stage"></span>
          <span class="job-tags"></span>
        </div>
        <div class="job-progress" role="progressbar" aria-label="任务进度" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><i></i></div>
        <div class="job-error" hidden></div>
        <div class="job-actions">
          <button class="btn btn-secondary job-toggle" type="button" aria-expanded="false" hidden></button>
          <button class="btn btn-ghost job-cancel" type="button">${iconSvg("i-x")}<span>取消任务</span></button>
          <button class="btn btn-ghost job-retry" type="button" hidden>${iconSvg("i-reset")}<span>重新运行</span></button>
        </div>
      </div>
    </div>
    <div class="job-result" hidden></div>`;
  const jobId = job.job_id;
  card.querySelector(".job-toggle").addEventListener("click", () => toggleJobExpanded(jobId));
  card.querySelector(".job-cancel").addEventListener("click", () => void cancelJob(jobId));
  card.querySelector(".job-retry").addEventListener("click", () => void retryJob(jobId));
  updateJobCard(job, card);
  return card;
}

function renderJobList() {
  const list = byId("jobList");
  list.replaceChildren();
  for (const jobId of state.jobOrder) {
    const job = state.jobs.get(jobId);
    if (job) list.append(buildJobCard(job));
  }
  for (const jobId of state.jobOrder) {
    if (state.expandedJobs.has(jobId)) refreshJobResult(jobId);
  }
}

function upsertJob(job) {
  if (!job || !job.job_id) return;
  const existing = state.jobs.get(job.job_id);
  state.jobs.set(job.job_id, job);
  if (!existing) {
    state.jobOrder.unshift(job.job_id);
    byId("jobList").prepend(buildJobCard(job));
  } else {
    updateJobCard(job);
  }
  updateJobToolbar();
  applyJobFilters();
}

function ingestJobs(jobs) {
  const sorted = jobs
    .filter((job) => job && job.job_id)
    .sort((a, b) => String(b.created_at || "").localeCompare(String(a.created_at || "")));
  state.jobs.clear();
  state.jobOrder = [];
  state.resultErrors.clear();
  for (const job of sorted) {
    state.jobs.set(job.job_id, job);
    state.jobOrder.push(job.job_id);
  }
  state.jobsLoaded = true;
  if (!sorted.length) setEmptyCopy(EMPTY_COPY.defaultTitle, EMPTY_COPY.defaultDesc);
  renderJobList();
  updateJobToolbar();
  applyJobFilters();
  for (const job of sorted) {
    if (ACTIVE_STATUSES.has(job.status)) void trackJob(job.job_id);
  }
}

function setEmptyCopy(title, description) {
  byId("emptyTitle").textContent = title;
  byId("emptyDesc").textContent = description;
}

function updateJobToolbar() {
  const counts = { all: 0, active: 0, succeeded: 0, failed: 0 };
  for (const job of state.jobs.values()) {
    counts.all += 1;
    if (ACTIVE_STATUSES.has(job.status)) counts.active += 1;
    else if (job.status === "succeeded") counts.succeeded += 1;
    else if (job.status === "failed" || job.status === "cancelled") counts.failed += 1;
  }
  for (const chip of document.querySelectorAll("[data-job-filter]")) {
    const filter = chip.dataset.jobFilter;
    const active = filter === state.filter;
    chip.classList.toggle("is-active", active);
    chip.setAttribute("aria-pressed", String(active));
    chip.querySelector(".filter-count").textContent = String(counts[filter] ?? 0);
  }
  byId("navJobCount").textContent = String(counts.all);
}

function applyJobFilters() {
  const query = state.search.trim().toLowerCase();
  const matches = JOB_FILTERS[state.filter] || JOB_FILTERS.all;
  let visible = 0;
  for (const jobId of state.jobOrder) {
    const card = byId(`job-${jobId}`);
    const job = state.jobs.get(jobId);
    if (!card || !job) continue;
    const matched = matches(job) && (!query || String(job.input_name || "").toLowerCase().includes(query));
    card.classList.toggle("hidden", !matched);
    if (matched) visible += 1;
  }
  const total = state.jobOrder.length;
  byId("jobSkeletons").classList.toggle("hidden", state.jobsLoaded);
  byId("jobToolbar").classList.toggle("hidden", !state.jobsLoaded || total === 0);
  byId("jobList").classList.toggle("hidden", !state.jobsLoaded || visible === 0);
  byId("emptyState").classList.toggle("hidden", !state.jobsLoaded || total > 0);
  byId("jobFilterEmpty").classList.toggle("hidden", !(state.jobsLoaded && total > 0 && visible === 0));
}

function toggleJobExpanded(jobId, force) {
  const card = byId(`job-${jobId}`);
  const job = state.jobs.get(jobId);
  if (!card || !job) return;
  const expand = typeof force === "boolean" ? force : !state.expandedJobs.has(jobId);
  const resultBox = card.querySelector(".job-result");
  if (expand) {
    state.expandedJobs.add(jobId);
    card.classList.add("is-expanded");
    resultBox.hidden = false;
    if (state.results.has(jobId) || state.resultErrors.has(jobId)) refreshJobResult(jobId);
    else void loadJobResult(jobId);
  } else {
    state.expandedJobs.delete(jobId);
    card.classList.remove("is-expanded");
    resultBox.hidden = true;
    resultBox.querySelectorAll("video").forEach((video) => video.pause());
  }
  const toggle = card.querySelector(".job-toggle");
  toggle.setAttribute("aria-expanded", String(expand));
  toggle.textContent = expand ? "收起结果" : "查看结果";
}

async function loadJobResult(jobId) {
  if (state.loadingJobs.has(jobId)) return;
  state.loadingJobs.add(jobId);
  state.resultErrors.delete(jobId);
  if (state.expandedJobs.has(jobId)) refreshJobResult(jobId);
  try {
    const result = await api.getJobResult(jobId);
    state.results.set(jobId, result);
  } catch (error) {
    state.resultErrors.set(jobId, error?.message || "读取任务结果失败");
  } finally {
    state.loadingJobs.delete(jobId);
  }
  const card = byId(`job-${jobId}`);
  if (card && state.results.has(jobId)) updateJobTags(card, state.results.get(jobId));
  if (state.expandedJobs.has(jobId)) refreshJobResult(jobId);
}

function createCaptionBlock(caption, result) {
  const section = document.createElement("section");
  section.className = "job-caption";
  const header = document.createElement("header");
  header.className = "job-caption-head";
  const label = document.createElement("span");
  label.className = "job-caption-label";
  label.innerHTML = `${iconSvg("i-caption")}<span>视频描述</span>`;
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "btn btn-ghost btn-small job-caption-copy";
  copy.innerHTML = `${iconSvg("i-copy")}<span>复制描述</span>`;
  let resetTimer = null;
  copy.addEventListener("click", async () => {
    const copied = await copyText(caption);
    if (!copied) {
      showToast("复制失败，请手动选择文本复制", "error");
      return;
    }
    copy.innerHTML = `${iconSvg("i-check")}<span>已复制</span>`;
    showToast("视频描述已复制到剪贴板", "success");
    clearTimeout(resetTimer);
    resetTimer = setTimeout(() => {
      copy.innerHTML = `${iconSvg("i-copy")}<span>复制描述</span>`;
    }, 1800);
  });
  header.append(label, copy);
  const source = document.createElement("small");
  source.className = "job-caption-source";
  if (result.caption_input_mode === "keyframes") {
    source.textContent = `基于 ${Number(result.caption_frame_count) || 0} 张代表关键帧按时间顺序描述`;
  } else {
    source.textContent = "基于所选视频区间抽取的画面描述";
  }
  const text = document.createElement("p");
  text.textContent = caption;
  section.append(header, source, text);
  return section;
}

async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // 回退到 execCommand 方式
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.append(area);
    area.select();
    const copied = document.execCommand("copy");
    area.remove();
    return copied;
  } catch {
    return false;
  }
}

function createResultActions(job, result) {
  const clip = result.clip || {};
  const start = Math.max(0, Number(clip.start_seconds) || 0);
  const end = Math.max(start, Number(clip.end_seconds) || start);
  const singleFrame = Boolean(clip.single_frame) || end <= start;
  if (!result.video_url && !result.clip) return null;
  const actions = document.createElement("div");
  actions.className = "job-result-actions";
  if (result.video_url) {
    const download = document.createElement("a");
    download.className = "btn btn-primary";
    download.href = result.video_url;
    download.download = `${safeBaseName(job.input_name)}_enhanced.mp4`;
    download.innerHTML = `${iconSvg("i-download")}<span>下载处理后的视频</span>`;
    actions.append(download);
    if (singleFrame && result.frame_url) {
      const frame = document.createElement("a");
      frame.className = "btn btn-ghost";
      frame.href = result.frame_url;
      frame.download = `${safeBaseName(job.input_name)}_frame.png`;
      frame.innerHTML = `${iconSvg("i-download")}<span>下载单帧 PNG</span>`;
      actions.append(frame);
    }
  }
  const meta = document.createElement("span");
  meta.className = "job-result-meta";
  meta.textContent = describeClip(result.clip);
  if (meta.textContent) actions.append(meta);
  return actions.childElementCount ? actions : null;
}

function createIdentityResult(result) {
  const identity = result.identity_tracking;
  if (!identity?.available) return null;
  const section = document.createElement("section");
  section.className = "identity-result";
  section.setAttribute("aria-label", "匿名人脸轨迹结果");
  const title = document.createElement("strong");
  title.textContent = "匿名人脸轨迹结果";
  const stats = document.createElement("p");
  const number = (value) => Number.isFinite(Number(value)) ? Number(value) : 0;
  stats.textContent = `处理 ${number(identity.frames_processed)} 帧 · ${number(identity.tracks_observed)} 条轨迹 · ${number(identity.detections_total)} 次人脸检测 · ${number(identity.reconnections)} 次重连`;
  const note = document.createElement("small");
  note.textContent = "编号只表示当前视频内的轨迹关联，不代表姓名或真实身份判断；关联参数未用项目标注集校准。";
  const downloads = document.createElement("div");
  downloads.className = "identity-result-actions";
  for (const [url, label, suffix] of [
    [identity.tracks_url, "下载逐帧轨迹 JSONL", "tracks"],
    [identity.summary_url, "下载轨迹汇总 JSONL", "summary"],
  ]) {
    if (!url) continue;
    const link = document.createElement("a");
    link.className = "btn btn-ghost btn-small";
    link.href = url;
    link.download = `${safeBaseName(result.job_id)}_identity_${suffix}.jsonl`;
    link.textContent = label;
    downloads.append(link);
  }
  section.append(title, stats, note, downloads);
  return section;
}

function displayTrackNumber(trackId) {
  const match = String(trackId || "").match(/(\d+)$/);
  return match ? String(Number(match[1])) : String(trackId || "?");
}

function createFaceMarkerOverlay(item) {
  const frameWidth = Number(item.frame_width);
  const frameHeight = Number(item.frame_height);
  if (!Number.isFinite(frameWidth) || frameWidth <= 0 || !Number.isFinite(frameHeight) || frameHeight <= 0) {
    return null;
  }

  const faces = Array.isArray(item.frame_faces) && item.frame_faces.length
    ? item.frame_faces
    : (Array.isArray(item.bbox_xyxy)
      ? [{ track_id: item.track_id, bbox_xyxy: item.bbox_xyxy }]
      : []);
  if (!faces.length) return null;

  const svgNs = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNs, "svg");
  svg.classList.add("keyframe-face-overlay");
  svg.setAttribute("viewBox", `0 0 ${frameWidth} ${frameHeight}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  svg.setAttribute("aria-hidden", "true");

  const colors = ["#9fe8ca", "#f5c879", "#91c9fa", "#ed9be1", "#f28e7e", "#b8a2ff"];
  const fontSize = Math.max(10, Math.min(30, frameHeight * 0.04));
  const labelHeight = fontSize * 1.25;
  const padding = fontSize * 0.3;
  const strokeWidth = Math.max(1, Math.min(4, frameHeight * 0.0035));

  faces.forEach((face, index) => {
    const coords = Array.isArray(face.bbox_xyxy) ? face.bbox_xyxy.map(Number) : [];
    if (coords.length < 4 || !coords.slice(0, 4).every(Number.isFinite)) return;
    const x1 = Math.max(0, Math.min(frameWidth, coords[0]));
    const y1 = Math.max(0, Math.min(frameHeight, coords[1]));
    const x2 = Math.max(0, Math.min(frameWidth, coords[2]));
    const y2 = Math.max(0, Math.min(frameHeight, coords[3]));
    if (x2 <= x1 || y2 <= y1) return;

    const trackId = face.track_id || item.track_id;
    const numberMatch = String(trackId || "").match(/(\d+)$/);
    const number = displayTrackNumber(trackId);
    const colorIndex = numberMatch ? Math.max(0, Number(numberMatch[1]) - 1) : index;
    const color = colors[colorIndex % colors.length];
    const label = `人物 ${number}`;
    const labelWidth = label.length * fontSize * 0.62 + padding * 2;
    const labelY = y1 >= labelHeight ? y1 - labelHeight : y1;

    const box = document.createElementNS(svgNs, "rect");
    box.setAttribute("x", String(x1));
    box.setAttribute("y", String(y1));
    box.setAttribute("width", String(x2 - x1));
    box.setAttribute("height", String(y2 - y1));
    box.setAttribute("fill", "none");
    box.setAttribute("stroke", color);
    box.setAttribute("stroke-width", String(strokeWidth));
    svg.append(box);

    const labelBackground = document.createElementNS(svgNs, "rect");
    labelBackground.setAttribute("x", String(x1));
    labelBackground.setAttribute("y", String(labelY));
    labelBackground.setAttribute("width", String(labelWidth));
    labelBackground.setAttribute("height", String(labelHeight));
    labelBackground.setAttribute("rx", String(fontSize * 0.12));
    labelBackground.setAttribute("fill", color);
    svg.append(labelBackground);

    const labelText = document.createElementNS(svgNs, "text");
    labelText.setAttribute("x", String(x1 + padding));
    labelText.setAttribute("y", String(labelY + fontSize));
    labelText.setAttribute("font-size", String(fontSize));
    labelText.setAttribute("font-family", "sans-serif");
    labelText.setAttribute("font-weight", "500");
    labelText.setAttribute("fill", "#101010");
    labelText.textContent = label;
    svg.append(labelText);
  });

  return svg;
}

function refreshKeyframeFaceMarkers(item) {
  for (const stage of item._faceMarkerStages || []) {
    stage.querySelector(".keyframe-face-overlay")?.remove();
    const overlay = createFaceMarkerOverlay(item);
    if (overlay) stage.append(overlay);
  }
}

function createKeyframeImage(item, url, alt, expanded = false) {
  const stage = document.createElement("span");
  stage.className = expanded
    ? "keyframe-image-stage keyframe-compare-image-stage"
    : "keyframe-image-stage";
  if (!Array.isArray(item._faceMarkerStages)) item._faceMarkerStages = [];
  item._faceMarkerStages.push(stage);
  const image = document.createElement("img");
  image.alt = alt;
  image.loading = expanded ? "eager" : "lazy";
  image.addEventListener("load", () => {
    if (url !== item.original_url || (Number(item.frame_width) > 0 && Number(item.frame_height) > 0)) return;
    item.frame_width = image.naturalWidth;
    item.frame_height = image.naturalHeight;
    refreshKeyframeFaceMarkers(item);
  });
  image.src = url;
  stage.append(image);
  const overlay = createFaceMarkerOverlay(item);
  if (overlay) stage.append(overlay);
  return stage;
}

function createKeyframeResult(result) {
  const preview = result.keyframe_preview;
  if (!preview?.available) return null;
  const restoration = preview.restoration || (
    result.stages?.super_resolution || result.stages?.face_enhancement
      ? result.stages
      : { super_resolution: true, face_enhancement: true }
  );
  const hasRestoration = Boolean(restoration.super_resolution || restoration.face_enhancement);
  const restoredLabel = restoration.super_resolution && restoration.face_enhancement
    ? "增强后"
    : (restoration.super_resolution ? "超分后" : "人脸复原后");
  const section = document.createElement("section");
  section.className = "keyframe-result";
  section.setAttribute("aria-label", "关键帧预览结果");
  const title = document.createElement("strong");
  title.textContent = "关键帧预览";
  const stats = document.createElement("p");
  stats.textContent = `从 ${Number(preview.tracks_observed) || 0} 条匿名轨迹中选出 ${Number(preview.selected_count) || 0} 张代表帧`;
  const note = document.createElement("small");
  note.textContent = preview.note || "角度提示为关键点估算；这些静帧用于快速对比复原效果。";
  const zoomHint = document.createElement("small");
  zoomHint.className = "keyframe-zoom-hint";
  zoomHint.textContent = hasRestoration
    ? "彩框标出本帧人物编号；点击图片可放大对比原图与处理结果"
    : "彩框标出本帧人物编号；点击图片可放大查看入选关键帧";
  section.append(title, stats, note, zoomHint);
  if (!preview.keyframes?.length) {
    const empty = document.createElement("p");
    empty.className = "keyframe-empty";
    empty.textContent = "所选区间没有检测到可用人脸。";
    section.append(empty);
    return section;
  }
  const grid = document.createElement("div");
  grid.className = "keyframe-grid";
  for (const item of preview.keyframes) {
    const markedItem = {
      ...item,
      frame_width: item.frame_width || preview.frame_width,
      frame_height: item.frame_height || preview.frame_height,
      has_restoration: hasRestoration,
      restored_label: restoredLabel,
    };
    const card = document.createElement("article");
    card.className = "keyframe-card";
    const heading = document.createElement("header");
    const identity = document.createElement("strong");
    identity.textContent = `人物 ${displayTrackNumber(item.track_id)}`;
    const reason = document.createElement("span");
    reason.textContent = item.selected_for || "代表帧";
    heading.append(identity, reason);
    const metadata = document.createElement("p");
    const time = Number(markedItem.timestamp_sec);
    metadata.textContent = `${Number.isFinite(time) ? formatTime(time) : "时间未知"} · ${markedItem.pose_hint || "角度未知"} · 清晰度参考 ${Number(markedItem.sharpness_reference || 0).toFixed(1)}`;
    const images = document.createElement("div");
    images.className = "keyframe-images";
    const imageEntries = hasRestoration
      ? [[markedItem.original_url, "原图"], [markedItem.enhanced_url, restoredLabel]]
      : [[markedItem.original_url, "入选关键帧"]];
    for (const [url, label] of imageEntries) {
      if (!url) continue;
      const figure = document.createElement("figure");
      const zoomButton = document.createElement("button");
      zoomButton.className = "keyframe-image-zoom";
      zoomButton.type = "button";
      zoomButton.setAttribute("aria-label", hasRestoration
        ? `放大对比人物 ${displayTrackNumber(item.track_id)} 的原图与处理结果`
        : `放大查看人物 ${displayTrackNumber(item.track_id)} 的入选关键帧`);
      zoomButton.addEventListener("click", () => openKeyframeComparison(markedItem));
      const caption = document.createElement("figcaption");
      caption.textContent = label;
      zoomButton.append(createKeyframeImage(markedItem, url, `人物 ${displayTrackNumber(item.track_id)} ${label}`));
      figure.append(zoomButton, caption);
      images.append(figure);
    }
    card.append(heading, metadata, images);
    grid.append(card);
  }
  section.append(grid);
  return section;
}

function openKeyframeComparison(item) {
  const dialog = byId("keyframeCompareDialog");
  const title = byId("keyframeCompareTitle");
  const metadata = byId("keyframeCompareMeta");
  const images = byId("keyframeCompareImages");
  const time = Number(item.timestamp_sec);
  title.textContent = `人物 ${displayTrackNumber(item.track_id)} · ${item.has_restoration === false ? "关键帧查看" : "关键帧对比"}`;
  metadata.textContent = `${Number.isFinite(time) ? formatTime(time) : "时间未知"} · ${item.pose_hint || "角度未知"}`;
  images.replaceChildren();

  const imageEntries = item.has_restoration === false
    ? [[item.original_url, "入选关键帧"]]
    : [[item.original_url, "原图"], [item.enhanced_url, item.restored_label || "增强后"]];
  for (const [url, label] of imageEntries) {
    if (!url) continue;
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    caption.textContent = label;
    figure.append(createKeyframeImage(item, url, `人物 ${displayTrackNumber(item.track_id)} ${label}`, true), caption);
    images.append(figure);
  }

  if (typeof dialog.showModal === "function") {
    if (!dialog.open) dialog.showModal();
  } else {
    dialog.setAttribute("open", "");
  }
}

function refreshJobResult(jobId) {
  const card = byId(`job-${jobId}`);
  const job = state.jobs.get(jobId);
  if (!card || !job) return;
  const resultBox = card.querySelector(".job-result");
  resultBox.querySelectorAll("video").forEach((video) => video.pause());

  const result = state.results.get(jobId);
  const errorMessage = state.resultErrors.get(jobId);

  if (!result && state.loadingJobs.has(jobId)) {
    const loading = document.createElement("div");
    loading.className = "result-loading";
    loading.setAttribute("role", "status");
    loading.innerHTML = `<span class="spinner" aria-hidden="true"></span>正在加载结果…`;
    resultBox.replaceChildren(loading);
    return;
  }

  if (!result && errorMessage) {
    const box = document.createElement("div");
    box.className = "result-error";
    box.innerHTML = `<span class="result-error-icon" aria-hidden="true">${iconSvg("i-alert")}</span>`;
    const text = document.createElement("span");
    text.textContent = errorMessage;
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "btn btn-ghost btn-small";
    retry.textContent = "重试加载";
    retry.addEventListener("click", () => void loadJobResult(jobId));
    box.append(text, retry);
    resultBox.replaceChildren(box);
    return;
  }

  if (!result) {
    resultBox.replaceChildren();
    return;
  }

  const content = document.createDocumentFragment();
  const comparison = createJobComparison(result, jobId);
  if (comparison) content.append(comparison);
  if (result.caption) content.append(createCaptionBlock(result.caption, result));
  const identityBlock = createIdentityResult(result);
  if (identityBlock) content.append(identityBlock);
  const keyframeBlock = createKeyframeResult(result);
  if (keyframeBlock) content.append(keyframeBlock);
  const actions = createResultActions(job, result);
  if (actions) content.append(actions);
  if (!content.childNodes.length) {
    const empty = document.createElement("p");
    empty.className = "result-empty";
    empty.textContent = "任务已完成，但本机没有可预览或下载的结果文件。";
    content.append(empty);
  }
  resultBox.replaceChildren(content);
}

async function trackJob(jobId, { autoOpen = false } = {}) {
  if (state.trackedJobs.has(jobId)) return;
  state.trackedJobs.add(jobId);
  let failures = 0;
  let retryToastShown = false;
  try {
    while (true) {
      let job;
      try {
        job = await api.getJob(jobId);
        failures = 0;
      } catch (error) {
        failures += 1;
        if (failures >= MAX_POLL_FAILURES) {
          showToast(error?.message || "读取任务状态失败，已停止刷新", "error");
          return;
        }
        if (!retryToastShown) {
          retryToastShown = true;
          showToast("读取任务状态暂时失败，正在自动重试…", "error");
        }
        await delay(POLL_INTERVAL_MS * failures);
        continue;
      }
      upsertJob(job);
      if (TERMINAL_STATUSES.has(job.status)) {
        const hasResult = job.status === "succeeded" || Boolean(job.result_available);
        if (hasResult) {
          if (autoOpen && !state.expandedJobs.has(jobId)) toggleJobExpanded(jobId, true);
          else if (state.expandedJobs.has(jobId)) void loadJobResult(jobId);
        }
        return;
      }
      await delay(POLL_INTERVAL_MS);
    }
  } finally {
    state.trackedJobs.delete(jobId);
  }
}

async function cancelJob(jobId) {
  const button = byId(`job-${jobId}`)?.querySelector(".job-cancel");
  if (button) button.disabled = true;
  try {
    upsertJob(await api.cancelJob(jobId));
    showToast("已请求取消任务", "success");
  } catch (error) {
    showToast(error?.message || "取消任务失败", "error");
    if (button) button.disabled = false;
  }
}

async function retryJob(jobId) {
  const button = byId(`job-${jobId}`)?.querySelector(".job-retry");
  if (button) button.disabled = true;
  try {
    const retry = await api.retryJob(jobId);
    upsertJob(retry);
    const original = state.jobs.get(jobId);
    if (original) updateJobCard(original);
    showToast("已创建重试任务，原记录已保留", "success");
    void trackJob(retry.job_id, { autoOpen: true });
  } catch (error) {
    showToast(error?.message || "重新运行失败", "error");
    if (button) button.disabled = false;
  }
}

/* ---------------------------------------------------------------- 连接与提交 */

function setConnection(mode, { message, detail } = {}) {
  const pill = byId("connectionStatus");
  pill.classList.remove("connected", "checking", "offline");
  pill.classList.add(mode);
  const copy = CONNECTION_COPY[mode] || CONNECTION_COPY.checking;
  byId("connectionText").textContent = copy.label;
  pill.title = detail || copy.message;
  const banner = byId("previewBanner");
  if (banner) {
    banner.classList.toggle("is-checking", mode === "checking");
    banner.classList.toggle("is-error", mode === "offline");
  }
  const bannerText = byId("bannerText");
  if (bannerText) bannerText.textContent = message || copy.message;
  byId("retryConnection").classList.toggle("hidden", mode !== "offline");
}

function setRunState(text, mode = "ready") {
  byId("runStateLabel").textContent = text;
  document.querySelector(".run-card").dataset.state = mode;
}

function applyCapabilities(capabilities) {
  for (const [controlId, stageName] of STAGE_CONTROLS) {
    const control = byId(controlId);
    const row = control.closest(".stage-row");
    const status = row.querySelector(".stage-status");
    const available = capabilities.stages?.[stageName]?.available === true;
    state.stageAvailability[controlId] = available;
    control.disabled = !available;
    row.classList.toggle("is-unavailable", !available);
    if (!available) control.checked = false;
    status.classList.remove("is-pending");
    status.classList.toggle("is-ready", available);
    status.classList.toggle("is-off", !available);
    status.textContent = available ? "后端已就绪" : "后端不可用";
  }
  const device = String(capabilities.device || "unknown").toLowerCase();
  const isCuda = device.startsWith("cuda");
  byId("deviceDescription").textContent = `本机后端目标设备：${device === "unknown" ? "未报告" : device.toUpperCase()}`;
  const devicePill = byId("devicePill");
  devicePill.textContent = isCuda ? "GPU · CUDA" : device === "unknown" ? "未知" : "CPU 配置";
  devicePill.classList.toggle("is-gpu", isCuda);
  const modelDot = byId("modelDot");
  const captionReady = capabilities.stages?.caption?.available === true;
  modelDot.classList.toggle("is-ready", captionReady);
  modelDot.classList.toggle("is-off", !captionReady);
  modelDot.title = captionReady ? "描述模型已就绪" : "描述模型不可用";
  syncFlowNodes();
}

function restoreOfflineStageState() {
  for (const [controlId] of STAGE_CONTROLS) {
    const control = byId(controlId);
    control.disabled = false;
    state.stageAvailability[controlId] = null;
    const row = control.closest(".stage-row");
    row.classList.remove("is-unavailable");
    const status = row.querySelector(".stage-status");
    status.classList.remove("is-ready", "is-off");
    status.classList.add("is-pending");
    status.textContent = "等待后端";
  }
  byId("deviceDescription").textContent = "等待本机后端连接";
  const devicePill = byId("devicePill");
  devicePill.textContent = "未连接";
  devicePill.classList.remove("is-gpu");
  const modelDot = byId("modelDot");
  modelDot.classList.remove("is-ready", "is-off");
  modelDot.title = "描述模型状态";
  syncFlowNodes();
}

async function checkApi() {
  if (state.checkingApi) return;
  state.checkingApi = true;
  const pill = byId("connectionStatus");
  pill.disabled = true;
  setConnection("checking");
  setRunState("正在检查后端", "checking");
  try {
    const capabilities = await api.getCapabilities();
    if (!capabilities || capabilities.service_status !== "ready") throw new Error("推理后端尚未就绪");
    state.capabilities = capabilities;
    applyCapabilities(capabilities);
    restoreSavedSettings();
    const device = String(capabilities.device || "").toLowerCase();
    setConnection("connected", {
      message: `后端已连接（${device ? device.toUpperCase() : "未知设备"}），可以提交处理任务。`,
      detail: `API v${capabilities.api_version || "1"} · 设备 ${device || "unknown"} · 点击重新检测`,
    });
    setRunState("准备就绪", "ready");
    const recent = await api.listJobs();
    ingestJobs(Array.isArray(recent?.jobs) ? recent.jobs : []);
  } catch (error) {
    state.capabilities = null;
    restoreOfflineStageState();
    setConnection("offline", {
      message: error?.message ? `任务 API 连接失败：${error.message}` : CONNECTION_COPY.offline.message,
      detail: "点击重新检测后端连接",
    });
    setRunState("后端未连接", "offline");
    state.jobsLoaded = true;
    if (state.jobOrder.length === 0) setEmptyCopy(EMPTY_COPY.offlineTitle, EMPTY_COPY.offlineDesc);
    applyJobFilters();
  } finally {
    pill.disabled = false;
    state.checkingApi = false;
  }
}

async function submitJob() {
  if (!state.file) {
    showToast("先选择一个视频文件", "error");
    document.querySelector(".upload-panel").scrollIntoView({ behavior: "smooth", block: "center" });
    return;
  }
  if (!state.capabilities) {
    showToast("本机后端未连接，请先启动产品服务后再提交任务", "error");
    return;
  }
  const issue = fileIssue(state.file);
  if (issue) {
    showToast(issue, "error");
    return;
  }
  if (!state.clipDuration) {
    showToast("视频时长仍在读取，请稍后再提交", "error");
    return;
  }
  const config = currentConfig();
  if (!Object.values(config.stages).some(Boolean)) {
    showToast("至少选择一个可用处理阶段", "error");
    return;
  }
  const button = byId("runButton");
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  button.querySelector("span").textContent = "正在提交…";
  setRunState("正在提交任务…", "checking");
  try {
    const job = await api.createJob({ file: state.file, config });
    upsertJob(job);
    showToast("任务已进入本机队列", "success");
    void trackJob(job.job_id, { autoOpen: true });
    requestAnimationFrame(() => byId(`job-${job.job_id}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" }));
  } catch (error) {
    showToast(error?.message || "提交失败，请检查后端服务", "error");
  } finally {
    button.disabled = false;
    button.removeAttribute("aria-busy");
    button.querySelector("span").textContent = "创建处理任务";
    setRunState(state.capabilities ? "准备就绪" : "后端未连接", state.capabilities ? "ready" : "offline");
  }
}

/* ------------------------------------------------------------ 导航、帮助与其他 */

function setActiveNav(target) {
  for (const item of document.querySelectorAll(".nav-item[data-nav]")) {
    const active = item.dataset.nav === target;
    item.classList.toggle("active", active);
    if (active) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }
  byId("breadcrumbCurrent").textContent = target === "jobs" ? "任务记录" : "新建任务";
}

let scrollTicking = false;
function syncNavToScroll() {
  const jobsTop = byId("jobs").getBoundingClientRect().top;
  setActiveNav(jobsTop <= window.innerHeight * 0.4 ? "jobs" : "new-task");
}
window.addEventListener("scroll", () => {
  if (scrollTicking) return;
  scrollTicking = true;
  requestAnimationFrame(() => {
    scrollTicking = false;
    syncNavToScroll();
  });
}, { passive: true });

document.querySelectorAll(".nav-item[data-nav]").forEach((item) => {
  item.addEventListener("click", () => setActiveNav(item.dataset.nav));
});

const helpDialog = byId("helpDialog");
byId("helpButton").addEventListener("click", () => {
  if (typeof helpDialog.showModal === "function") {
    if (!helpDialog.open) helpDialog.showModal();
  } else {
    helpDialog.setAttribute("open", "");
  }
});
byId("helpClose").addEventListener("click", () => {
  if (typeof helpDialog.close === "function") helpDialog.close();
  else helpDialog.removeAttribute("open");
});
helpDialog.addEventListener("click", (event) => {
  if (event.target === helpDialog && typeof helpDialog.close === "function") helpDialog.close();
});

const keyframeCompareDialog = byId("keyframeCompareDialog");
byId("keyframeCompareClose").addEventListener("click", () => {
  if (typeof keyframeCompareDialog.close === "function") keyframeCompareDialog.close();
  else keyframeCompareDialog.removeAttribute("open");
});
keyframeCompareDialog.addEventListener("click", (event) => {
  if (event.target === keyframeCompareDialog && typeof keyframeCompareDialog.close === "function") {
    keyframeCompareDialog.close();
  }
});

// 跟随鼠标的暖色光斑：仅精确指针设备生效，写入页面坐标
if (window.matchMedia?.("(pointer: fine)").matches) {
  const mainContent = document.querySelector(".main-content");
  let pointerFrame = null;
  let lastPointer = null;
  window.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse") return;
    lastPointer = event;
    if (pointerFrame) return;
    pointerFrame = requestAnimationFrame(() => {
      pointerFrame = null;
      if (!lastPointer) return;
      const rect = mainContent.getBoundingClientRect();
      document.documentElement.style.setProperty("--pointer-x", `${Math.round(lastPointer.clientX - rect.left)}px`);
      document.documentElement.style.setProperty("--pointer-y", `${Math.round(lastPointer.clientY + window.scrollY)}px`);
    });
  }, { passive: true });
}

// 同一时间只播放一个视频；对比视图内成对的视频共享 syncGroup，不互相打断
document.addEventListener("play", (event) => {
  const playing = event.target;
  if (!(playing instanceof HTMLVideoElement)) return;
  const group = playing.dataset.syncGroup;
  document.querySelectorAll("video").forEach((video) => {
    if (video === playing || video.paused) return;
    if (group && video.dataset.syncGroup === group) return;
    video.pause();
  });
}, true);

/* 事件绑定 */
byId("browseButton").addEventListener("click", () => input.click());
dropzone.addEventListener("click", (event) => {
  if (event.target.closest("#browseButton")) return;
  input.click();
});
dropzone.addEventListener("keydown", (event) => {
  if (event.target !== dropzone) return;
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    input.click();
  }
});
input.addEventListener("change", () => chooseFile(input.files?.[0]));

let dragDepth = 0;
dropzone.addEventListener("dragenter", (event) => {
  event.preventDefault();
  dragDepth += 1;
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragover", (event) => event.preventDefault());
dropzone.addEventListener("dragleave", (event) => {
  event.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropzone.classList.remove("dragover");
});
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  dropzone.classList.remove("dragover");
  chooseFile(event.dataTransfer?.files?.[0]);
});

byId("clipPreview").addEventListener("loadedmetadata", loadClipMetadata);
byId("clipPreview").addEventListener("timeupdate", updatePlayhead);
byId("clipPreview").addEventListener("pause", () => {
  if (!state.playingSelection) return;
  state.playingSelection = false;
  byId("playSelection").textContent = "▶ 播放选段";
});
byId("clipStartRange").addEventListener("input", (event) => {
  state.clipStart = Math.min(Number(event.target.value), state.clipEnd);
  updateClipSelection();
});
byId("clipEndRange").addEventListener("input", (event) => {
  state.clipEnd = Math.max(Number(event.target.value), state.clipStart);
  updateClipSelection();
});
for (const [id, edge] of [["clipStartInput", "start"], ["clipEndInput", "end"]]) {
  const syncNumericEdge = (event) => {
    if (event.target.value.trim() === "") return;
    const value = Number(event.target.value);
    if (!Number.isFinite(value)) {
      updateClipSelection();
      return;
    }
    if (edge === "start") state.clipStart = Math.min(Math.max(0, value), state.clipEnd);
    else state.clipEnd = Math.max(state.clipStart, Math.min(state.clipDuration, value));
    updateClipSelection();
  };
  byId(id).addEventListener("input", syncNumericEdge);
  byId(id).addEventListener("change", syncNumericEdge);
}
byId("clipTimeline").addEventListener("click", (event) => {
  if (event.target.closest(".clip-handle") || !state.clipDuration) return;
  const rect = event.currentTarget.getBoundingClientRect();
  const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  byId("clipPreview").currentTime = fraction * state.clipDuration;
  updatePlayhead();
});
byId("playSelection").addEventListener("click", async () => {
  const video = byId("clipPreview");
  if (!state.clipDuration) return;
  if (!video.paused) {
    state.playingSelection = false;
    video.pause();
    byId("playSelection").textContent = "▶ 播放选段";
    return;
  }
  video.currentTime = state.clipStart;
  if (state.clipEnd <= state.clipStart) {
    updatePlayhead();
    showToast("已定位到所选单帧");
    return;
  }
  state.playingSelection = true;
  byId("playSelection").textContent = "Ⅱ 暂停选段";
  try {
    await video.play();
  } catch {
    state.playingSelection = false;
    byId("playSelection").textContent = "▶ 播放选段";
    showToast("浏览器未能播放此视频，请检查文件编码", "error");
  }
});
byId("markSingleFrame").addEventListener("click", () => {
  if (!state.clipDuration) return;
  const video = byId("clipPreview");
  video.pause();
  state.playingSelection = false;
  const frameTime = Math.min(state.clipDuration, Math.round(video.currentTime * 1000) / 1000);
  state.clipStart = frameTime;
  state.clipEnd = frameTime;
  updateClipSelection();
  updatePlayhead();
  byId("playSelection").textContent = "▶ 播放选段";
  showToast("已设为单帧区间");
});
byId("selectFullVideo").addEventListener("click", () => {
  if (!state.clipDuration) return;
  state.clipStart = 0;
  state.clipEnd = state.clipDuration;
  updateClipSelection();
});
byId("removeFile").addEventListener("click", clearFile);

byId("frameCount").addEventListener("input", () => {
  updateSummary();
  saveSettings();
});
byId("maxTokens").addEventListener("input", () => {
  updateSummary();
  saveSettings();
});
byId("faceConfidence").addEventListener("input", () => {
  updateSummary();
  saveSettings();
});
byId("faceFidelity").addEventListener("input", () => {
  updateSummary();
  saveSettings();
});
byId("trackingSampleEveryFrames").addEventListener("change", () => {
  updateTrackingSampleHelp();
  saveSettings();
});
byId("trackingRelinkEnabled").addEventListener("change", () => {
  byId("trackingRelinkMaxGapFrames").disabled = !byId("trackingRelinkEnabled").checked;
  saveSettings();
});
byId("trackingRelinkMaxGapFrames").addEventListener("input", saveSettings);
byId("languageSelect").addEventListener("change", () => {
  updateSummary();
  saveSettings();
});
byId("faceDetector").addEventListener("change", saveSettings);
byId("faceRestorer").addEventListener("change", saveSettings);
byId("presetSelect").addEventListener("change", (event) => applyPreset(event.target.value));
byId("resetStages").addEventListener("click", () => {
  resetToDefaults();
  showToast("已恢复默认配置（关键帧演示）", "success");
});
byId("runButton").addEventListener("click", submitJob);
byId("connectionStatus").addEventListener("click", () => void checkApi());
byId("retryConnection").addEventListener("click", () => void checkApi());
byId("dismissBanner").addEventListener("click", () => byId("previewBanner").classList.add("hidden"));

for (const node of document.querySelectorAll(".flow-node[data-stage]")) {
  node.addEventListener("click", () => {
    const control = byId(node.dataset.stage);
    if (control.disabled) return;
    control.checked = !control.checked;
    byId("presetSelect").value = "custom";
    syncFlowNodes();
    saveSettings();
    const label = node.querySelector("small").textContent;
    showToast(`${label}已${control.checked ? "启用" : "关闭"}`);
  });
}
for (const [controlId] of STAGE_CONTROLS) {
  byId(controlId).addEventListener("change", () => {
    if (controlId === "stageKeyframePreview" && !byId(controlId).checked) {
      const anotherStageIsEnabled = STAGE_CONTROLS.some(([otherId]) => (
        otherId !== controlId && byId(otherId).checked && !byId(otherId).disabled
      ));
      if (!anotherStageIsEnabled) {
        applyPreset("enhance");
        showToast("已关闭关键帧预览，切换为整段画质增强。", "info");
        return;
      }
    }
    byId("presetSelect").value = "custom";
    syncFlowNodes();
    saveSettings();
  });
}

byId("filePreview").parentElement.addEventListener("click", (event) => {
  if (event.target.closest(".remove-file")) return;
  const video = byId("filePreview");
  if (!video.src) return;
  if (video.paused) video.play().catch(() => {});
  else video.pause();
});

for (const chip of document.querySelectorAll("[data-job-filter]")) {
  chip.addEventListener("click", () => {
    state.filter = chip.dataset.jobFilter;
    updateJobToolbar();
    applyJobFilters();
  });
}
let searchTimer = null;
byId("jobSearch").addEventListener("input", (event) => {
  const value = event.target.value;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    state.search = value;
    applyJobFilters();
  }, 120);
});
byId("clearJobFilter").addEventListener("click", () => {
  state.filter = "all";
  state.search = "";
  byId("jobSearch").value = "";
  updateJobToolbar();
  applyJobFilters();
});

// 初始渲染
updateSummary();
syncFlowNodes();
restoreSavedSettings();
applyJobFilters();
syncNavToScroll();
checkApi();
