import { createApiClient } from "./api/client.js";

const api = createApiClient();
const byId = (id) => document.getElementById(id);
const state = {
  file: null,
  previewUrl: null,
  capabilities: null,
  toastTimer: null,
  clipDuration: 0,
  clipStart: 0,
  clipEnd: 0,
  playingSelection: false,
  trackedJobs: new Set(),
};
const DEFAULT_VIDEO_TYPES = new Set(["mp4", "mov", "mkv", "avi"]);
const MIME_VIDEO_TYPES = new Map([
  ["video/mp4", "mp4"],
  ["video/quicktime", "mov"],
  ["video/x-matroska", "mkv"],
  ["video/x-msvideo", "avi"],
]);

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
  if (document.activeElement !== byId("clipStartInput")) {
    byId("clipStartInput").value = start.toFixed(3);
  }
  if (document.activeElement !== byId("clipEndInput")) {
    byId("clipEndInput").value = end.toFixed(3);
  }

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
    showToast("无法读取视频时长，请换一个本地视频文件");
    return;
  }
  state.clipDuration = video.duration;
  state.clipStart = 0;
  state.clipEnd = video.duration;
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
    showToast(issue);
    return;
  }
  state.playingSelection = false;
  byId("clipPreview").pause();
  state.file = file;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = URL.createObjectURL(file);
  const preview = byId("filePreview");
  preview.src = state.previewUrl;
  preview.load();
  const clipPreview = byId("clipPreview");
  clipPreview.src = state.previewUrl;
  clipPreview.load();
  byId("clipSelector").classList.add("hidden");
  state.clipDuration = 0;
  state.clipStart = 0;
  state.clipEnd = 0;
  updateSummary();
  byId("fileName").textContent = file.name;
  byId("fileMeta").textContent = `视频文件 · ${formatBytes(file.size)}`;
  dropzone.classList.add("hidden");
  byId("fileCard").classList.remove("hidden");
}

function clearFile() {
  state.playingSelection = false;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  byId("filePreview").pause();
  byId("filePreview").removeAttribute("src");
  byId("filePreview").load();
  byId("clipPreview").pause();
  byId("clipPreview").removeAttribute("src");
  byId("clipPreview").load();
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

function currentConfig() {
  return {
    preset: byId("presetSelect").value,
    stages: {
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
    clip: {
      start_seconds: state.clipStart,
      end_seconds: state.clipEnd,
      single_frame: state.clipStart === state.clipEnd,
    },
  };
}

function updateSummary() {
  const frames = Number(byId("frameCount").value);
  const language = byId("languageSelect").value === "zh" ? "中文" : "English";
  byId("frameCountValue").textContent = `${frames} 帧`;
  byId("summaryFrames").textContent = `${frames} 帧抽样`;
  byId("summaryClip").textContent = state.clipDuration
    ? `${formatTime(state.clipStart, false)}–${formatTime(state.clipEnd, false)}`
    : "整段视频";
  byId("summaryLang").textContent = language;
  byId("tokenValue").textContent = `${byId("maxTokens").value} tokens`;
  byId("faceConfidenceValue").textContent = Number(byId("faceConfidence").value).toFixed(2);
  byId("faceFidelityValue").textContent = Number(byId("faceFidelity").value).toFixed(2);
  const stageCount = ["stageSr", "stageFace", "stageCaption"]
    .filter((id) => byId(id).checked && !byId(id).disabled).length;
  byId("summaryStages").textContent = `${stageCount} 个阶段`;
}

function syncFlowNodes() {
  const nodes = [...document.querySelectorAll(".flow-node[data-stage]")];
  const enabled = nodes.map((node) => {
    const control = byId(node.dataset.stage);
    node.disabled = control.disabled;
    return control.checked;
  });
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

function jobStageName(stage) {
  const names = {
    queued: "等待处理",
    completed: "已完成",
    failed: "处理失败",
    cancelled: "已取消",
    "超分辨率增强": "正在进行超分辨率增强",
    "人脸复原": "正在进行人脸复原",
    "视频描述": "正在生成视频描述",
    "SR 与 CodeFormer": "正在增强视频与人脸",
    "增强与描述": "正在增强并生成描述",
  };
  return names[stage] || stage || "准备任务";
}

function showMediaUnavailable(media, message) {
  const pane = media.closest(".job-comparison-pane");
  if (!pane || pane.querySelector(".job-comparison-unavailable")) return;
  const placeholder = document.createElement("div");
  placeholder.className = "job-comparison-unavailable";
  placeholder.textContent = message;
  media.remove();
  pane.append(placeholder);
}

function createJobComparison(result) {
  if (!result.source_video_url) return null;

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
    const processedDuration = () => Number.isFinite(processedVideo.duration) ? processedVideo.duration : 0;
    const syncTolerance = Math.max(0.01, Math.min(0.04, frameDuration ? frameDuration * 0.75 : 0.04));
    const syncPosition = (toVideo, mappedTime) => {
      if (!Number.isFinite(mappedTime) || !Number.isFinite(toVideo.duration)) return;
      const targetTime = Math.max(0, Math.min(toVideo.duration, mappedTime));
      if (Math.abs(toVideo.currentTime - targetTime) > syncTolerance) {
        toVideo.currentTime = targetTime;
      }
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
            if (Math.abs(sourceVideo.currentTime - sourcePosition) > syncTolerance) {
              sourceVideo.currentTime = sourcePosition;
            }
            const outputPosition = Math.max(0, Math.min(processedDuration(), sourcePosition - start));
            if (Math.abs(processedVideo.currentTime - outputPosition) > syncTolerance) {
              processedVideo.currentTime = outputPosition;
            }
          } else {
            let outputPosition = Math.max(0, Math.min(processedDuration(), processedVideo.currentTime));
            if (outputPosition >= processedDuration() - Math.min(0.02, frameDuration / 2 || 0.01)) {
              outputPosition = 0;
              processedVideo.currentTime = 0;
            }
            const sourcePosition = Math.min(sourceRangeEnd(), start + outputPosition);
            if (Math.abs(sourceVideo.currentTime - sourcePosition) > syncTolerance) {
              sourceVideo.currentTime = sourcePosition;
            }
          }
          await toVideo.play();
        } else {
          toVideo.pause();
        }
      } catch {
        // Keep the comparison visible when a browser blocks autoplay on the paired video.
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

function syncJobListState() {
  const list = byId("jobList");
  const emptyState = document.querySelector(".empty-state");
  const count = list.querySelectorAll(":scope > .job-card").length;
  const countBadge = document.querySelector(".nav-count");
  if (countBadge) countBadge.textContent = String(count);
  list.classList.toggle("hidden", count === 0);
  if (emptyState) emptyState.classList.toggle("hidden", count > 0);
}

function renderJob(job, result = null) {
  const list = byId("jobList");
  let card = byId(`job-${job.job_id}`);
  if (!card) {
    card = document.createElement("article");
    card.className = "job-card";
    card.id = `job-${job.job_id}`;
    card.innerHTML = `
      <div class="job-card-head"><div><strong class="job-name"></strong><small class="job-time"></small></div><span class="job-status"></span></div>
      <div class="job-progress"><i></i></div>
      <div class="job-card-foot"><span class="job-stage"></span><div class="job-actions"><button class="job-cancel" type="button">取消</button><button class="job-retry" type="button">重新运行</button></div></div>
      <div class="job-error" hidden></div>
      <div class="job-result" hidden></div>`;
    card.querySelector(".job-cancel").addEventListener("click", async () => {
      const cancelButton = card.querySelector(".job-cancel");
      cancelButton.disabled = true;
      try {
        renderJob(await api.cancelJob(job.job_id));
      } catch (error) {
        showToast(error.message || "取消任务失败");
        cancelButton.disabled = false;
      }
    });
    card.querySelector(".job-retry").addEventListener("click", async () => {
      const retryButton = card.querySelector(".job-retry");
      retryButton.disabled = true;
      try {
        const retry = await api.retryJob(job.job_id);
        renderJob(retry);
        showToast("已创建重试任务，原记录已保留");
        void trackJob(retry.job_id);
      } catch (error) {
        showToast(error.message || "重新运行失败");
        retryButton.disabled = false;
      }
    });
    list.prepend(card);
  }
  card.querySelector(".job-name").textContent = job.input_name || "视频任务";
  card.querySelector(".job-time").textContent = job.created_at
    ? new Date(job.created_at).toLocaleString()
    : "本机会话任务";
  const status = job.status || "queued";
  const statusLabel = { queued: "排队中", running: "处理中", succeeded: "已完成", failed: "失败", cancelled: "已取消" };
  const statusElement = card.querySelector(".job-status");
  statusElement.textContent = statusLabel[status] || status;
  statusElement.dataset.state = status;
  const percent = Math.min(100, Math.max(0, Number(job.progress?.percent) || 0));
  card.querySelector(".job-progress i").style.width = `${percent}%`;
  card.querySelector(".job-stage").textContent = `${jobStageName(job.progress?.stage)} · ${percent}%`;
  const cancelButton = card.querySelector(".job-cancel");
  cancelButton.hidden = !["queued", "running"].includes(status);
  cancelButton.disabled = false;
  const retryButton = card.querySelector(".job-retry");
  retryButton.hidden = !["failed", "cancelled"].includes(status);
  retryButton.disabled = false;
  const error = card.querySelector(".job-error");
  error.hidden = !job.error;
  error.textContent = job.error || "";

  const resultBox = card.querySelector(".job-result");
  if (result) {
    resultBox.replaceChildren();
    resultBox.hidden = false;
    const comparison = createJobComparison(result);
    if (comparison) resultBox.append(comparison);
    if (result.video_url) {
      const link = document.createElement("a");
      link.href = result.video_url;
      link.download = "enhanced.mp4";
      link.textContent = "下载处理后的视频";
      resultBox.append(link);
    }
    if (result.caption) {
      const caption = document.createElement("p");
      caption.textContent = result.caption;
      resultBox.append(caption);
    }
    if (!result.video_url && !result.caption) {
      resultBox.textContent = "任务完成。";
    }
  }
  syncJobListState();
}

async function trackJob(jobId) {
  if (state.trackedJobs.has(jobId)) return;
  state.trackedJobs.add(jobId);
  try {
    while (true) {
      const job = await api.getJob(jobId);
      renderJob(job);
      if (["succeeded", "failed", "cancelled"].includes(job.status)) {
        if (job.status === "succeeded" || job.result_available) {
          try {
            renderJob(job, await api.getJobResult(jobId));
          } catch (error) {
            showToast(error.message || "任务已完成，但读取结果失败");
          }
        }
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 1200));
    }
  } catch (error) {
    showToast(error.message || "读取任务状态失败");
  } finally {
    state.trackedJobs.delete(jobId);
  }
}

function applyCapabilities(capabilities) {
  const stageMap = [
    ["stageSr", "super_resolution"],
    ["stageFace", "face_enhancement"],
    ["stageCaption", "caption"],
  ];
  for (const [controlId, stageName] of stageMap) {
    const control = byId(controlId);
    const row = control.closest(".stage-row");
    const status = row.querySelector(".stage-status");
    const available = capabilities.stages?.[stageName]?.available === true;
    control.disabled = !available;
    if (!available) control.checked = false;
    status.textContent = available ? "后端已就绪" : "后端暂不可用";
  }
  const device = String(capabilities.device || "unknown").toLowerCase();
  const isCuda = device.startsWith("cuda");
  byId("deviceDescription").textContent = isCuda
    ? `本机后端目标设备：${device.toUpperCase()}`
    : `本机后端目标设备：${device === "unknown" ? "未报告" : device.toUpperCase()}`;
  byId("devicePill").textContent = isCuda ? "GPU · CUDA" : "CPU 配置";
  syncFlowNodes();
}

function applyPreset(value) {
  if (value === "caption") {
    byId("stageSr").checked = false;
    byId("stageFace").checked = false;
    byId("stageCaption").checked = !byId("stageCaption").disabled;
  }
  syncFlowNodes();
}

function restoreOfflineStageState() {
  for (const id of ["stageSr", "stageFace", "stageCaption"]) {
    const control = byId(id);
    control.disabled = false;
    control.closest(".stage-row").querySelector(".stage-status").textContent = "接口待接入";
  }
  byId("deviceDescription").textContent = "等待本机后端连接";
  byId("devicePill").textContent = "未连接";
  syncFlowNodes();
}

async function checkApi() {
  const status = byId("connectionStatus");
  try {
    state.capabilities = await api.getCapabilities();
    if (!state.capabilities || state.capabilities.service_status !== "ready") {
      throw new Error("推理后端尚未就绪");
    }
    applyCapabilities(state.capabilities);
    status.classList.add("connected");
    byId("connectionText").textContent = "后端已连接";
    byId("bannerText").textContent = "后端已连接，可以提交处理任务。";
    byId("runButton").querySelector("span").textContent = "创建处理任务";
    const recent = await api.listJobs();
    for (const job of [...(recent.jobs || [])].reverse()) {
      renderJob(job);
      if (["queued", "running"].includes(job.status)) void trackJob(job.job_id);
      else if (job.status === "succeeded" || job.result_available) {
        try {
          renderJob(job, await api.getJobResult(job.job_id));
        } catch {
          // Old task records remain visible even if a result file was removed.
        }
      }
    }
  } catch (error) {
    state.capabilities = null;
    restoreOfflineStageState();
    status.classList.remove("connected");
    byId("connectionText").textContent = "后端未连接";
    byId("bannerText").textContent = error?.message
      ? `任务 API 连接失败：${error.message}`
      : "任务 API 连接失败，请检查本机服务是否已启动。";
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
  const issue = fileIssue(state.file);
  if (issue) {
    showToast(issue);
    return;
  }
  if (!state.clipDuration) {
    showToast("视频时长仍在读取，请稍后再提交");
    return;
  }
  const config = currentConfig();
  if (!Object.values(config.stages).some(Boolean)) {
    showToast("至少选择一个可用处理阶段");
    return;
  }
  const button = byId("runButton");
  button.disabled = true;
  button.querySelector("span").textContent = "正在提交…";
  try {
    const job = await api.createJob({ file: state.file, config });
    renderJob(job);
    showToast("任务已进入本机队列");
    void trackJob(job.job_id);
  } catch (error) {
    showToast(error.message || "提交失败，请检查后端服务");
  } finally {
    button.disabled = false;
    button.querySelector("span").textContent = "创建处理任务";
  }
}

byId("browseButton").addEventListener("click", () => input.click());
dropzone.addEventListener("click", (event) => {
  if (!event.target.closest("#browseButton")) input.click();
});
dropzone.addEventListener("keydown", (event) => {
  if (event.target !== dropzone) return;
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    input.click();
  }
});
input.addEventListener("change", () => chooseFile(input.files?.[0]));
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
    showToast("浏览器未能播放此视频，请检查文件编码");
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
    byId("presetSelect").value = "custom";
    syncFlowNodes();
    showToast(`${node.querySelector("small").textContent} 阶段已${stage.checked ? "启用" : "关闭"}`);
  });
});
for (const id of ["stageSr", "stageFace", "stageCaption"]) {
  byId(id).addEventListener("change", () => {
    byId("presetSelect").value = "custom";
    syncFlowNodes();
  });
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
byId("viewJobs").addEventListener("click", () => {
  document.querySelector(".recent-heading").scrollIntoView({ behavior: "smooth", block: "start" });
});

updateSummary();
syncFlowNodes();
checkApi();
