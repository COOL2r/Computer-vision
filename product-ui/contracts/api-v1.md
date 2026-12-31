# Product UI API Contract v1

The UI calls the local Python service under `/api/v1`. The service accepts local video uploads, validates clip selection, and dispatches existing streaming inference scripts.

## `GET /capabilities`

```json
{
  "api_version": "1.0",
  "service_status": "ready",
  "stages": {
    "super_resolution": {"available": false, "methods": []},
    "face_enhancement": {"available": false, "methods": []},
    "caption": {"available": true, "methods": ["qwen2vl"]},
    "identity_tracking": {"available": true, "methods": ["yunet_sface_anonymous"]}
  },
  "limits": {"max_upload_bytes": null, "supported_video_types": ["mp4", "mov", "mkv", "avi"]}
}
```

## `POST /jobs`

Multipart form data: `video` (file) and `config` (JSON string).

```json
{
  "job_id": "opaque-id",
  "status": "queued",
  "created_at": "RFC3339 timestamp"
}
```

The server validates and probes the uploaded video, maps the selected clip seconds to inclusive source frame indexes, then queues an existing streaming enhancement/caption entry point. GPU jobs run one at a time. The response is `202 Accepted` with the queued job object.

## `GET /jobs`

Return up to 50 persisted jobs, newest first. The task count in the UI is the number of records in this response.

The response is an object with a `jobs` array. Each item has the same public fields as `GET /jobs/{job_id}`.

The UI config contains `preset`, `stages` (`super_resolution`, `face_enhancement`, `caption`, `identity_tracking`, `keyframe_preview`), caption parameters (`max_frames`, `max_new_tokens`, `language`), face parameters (`detector`, `restorer`, `confidence_threshold`, `fidelity`), tracking parameters (`sample_every_frames`, `relink_enabled`, `relink_max_gap_frames`), and a `clip` selection. Clip times are seconds from the start of the source video; both endpoints are included. Equal start and end times request a single frame at that position. The service maps the selected times to source frame indexes and validates/clamps them against the probed video duration. Quality classification is a future optional extension and is not part of API v1. Face restoration, identity tracking, and keyframe preview are separate optional stages. The UI defaults to keyframe preview with super-resolution and face restoration enabled; those enhancement stages run only on selected stills and can be switched independently. If keyframe preview is disabled while no other stage is selected, the UI selects full-range super-resolution and face enhancement. With keyframe preview enabled, captioning sends only the original selected keyframe images to Qwen in chronological order. Without keyframe preview, captioning samples the selected video interval. Identity tracking writes anonymous within-video track IDs only; it does not look up a person's name or claim calibrated recognition accuracy. Keyframe preview samples about once per second and selects up to two representative frames per anonymous track and at most 8 frames overall. Its estimated pose hints are heuristic and do not establish temporal consistency. Long-gap relinking is disabled by default and can be enabled as an experimental option. Keyframe preview requires local YuNet and SFace ONNX weights; Real-ESRGAN and CodeFormer weights are required only when their corresponding enhancement stages are enabled.

```json
{
  "clip": {
    "start_seconds": 32.5,
    "end_seconds": 47.25,
    "fps": 29.97,
    "single_frame": false
  }
}
```

## `GET /jobs/{job_id}`

```json
{
  "job_id": "opaque-id",
  "status": "queued|running|succeeded|failed|cancelled",
  "created_at": "RFC3339 timestamp",
  "updated_at": "RFC3339 timestamp",
  "input_name": "source.mp4",
  "progress": {"stage": "queued", "percent": 0},
  "error": null,
  "result_available": false
}
```

## `POST /jobs/{job_id}/cancel`

Request cancellation. Return the updated job representation. Terminal jobs may return `409` with a stable error object.

## `POST /jobs/{job_id}/retry`

Create a new queued job from the original local video, clip selection, and processing configuration. Only failed or cancelled jobs can be retried. The original record and any partial output remain unchanged.

## `GET /jobs/{job_id}/result`

Return the selected source range, source frame rate, generated caption (when enabled), `caption_input_mode` (`keyframes` or `video_interval`), processing-stage flags, a same-origin `source_video_url`, and a `video_url` when an enhanced video exists. For single-frame jobs, `frame_url` points to a PNG preview decoded from the processed output, so the result does not depend on browser playback of a one-frame MP4. For video segments, the comparison players are constrained to the selected interval and mapped by relative time. Use `GET /jobs/{job_id}/result/video` to download the processed video. A failed task can still expose an enhanced video if enhancement finished before a later stage failed.

When `identity_tracking` is enabled, the response also includes `identity_tracking` with `available`, track/frame/detection counts, long-gap reconnection count, and `tracks_url` / `summary_url`. The track artifact is JSONL with one record per detected face and frame; the summary artifact has one record per anonymous track. Retrieve them from `GET /jobs/{job_id}/result/identity/tracks` and `GET /jobs/{job_id}/result/identity/summary`. Thresholds are demonstration defaults and have not been calibrated against project-labeled video.

When `keyframe_preview` is enabled, the response includes `keyframe_preview` with anonymous track counts, frame dimensions, restoration flags, and selected frame metadata. Each frame includes `original_url` / `enhanced_url` and `frame_faces`, an array of `{track_id, bbox_xyxy}` detections used to draw matching labels in the UI. The `enhanced_url` reflects only the enabled restoration stages; if both are disabled, the UI shows the selected frame without a duplicate comparison image. Retrieve the JPEGs from `GET /jobs/{job_id}/result/keyframes/{filename}`. No face embeddings are included in the preview manifest.

`GET /jobs/{job_id}/source/video` streams the uploaded source video for comparison. Both video routes support a single HTTP byte range (`Range: bytes=...`) so the browser can seek without downloading the entire video first. They return `Accept-Ranges: bytes`; invalid or unsatisfiable ranges return `416` with `Content-Range: bytes */{size}`.

`GET /jobs/{job_id}/result/frame` decodes and returns the first processed frame as `image/png` for single-frame previews.

Job state is saved atomically in `outputs/jobs/{job_id}/job.json`. Successful, failed, and cancelled records are restored after a service restart. A job that was queued or running during restart is restored as failed with an interruption message; the service does not resume a partially completed GPU process automatically.

## Error shape

```json
{"error": {"code": "invalid_video", "message": "Readable explanation"}}
```

HTTP status codes: `400` invalid request, `413` upload too large, `404` unknown job, `409` invalid state transition, `422` unsupported config, `500` unexpected server error.
