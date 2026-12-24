# Product UI API Contract v1

The UI is an independent static frontend. It calls a future backend under `/api/v1`; this directory intentionally contains no inference implementation.

## `GET /capabilities`

```json
{
  "api_version": "1.0",
  "service_status": "ready",
  "stages": {
    "super_resolution": {"available": false, "methods": []},
    "face_enhancement": {"available": false, "methods": []},
    "caption": {"available": true, "methods": ["qwen2vl"]}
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

The UI config currently contains `preset`, `stages` (`super_resolution`, `face_enhancement`, `caption`), caption parameters (`max_frames`, `max_new_tokens`, `language`) and face parameters (`detector`, `restorer`, `confidence_threshold`, `fidelity`). Quality classification is a future optional extension and is not part of API v1. The backend should validate all values independently. Face processing here means detection/alignment/restoration; identity recognition is out of scope.

## `GET /jobs/{job_id}`

```json
{
  "job_id": "opaque-id",
  "status": "queued|running|succeeded|failed|cancelled",
  "progress": {"stage": "caption", "percent": 0},
  "error": null,
  "result": null
}
```

## `POST /jobs/{job_id}/cancel`

Request cancellation. Return the updated job representation. Terminal jobs may return `409` with a stable error object.

## `GET /jobs/{job_id}/result`

Return result metadata and URLs/paths for the caption, output video, and run manifest. A backend may return `202` while result packaging is in progress.

## Error shape

```json
{"error": {"code": "invalid_video", "message": "Readable explanation", "details": {}}}
```

HTTP status codes: `400` invalid request, `413` upload too large, `404` unknown job, `409` invalid state transition, `422` unsupported config, `500` unexpected server error.
