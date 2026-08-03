#!/usr/bin/env bash
# Source this file from a vLLM launcher. Local file access is opt-in.
SERVE_ARGS=(--host "${HOST:-127.0.0.1}")
if [[ -n "${MEDIA_ROOT:-}" ]]; then
  media_dir=$(CDPATH= cd -- "${MEDIA_ROOT}" && pwd -P) || exit 1
  if [[ -z "$media_dir" || "$media_dir" -ef / ]]; then
    echo "MEDIA_ROOT must be a dedicated media directory." >&2
    exit 2
  fi
  SERVE_ARGS+=(--allowed-local-media-path "$media_dir")
fi

# The teacher and its client inherit the key from the calling environment.
teacher_ready() {
  printf 'Authorization: Bearer %s\n' "$VLLM_API_KEY" |
    curl -fsS -H @- "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1
}

write_teacher_endpoint() {
  local tmp
  tmp=$(mktemp "${ENV_OUTPUT}.XXXXXX")
  {
    printf 'COT_BASE_URL=%q\n' "http://127.0.0.1:${PORT}/v1"
    printf 'COT_MODEL=%q\n' "$SERVED_MODEL_NAME"
    printf 'VLLM_TEACHER_PID=%q\n' "$pid"
    printf 'VLLM_TEACHER_LOG=%q\n' "$LOG_FILE"
  } >"$tmp"
  mv -f -- "$tmp" "$ENV_OUTPUT"
  echo "Teacher ready on port ${PORT}."
}
