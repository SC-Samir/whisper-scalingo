# Speech-to-Text Demo (Scalingo-ready)

This app keeps the existing architecture (FastAPI + faster-whisper) and adds infosec hardening for production deployment.

## Security controls implemented

- `X-API-Key` authentication on `POST /transcribe`
- Upload allowlist for extension and MIME type
- Upload size limit (default: `10MB`)
- Streaming upload write (no full in-memory read)
- Basic per-IP rate limiting
- Transcription timeout guard
- Sanitized error responses (no internal stack traces to clients)
- Security headers (`X-Content-Type-Options`, `Referrer-Policy`, `Cache-Control`)
- Request correlation via `X-Request-ID`

## Required environment variables

- `TRANSCRIBE_API_KEY`: shared secret expected in `X-API-Key`

## Optional environment variables

- `MODEL_USE` (default: `small`)
- `MODEL_CACHE_DIR` (default: `/tmp/models`)
- `MAX_UPLOAD_BYTES` (default: `10485760`)
- `RATE_LIMIT_WINDOW_SECONDS` (default: `60`)
- `RATE_LIMIT_MAX_REQUESTS` (default: `20`)
- `TRANSCRIBE_TIMEOUT_SECONDS` (default: `120`)
- `LOG_LEVEL` (default: `INFO`)

## API behavior summary

- `GET /health` stays public for probes and returns only operational status.
- `POST /transcribe` requires `X-API-Key`.
- Common security status codes:
  - `401` unauthorized
  - `413` payload too large
  - `415` unsupported media type
  - `429` too many requests

## Release checklist (Scalingo)

- Confirm image size is `< 2.5GB` before release.
- Ensure `TRANSCRIBE_API_KEY` is configured in Scalingo environment variables.
- Validate health probe and one end-to-end transcription request with valid API key.
