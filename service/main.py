"""FastAPI application implementing the CV-3 product contract (Guide 01 §7)."""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from core.decision import decide
from service.config import (
    MAX_IMAGES_PER_TARGET,
    MAX_MULTIPART_BYTES,
    MIN_IMAGES_PER_TARGET,
    ServiceSettings,
)
from service.encoder import EncoderProtocol, OnnxCpuEncoder, verify_and_load_bundle
from service.schemas import (
    CandidateItem,
    HealthResponse,
    IdentifyResponse,
    TargetCreateResponse,
)
from service.store import DuplicateNameError, TargetStore
from service.validation import (
    ValidationFailure,
    decode_and_sanitize_image,
    validate_and_normalize_name,
    validate_image_id,
)

logger = logging.getLogger("cv3.service")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

_SAFE_REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _error_json(
    status_code: int,
    error_code: str,
    field: str | None,
    message: str,
    request_id: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    merged_headers = {"X-Request-ID": request_id}
    if headers:
        merged_headers.update(headers)
    return JSONResponse(
        status_code=status_code,
        content={
            "error_code": error_code,
            "field": field,
            "message": message,
            "request_id": request_id,
        },
        headers=merged_headers,
    )


class _AppState:
    def __init__(self, settings: ServiceSettings, encoder: EncoderProtocol | None = None) -> None:
        self.settings = settings
        self.encoder: EncoderProtocol | None = encoder
        self.store: TargetStore | None = None
        self.startup_error: str | None = None
        self.semaphore = asyncio.BoundedSemaphore(settings.max_inference_concurrency)
        self._init_done = False

    async def acquire_slot(self) -> bool:
        # Waiting must yield so an earlier request can finish and release its slot.
        try:
            async with asyncio.timeout(self.settings.semaphore_wait_seconds):
                await self.semaphore.acquire()
        except TimeoutError:
            return False
        return True

    def initialize(self) -> None:
        if self._init_done:
            return
        self._init_done = True
        try:
            if self.encoder is None:
                bundle = verify_and_load_bundle(
                    self.settings.manifest_path, self.settings.release_dir
                )
                self.encoder = OnnxCpuEncoder(
                    bundle, intra_op_threads=self.settings.ort_threads
                )
            store = TargetStore(
                self.settings.db_path,
                model_version=self.encoder.model_version,
                dim=self.encoder.embedding_dim,
            )
            store.initialize()
            self.store = store
            self.startup_error = None
            logger.info(
                "Service ready: model_version=%s targets=%d images=%d",
                self.encoder.model_version,
                store.snapshot().target_count,
                store.snapshot().image_count,
            )
        except Exception as exc:
            self.startup_error = str(exc)
            logger.error("Service initialization failed: %s", self.startup_error)

    def check_ready(self) -> tuple[EncoderProtocol, TargetStore]:
        if self.encoder is None or self.store is None or not self.store.is_ready:
            msg = (
                self.startup_error
                or (self.store.last_error if self.store else None)
                or "Model or target store is not ready."
            )
            raise ValidationFailure(503, "service_unavailable", None, msg)
        return self.encoder, self.store


def create_app(
    settings: ServiceSettings | None = None,
    *,
    encoder: EncoderProtocol | None = None,
) -> FastAPI:
    """Create FastAPI app (supports explicit encoder injection for tests only)."""
    cfg = settings or ServiceSettings.from_env()
    state = _AppState(cfg, encoder=encoder)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await run_in_threadpool(state.initialize)
        yield

    app = FastAPI(title="Seen before? CV-3 API", version="1.0.0", lifespan=lifespan)
    app.state.cv3 = state

    @app.middleware("http")
    async def request_id_and_body_cap_middleware(request: Request, call_next):
        incoming = request.headers.get("X-Request-ID", "")
        req_id = incoming if _SAFE_REQ_ID_RE.match(incoming) else str(uuid.uuid4())
        request.state.request_id = req_id

        # Enforce total multipart body limit (27 MiB) via header + streaming byte counter.
        if request.method in {"POST", "PUT", "PATCH"}:
            cl_header = request.headers.get("content-length")
            if cl_header is not None:
                try:
                    if int(cl_header) > MAX_MULTIPART_BYTES:
                        return _error_json(
                            413,
                            "payload_too_large",
                            None,
                            "Request body exceeds the 27 MiB total upload limit.",
                            req_id,
                        )
                except ValueError:
                    return _error_json(
                        400,
                        "invalid_content_length",
                        None,
                        "Invalid Content-Length header.",
                        req_id,
                    )

            total_bytes = 0
            orig_receive = request._receive

            async def _limited_receive():
                nonlocal total_bytes
                message = await orig_receive()
                if message["type"] == "http.request":
                    body = message.get("body", b"")
                    total_bytes += len(body)
                    if total_bytes > MAX_MULTIPART_BYTES:
                        raise ValidationFailure(
                            413,
                            "payload_too_large",
                            None,
                            "Request body exceeds the 27 MiB total upload limit.",
                        )
                return message

            request._receive = _limited_receive

        try:
            response = await call_next(request)
        except ValidationFailure as vf:
            return _error_json(vf.status_code, vf.error_code, vf.field, vf.message, req_id)
        except Exception:
            logger.exception("Unhandled error for request_id=%s", req_id)
            return _error_json(
                500,
                "internal_error",
                None,
                "An unexpected server error occurred.",
                req_id,
            )

        response.headers["X-Request-ID"] = req_id
        return response

    @app.exception_handler(ValidationFailure)
    async def validation_failure_handler(request: Request, exc: ValidationFailure):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return _error_json(exc.status_code, exc.error_code, exc.field, exc.message, req_id)

    @app.exception_handler(StarletteHTTPException)
    async def http_exc_handler(request: Request, exc: StarletteHTTPException):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return _error_json(
            exc.status_code,
            "http_error",
            None,
            str(exc.detail) if exc.detail else "Request failed.",
            req_id,
        )

    @app.exception_handler(RequestValidationError)
    async def req_validation_handler(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return _error_json(
            422,
            "validation_error",
            None,
            "Request fields failed validation.",
            req_id,
        )

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request):
        state.initialize()
        encoder_obj, store = state.check_ready()
        snap = store.snapshot()
        return HealthResponse(
            status="ok",
            model_version=encoder_obj.model_version,
            distance_limit=encoder_obj.distance_limit,
            target_count=snap.target_count,
            image_count=snap.image_count,
            preprocess_hash=encoder_obj.preprocess_sha256,
            model_sha256=encoder_obj.model_sha256,
        )

    @app.post("/targets", response_model=TargetCreateResponse, status_code=201)
    async def create_target(request: Request):
        state.initialize()
        encoder_obj, store = state.check_ready()
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))

        try:
            form = await request.form(max_files=MAX_IMAGES_PER_TARGET, max_fields=1)
        except ValidationFailure:
            raise
        except Exception:
            raise ValidationFailure(
                422, "invalid_multipart", None, "Invalid multipart form data."
            )

        try:
            if set(form) - {"name", "images"}:
                raise ValidationFailure(422, "unexpected_field", None, "Unexpected form field.")
            name_values = form.getlist("name")
            if len(name_values) != 1 or not isinstance(name_values[0], str):
                raise ValidationFailure(
                    422, "invalid_name", "name", "Provide exactly one target name."
                )
            clean_name, name_key = validate_and_normalize_name(name_values[0])

            image_items = form.getlist("images")
            if len(image_items) < MIN_IMAGES_PER_TARGET or len(image_items) > MAX_IMAGES_PER_TARGET:
                raise ValidationFailure(
                    422,
                    "invalid_image_count",
                    "images",
                    f"Provide between {MIN_IMAGES_PER_TARGET} and {MAX_IMAGES_PER_TARGET} image files.",
                )

            raw_files: list[bytes] = []
            for idx, item in enumerate(image_items):
                if not isinstance(item, UploadFile):
                    raise ValidationFailure(
                        422,
                        "invalid_image",
                        "images",
                        f"Entry {idx + 1} in 'images' must be a file upload.",
                    )
                data = await item.read()
                raw_files.append(data)
        finally:
            await form.close()

        if not await state.acquire_slot():
            return _error_json(
                503,
                "server_busy",
                None,
                "Inference capacity reached. Retry shortly.",
                req_id,
                headers={"Retry-After": "1"},
            )

        try:
            def _process_and_enrol() -> tuple[str, int]:
                sanitized_list = []
                seen_raw: set[str] = set()
                seen_pix: set[str] = set()
                for idx, blob in enumerate(raw_files):
                    sanitized = decode_and_sanitize_image(blob, field="images")
                    if sanitized.raw_sha256 in seen_raw or sanitized.pixel_sha256 in seen_pix:
                        raise ValidationFailure(
                            422,
                            "duplicate_image",
                            "images",
                            f"Image {idx + 1} duplicates another view in this enrolment request.",
                        )
                    seen_raw.add(sanitized.raw_sha256)
                    seen_pix.add(sanitized.pixel_sha256)
                    sanitized_list.append(sanitized)

                embeddings = encoder_obj.embed_images([s.rgb_image for s in sanitized_list])
                return store.enrol_target(
                    name=clean_name,
                    name_key=name_key,
                    images=sanitized_list,
                    embeddings=embeddings,
                )

            target_id, image_count = await run_in_threadpool(_process_and_enrol)
        except DuplicateNameError as exc:
            raise ValidationFailure(409, "duplicate_name", "name", str(exc))
        finally:
            state.semaphore.release()

        logger.info(
            "Enrolled target request_id=%s target_id=%s images=%d",
            req_id,
            target_id,
            image_count,
        )
        return TargetCreateResponse(
            target_id=target_id,
            name=clean_name,
            image_count=image_count,
            model_version=encoder_obj.model_version,
        )

    @app.post("/identify", response_model=IdentifyResponse)
    async def identify(request: Request):
        state.initialize()
        encoder_obj, store = state.check_ready()
        req_id = getattr(request.state, "request_id", str(uuid.uuid4()))

        try:
            form = await request.form(max_files=1, max_fields=1)
        except ValidationFailure:
            raise
        except Exception:
            raise ValidationFailure(
                422, "invalid_multipart", None, "Invalid multipart form data."
            )

        try:
            if set(form) - {"image"}:
                raise ValidationFailure(422, "unexpected_field", None, "Unexpected form field.")
            image_items = form.getlist("image")
            if len(image_items) != 1 or not isinstance(image_items[0], UploadFile):
                raise ValidationFailure(
                    422,
                    "invalid_image_count",
                    "image",
                    "Provide exactly one file in the 'image' field.",
                )
            raw_probe = await image_items[0].read()
        finally:
            await form.close()

        if not await state.acquire_slot():
            return _error_json(
                503,
                "server_busy",
                None,
                "Inference capacity reached. Retry shortly.",
                req_id,
                headers={"Retry-After": "1"},
            )

        try:
            def _run_identify() -> dict[str, Any]:
                sanitized = decode_and_sanitize_image(raw_probe, field="image")
                # Capture single immutable snapshot without holding writer lock.
                snap = store.snapshot()
                if snap.target_count == 0 or snap.image_count == 0:
                    return {
                        "decision": "new",
                        "match": None,
                        "score": None,
                        "distance": None,
                        "distance_limit": encoder_obj.distance_limit,
                        "model_version": encoder_obj.model_version,
                        "nearest": [],
                        "message": "No targets enrolled yet. Enrol a named object first.",
                    }

                q_vec = encoder_obj.embed_images([sanitized.rgb_image])[0]
                candidates = snap.search(q_vec, top_k=cfg.top_k)
                top = candidates[0]
                verdict = decide(top.target_id, top.distance, encoder_obj.distance_limit)
                nearest = [
                    CandidateItem(
                        target_id=c.target_id,
                        name=c.name,
                        score=c.score,
                        distance=c.distance,
                        thumbnail_url=c.thumbnail_url,
                    )
                    for c in candidates
                ]
                return {
                    "decision": verdict.decision,
                    "match": nearest[0] if verdict.decision == "match" else None,
                    "score": verdict.score,
                    "distance": verdict.distance,
                    "distance_limit": encoder_obj.distance_limit,
                    "model_version": encoder_obj.model_version,
                    "nearest": nearest,
                    "message": None,
                }

            payload = await run_in_threadpool(_run_identify)
        finally:
            state.semaphore.release()

        return IdentifyResponse(**payload)

    @app.get("/thumbnails/{image_id}")
    async def get_thumbnail(image_id: str):
        state.initialize()
        _, store = state.check_ready()
        safe_id = validate_image_id(image_id)
        data = await run_in_threadpool(store.get_thumbnail, safe_id)
        if data is None:
            raise ValidationFailure(404, "not_found", "image_id", "Thumbnail not found.")
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    return app


app = create_app()
