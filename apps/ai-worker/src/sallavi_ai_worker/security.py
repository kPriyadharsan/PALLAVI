"""Internal service token verification helper for Rust <-> Python worker calls."""

import hmac

from fastapi import HTTPException, Request, status

from sallavi_ai_worker.config import WorkerSettings


def verify_internal_service_token(request: Request) -> None:
    """Validates internal shared-secret header using constant-time comparison."""
    settings: WorkerSettings = request.app.state.settings
    expected = settings.internal_token

    if expected is None:
        if not settings.is_local_dev():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="internal authentication is not configured",
            )
        return

    provided = request.headers.get("x-internal-service-token", "")
    if not hmac.compare_digest(
        provided.encode("utf-8"),
        expected.get_secret_value().encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid internal service credentials",
        )
