"""Internal service token verification helper for Rust <-> Python worker calls."""

import hmac

from fastapi import HTTPException, Request, status

from sallavi_ai_worker.config import WorkerSettings


def verify_internal_service_token(request: Request) -> None:
    """Validates internal shared-secret header when configured."""
    settings: WorkerSettings = request.app.state.settings
    expected = settings.internal_token
    if expected is None:
        return

    provided = request.headers.get("x-internal-service-token", "")
    if not hmac.compare_digest(provided, expected.get_secret_value()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid internal service credentials",
        )
