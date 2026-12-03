"""Liveness and readiness endpoints, used by load balancers and container health checks."""
import logfire
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from app.services.health.connection_checker import check_all_connections, required_ok

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    """Liveness: 200 if the process is running. Open (no key), so load balancers can call it."""
    return {"status": "ok"}


def ready_router(auth_dependency) -> APIRouter:
    """Readiness: checks every external service (cached 60 s). Needs the API key: it reveals internals."""
    r = APIRouter(tags=["health"], dependencies=[Depends(auth_dependency)])

    @r.get("/ready")
    def ready():
        results = check_all_connections()
        healthy = required_ok(results)
        if not healthy:
            logfire.warning("Readiness check failed", checks={n: x.to_dict()["status"] for n, x in results.items()})
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={"status": "ready" if healthy else "not_ready",
                     "checks": {n: x.to_dict() for n, x in results.items()}},
        )

    return r
