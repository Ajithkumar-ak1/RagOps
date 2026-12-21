from fastapi import APIRouter

from app.api.v1 import (
    auth,
    documents,
    evaluations,
    experiments,
    health,
    jobs,
    projects,
    query,
    security,
    settings,
    traces,
)

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(projects.router)
api_router.include_router(documents.router)
api_router.include_router(query.router)
api_router.include_router(traces.router)
api_router.include_router(experiments.router)
api_router.include_router(evaluations.router)
api_router.include_router(security.router)
api_router.include_router(settings.router)
api_router.include_router(jobs.router)
