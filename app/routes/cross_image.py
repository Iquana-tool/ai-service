"""Cross-image concept-suggestion surface (mounted under ``/cross-image-suggestion``).

Transfers a concept onto a target image from exemplars in *other* images (SAM 3's concat
workaround). The exemplars are typically the top hits the backend's retrieval strategy
selected. Output mirrors instance suggestion -- suggested instances on the target image, which
the backend accepts as contours.
"""
from logging import getLogger

from fastapi import APIRouter, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from iquana_toolbox.schemas.database.contours import Contour
from iquana_toolbox.schemas.networking.http.services import CrossImageSuggestionRequest

from app.state import MODEL_REGISTRY
from app.hierarchy_inference import predict_concept

logger = getLogger(__name__)
router = APIRouter()
session_router = APIRouter(prefix="/annotation_session", tags=["annotation_session"])


@session_router.post("/run")
async def suggest_cross_image(request: CrossImageSuggestionRequest):
    """Suggest instances of a concept on the target image from cross-image exemplars."""
    model = await run_in_threadpool(
        MODEL_REGISTRY.get_model_by_version, request.model_registry_key, "latest"
    )
    params = dict(request.parameters) if getattr(request, "parameters", None) else {}
    params["task"] = "cross-image-suggestion"
    try:
        tags = (
            (await run_in_threadpool(
                MODEL_REGISTRY.client.get_registered_model, request.model_registry_key
            )).tags
            if "hierarchy_regions" in params
            else None
        )
        prediction = await run_in_threadpool(predict_concept, model, request, params, tags)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    if isinstance(prediction, dict) and "contours" in prediction:
        return {"success": True, "message": f"Suggested {len(prediction['contours'])} objects for user {request.user_id}",
                "result": prediction["contours"], "prediction_metadata": prediction["prediction_metadata"]}
    masks, scores = prediction
    result = []
    for mask, score in zip(masks, scores):
        try:
            result.append(Contour.from_binary_mask(mask, confidence=score))
        except Exception:
            logger.exception("Failed to build a contour from a cross-image suggestion; skipping it.")
    return {
        "success": True,
        "message": f"Suggested {len(result)} object(s) for user {request.user_id}",
        "result": result,
    }
