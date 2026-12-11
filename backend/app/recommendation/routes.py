from fastapi import APIRouter, Depends, Query

from app.auth.service import get_current_user
from app.recommendation.disease_knowledge import (
    get_disease_context,
    get_kb_source,
    list_all_classes,
)
from app.recommendation.schemas import DiseaseRecordOut, KBStatusOut
from app.users.models import User
from app.utils.exceptions import NotFoundException

router = APIRouter(prefix="/api/knowledge", tags=["Disease Knowledge Base"])


@router.get(
    "/status",
    response_model=KBStatusOut,
    summary="Knowledge base status — how many classes loaded and from where",
)
async def kb_status(
    _: User = Depends(get_current_user),
) -> KBStatusOut:
    classes = list_all_classes()
    return KBStatusOut(
        total_classes=len(classes),
        source=get_kb_source(),
        all_classes=classes,
    )


@router.get(
    "/disease/{class_name:path}",
    response_model=DiseaseRecordOut,
    summary="Get structured disease context for a given dataset class name",
)
async def get_disease(
    class_name: str,
    _: User = Depends(get_current_user),
) -> DiseaseRecordOut:
    record = get_disease_context(class_name)
    if record is None:
        raise NotFoundException(f"Disease class '{class_name}'")
    return DiseaseRecordOut(**record)


@router.get(
    "/diseases",
    response_model=list[DiseaseRecordOut],
    summary="List all 20 disease records in the knowledge base",
)
async def list_diseases(
    risk: str | None = Query(None, description="Filter by risk level: low | medium | high"),
    group: str | None = Query(None, description="Filter by disease group"),
    _: User = Depends(get_current_user),
) -> list[DiseaseRecordOut]:
    from app.recommendation.disease_knowledge import get_knowledge_base
    kb = get_knowledge_base()
    records = list(kb.values())

    if risk:
        records = [r for r in records if r["risk"].lower() == risk.lower()]
    if group:
        records = [r for r in records if group.lower() in r["group"].lower()]

    return [DiseaseRecordOut(**r) for r in sorted(records, key=lambda r: r["class_name"])]
