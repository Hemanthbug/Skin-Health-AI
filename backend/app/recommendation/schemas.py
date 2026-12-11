from pydantic import BaseModel


class DiseaseRecordOut(BaseModel):
    class_name: str
    primary_layer: str
    epi: int
    der: int
    sub: int
    group: str
    depth: int
    ml_visual_features: list[str]
    cause_features: list[str]
    environment_features: list[str]
    treatment_category: list[str]
    risk: str


class KBStatusOut(BaseModel):
    total_classes: int
    source: str          # "excel" | "fallback"
    all_classes: list[str]
