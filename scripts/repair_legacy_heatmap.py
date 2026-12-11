"""Repair one legacy heatmap using its original checkpoint; retain prediction."""
import asyncio
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from app.ml.model_loader import load_image_model, get_image_model, get_class_mapping, get_device, get_model_info
from app.prediction.service import preprocess_image
from app.explainability.gradcam import generate_gradcam
from app.database import AsyncSessionLocal
from app.prediction.models import AnalysisRecord
from sqlalchemy import select
from sqlalchemy.orm import selectinload

async def main(analysis_id):
    load_image_model(str(ROOT/'models/convnext_skin_best.pth'),str(ROOT/'models/class_mapping.json'))
    async with AsyncSessionLocal() as db:
        a=(await db.execute(select(AnalysisRecord).options(selectinload(AnalysisRecord.prediction),selectinload(AnalysisRecord.recommendation),selectinload(AnalysisRecord.uploaded_file)).where(AnalysisRecord.id==analysis_id))).scalar_one()
        p=a.prediction
        from app.ml.image_model import predict_image
        check=predict_image(get_image_model(),preprocess_image(a.uploaded_file.file_path),get_class_mapping(),get_device())
        if check['predicted_class'] != p.prediction_class or abs(check['confidence']-p.confidence) > .001:
            raise ValueError('Original checkpoint does not reproduce this stored prediction; refusing to relabel its explanation')
        index=next(i for i,name in get_class_mapping().items() if name==p.prediction_class)
        result=generate_gradcam(get_image_model(),preprocess_image(a.uploaded_file.file_path),index,get_device(),a.uploaded_file.file_path)
        if not result['success']: raise RuntimeError(result['error'])
        original=dict(a.recommendation.recommendation_json or {})
        original['analysis_metadata']={
            'model':get_model_info(),
            'explainability':{'model_input_url':result['model_input_url'],'gradcam_version':result['version']},
            'legacy_gradcam_path':p.gradcam_path,
        }
        a.recommendation.recommendation_json=original
        p.gradcam_path=result['overlay_path']
        await db.commit()
        print('Corrected overlay:',result['overlay_path'])

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('analysis_id',type=int)
    asyncio.run(main(parser.parse_args().analysis_id))
