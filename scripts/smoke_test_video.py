"""Real-model video smoke test in an isolated temporary database and storage."""
import os
import sys
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))


def main():
    import cv2
    with tempfile.TemporaryDirectory(prefix='skin-health-video-smoke-') as temp:
        os.environ.update({
            'DATABASE_URL':f'sqlite+aiosqlite:///{temp}/test.db',
            'UPLOAD_DIR':f'{temp}/uploads','OUTPUT_DIR':f'{temp}/outputs',
            'DEBUG':'false','APP_ENV':'testing',
        })
        from fastapi.testclient import TestClient
        from app.main import app
        frame=cv2.imread(str(ROOT/'data/raw_images/test/Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions/actinic-cheilitis-sq-cell-lip-9.jpg'))
        path=Path(temp)/'clip.avi'
        height,width=frame.shape[:2]
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),2,(width,height))
        assert writer.isOpened()
        for _ in range(12): writer.write(frame)
        writer.release()
        with TestClient(app) as client:
            signup=client.post('/api/auth/signup',json={'name':'Video Smoke Test','email':'video-smoke@example.com','password':'IsolatedSmokeTest123!'})
            assert signup.status_code==201,signup.text
            headers={'Authorization':'Bearer '+signup.json()['access_token']}
            with path.open('rb') as f:
                result=client.post('/api/predict/video',headers=headers,files={'file':('clip.avi',f,'video/x-msvideo')})
            assert result.status_code==200,result.text
            d=result.json()
            assert d['n_frames_analysed']>0
            assert 0 < d['prediction']['confidence'] < .9
            assert d['explainability']['gradcam_version']=='aligned-input-v2'
            assert not d['explainability']['top_shap_factors']
            detail=client.get(f"/api/history/{d['analysis_id']}",headers=headers).json()
            assert detail['gradcam_frames']==d['gradcam_frames']
            assert detail['n_frames_analysed']==d['n_frames_analysed']
            assert detail['model_info']==d['model_info']
            assert list(Path(temp).glob('outputs/gradcam/*_input.jpg'))
            print('PASS: real-model video upload, aligned frame heatmaps, metadata and history round-trip')

if __name__=='__main__': main()
