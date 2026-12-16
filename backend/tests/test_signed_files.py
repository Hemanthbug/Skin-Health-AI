"""Photos and heatmaps are reachable only through signed, expiring links."""
import time
import uuid
from pathlib import Path

import pytest

from app.utils import signed_files as sf


def test_sign_and_verify_round_trip():
    url = sf.sign("gradcam", "a_overlay.jpg", now=1000)
    path, query = url.split("?")
    params = dict(p.split("=") for p in query.split("&"))
    assert path == "/api/files/gradcam/a_overlay.jpg"
    assert sf.verify("gradcam", "a_overlay.jpg", int(params["exp"]), params["sig"], now=1000)
    # Any change breaks it: other file, other folder, later time, other signature.
    assert not sf.verify("gradcam", "b_overlay.jpg", int(params["exp"]), params["sig"], now=1000)
    assert not sf.verify("uploads", "a_overlay.jpg", int(params["exp"]), params["sig"], now=1000)
    assert not sf.verify("gradcam", "a_overlay.jpg", int(params["exp"]) + 1, params["sig"], now=1000)
    assert not sf.verify("gradcam", "a_overlay.jpg", int(params["exp"]), "0" * 64, now=1000)
    assert not sf.verify("gradcam", "a_overlay.jpg", int(params["exp"]), params["sig"],
                         now=1000 + sf.LINK_LIFETIME_SECONDS + 1)


def test_path_tricks_are_rejected():
    for name in ("../secret.jpg", "a/b.jpg", "..", ""):
        assert not sf.safe_filename(name)
        assert sf.sign_url(f"/outputs/gradcam/{name}") == f"/outputs/gradcam/{name}"


def test_only_server_url_fields_are_signed():
    signed = sf.sign_urls({
        "explainability": {"gradcam_image_url": "/outputs/gradcam/x.jpg", "model_input_url": None},
        "gradcam_frames": [{"overlay_url": "/outputs/frames/f.jpg", "timestamp_sec": 2}],
        "journal": {"notes": "/outputs/gradcam/someone_else.jpg"},
        "source_url": "https://www.aad.org/x",
    })
    assert signed["explainability"]["gradcam_image_url"].startswith("/api/files/gradcam/x.jpg?exp=")
    assert signed["explainability"]["model_input_url"] is None
    assert signed["gradcam_frames"][0]["overlay_url"].startswith("/api/files/frames/f.jpg?exp=")
    # User-written text is never turned into a working link.
    assert signed["journal"]["notes"] == "/outputs/gradcam/someone_else.jpg"
    assert signed["source_url"] == "https://www.aad.org/x"


def _write_gradcam(name: str) -> Path:
    from app.config import get_settings
    folder = Path(get_settings().output_dir) / "gradcam"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
    return path


@pytest.mark.asyncio
class TestFileEndpoints:

    async def test_signed_link_works_without_login(self, client):
        name = f"{uuid.uuid4().hex}_overlay.jpg"
        _write_gradcam(name)
        r = await client.get(sf.sign("gradcam", name))
        assert r.status_code == 200 and r.content.startswith(b"\xff\xd8")

    async def test_unsigned_expired_and_tampered_links_fail(self, client, auth_headers):
        name = f"{uuid.uuid4().hex}_overlay.jpg"
        _write_gradcam(name)
        # Logging in is not enough without a signature.
        assert (await client.get(f"/api/files/gradcam/{name}", headers=auth_headers)).status_code == 404
        expired = sf.sign("gradcam", name, now=time.time() - 2 * sf.LINK_LIFETIME_SECONDS)
        assert (await client.get(expired)).status_code == 404
        other = sf.sign("gradcam", name).replace(name, "other.jpg")
        assert (await client.get(other)).status_code == 404
        assert (await client.get(sf.sign("secrets", name))).status_code == 404

    async def test_old_public_folders_are_gone(self, client):
        name = f"{uuid.uuid4().hex}_overlay.jpg"
        _write_gradcam(name)
        assert (await client.get(f"/outputs/gradcam/{name}")).status_code == 404
        assert (await client.get("/uploads/images/anything.jpg")).status_code == 404

    async def test_history_and_shared_case_return_working_signed_links(self, client):
        from tests.test_roles import _analysis, _clinician, _signup
        from app.database import AsyncSessionLocal
        from app.prediction.models import PredictionResult
        from sqlalchemy import select

        name = f"{uuid.uuid4().hex}_overlay.jpg"
        path = _write_gradcam(name)
        patient_h, patient = await _signup(client)
        doc_h, doc = await _clinician(client)
        rid = await _analysis(patient["id"])
        async with AsyncSessionLocal() as db:
            pred = (await db.execute(select(PredictionResult).where(PredictionResult.analysis_id == rid))).scalar_one()
            pred.gradcam_path = str(path)
            await db.commit()

        own = (await client.get(f"/api/history/{rid}", headers=patient_h)).json()
        url = own["explainability"]["gradcam_image_url"]
        assert url.startswith(f"/api/files/gradcam/{name}?exp=")
        assert (await client.get(url)).status_code == 200

        await client.post(f"/api/history/{rid}/sharing", headers=patient_h, json={"clinician_id": doc["id"]})
        case = (await client.get(f"/api/clinician/cases/{rid}", headers=doc_h)).json()
        assert (await client.get(case["explainability"]["gradcam_image_url"])).status_code == 200
