"""Three roles: patient (default), clinician (admin-approved), admin."""
import uuid

import pytest

MELANOMA = "Melanoma Skin Cancer Nevi and Moles"


async def _signup(client, **extra):
    email = f"role_{uuid.uuid4().hex[:8]}@example.com"
    r = await client.post("/api/auth/signup", json={
        "name": "Role Tester", "email": email, "password": "TestPass123", **extra,
    })
    assert r.status_code == 201, r.text
    body = r.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body["user"]


async def _set_role(user_id, role, status=None):
    """Test-only shortcut for what scripts/set_user_role.py does."""
    from app.database import AsyncSessionLocal
    from app.users.models import User
    async with AsyncSessionLocal() as db:
        user = await db.get(User, user_id)
        user.role, user.clinician_status = role, status
        await db.commit()


async def _analysis(owner_id, predicted=MELANOMA):
    """Store a finished analysis directly, so no model is needed."""
    from app.database import AsyncSessionLocal
    from app.prediction.models import AnalysisRecord, PredictionResult, UploadedFile
    async with AsyncSessionLocal() as db:
        f = UploadedFile(user_id=owner_id, file_type="image", original_filename="a.jpg",
                         stored_filename=f"{uuid.uuid4().hex}.jpg", file_path="uploads/images/a.jpg")
        db.add(f)
        await db.flush()
        a = AnalysisRecord(user_id=owner_id, uploaded_file_id=f.id, input_type="image")
        db.add(a)
        await db.flush()
        db.add(PredictionResult(analysis_id=a.id, prediction_class=predicted, confidence=0.61,
                                top_3_predictions=[{"class_name": predicted, "confidence": 0.61}]))
        await db.commit()
        return a.id


async def _admin(client):
    headers, user = await _signup(client)
    await _set_role(user["id"], "admin")
    return headers, user


async def _clinician(client):
    headers, user = await _signup(client)
    await _set_role(user["id"], "clinician", "approved")
    return headers, user


@pytest.mark.asyncio
class TestRoles:

    async def test_signup_is_always_a_patient(self, client):
        # Extra fields such as "role" are ignored; nobody can pick a role at sign-up.
        _, user = await _signup(client, role="admin")
        assert user["role"] == "patient"
        assert user["clinician_status"] is None

    async def test_clinician_request_at_signup_stays_patient_until_approved(self, client):
        headers, user = await _signup(client, request_clinician=True)
        assert user["role"] == "patient" and user["clinician_status"] == "pending"
        assert (await client.get("/api/clinician/cases", headers=headers)).status_code == 403

    async def test_admin_approves_clinician(self, client):
        admin_h, _ = await _admin(client)
        doc_h, doc = await _signup(client, request_clinician=True)

        pending = (await client.get("/api/admin/users?pending_only=true", headers=admin_h)).json()
        assert doc["id"] in [u["id"] for u in pending]

        r = await client.post(f"/api/admin/users/{doc['id']}/clinician-decision",
                              headers=admin_h, json={"approve": True})
        assert r.status_code == 200
        assert r.json()["role"] == "clinician" and r.json()["clinician_status"] == "approved"
        # Takes effect immediately, with the same token.
        assert (await client.get("/api/auth/me", headers=doc_h)).json()["role"] == "clinician"
        assert (await client.get("/api/clinician/cases", headers=doc_h)).status_code == 200

        again = await client.post(f"/api/admin/users/{doc['id']}/clinician-decision",
                                  headers=admin_h, json={"approve": True})
        assert again.status_code == 409

    async def test_admin_rejects_clinician(self, client):
        admin_h, _ = await _admin(client)
        _, doc = await _signup(client, request_clinician=True)
        r = await client.post(f"/api/admin/users/{doc['id']}/clinician-decision",
                              headers=admin_h, json={"approve": False})
        assert r.json()["role"] == "patient" and r.json()["clinician_status"] == "rejected"

    async def test_existing_patient_can_request_later(self, client):
        headers, _ = await _signup(client)
        r = await client.post("/api/account/clinician-request", headers=headers)
        assert r.status_code == 200 and r.json()["clinician_status"] == "pending"

    async def test_only_admins_reach_admin_routes(self, client):
        patient_h, patient = await _signup(client)
        doc_h, _ = await _clinician(client)
        for h in (patient_h, doc_h):
            assert (await client.get("/api/admin/users", headers=h)).status_code == 403
            r = await client.put(f"/api/admin/users/{patient['id']}/role", headers=h, json={"role": "admin"})
            assert r.status_code == 403
        assert (await client.get("/api/admin/users")).status_code == 401

    async def test_admin_cannot_change_own_role(self, client):
        admin_h, admin = await _admin(client)
        r = await client.put(f"/api/admin/users/{admin['id']}/role", headers=admin_h, json={"role": "patient"})
        assert r.status_code == 409

    async def test_admin_sets_and_removes_roles(self, client):
        admin_h, _ = await _admin(client)
        _, user = await _signup(client)
        r = await client.put(f"/api/admin/users/{user['id']}/role", headers=admin_h, json={"role": "clinician"})
        assert r.json()["role"] == "clinician" and r.json()["clinician_status"] == "approved"
        r = await client.put(f"/api/admin/users/{user['id']}/role", headers=admin_h, json={"role": "patient"})
        assert r.json()["role"] == "patient" and r.json()["clinician_status"] is None
        bad = await client.put(f"/api/admin/users/{user['id']}/role", headers=admin_h, json={"role": "owner"})
        assert bad.status_code == 422


@pytest.mark.asyncio
class TestSharing:

    async def test_share_review_and_unshare(self, client):
        patient_h, patient = await _signup(client)
        doc_h, doc = await _clinician(client)
        rid = await _analysis(patient["id"])

        # Before sharing, the clinician can't see it.
        assert (await client.get(f"/api/clinician/cases/{rid}", headers=doc_h)).status_code == 404

        available = (await client.get("/api/history/clinicians/available", headers=patient_h)).json()
        assert doc["id"] in [c["id"] for c in available]

        r = await client.post(f"/api/history/{rid}/sharing", headers=patient_h, json={"clinician_id": doc["id"]})
        assert r.status_code == 201
        assert [s["clinician_id"] for s in r.json()["shares"]] == [doc["id"]]
        # Sharing twice doesn't duplicate.
        r = await client.post(f"/api/history/{rid}/sharing", headers=patient_h, json={"clinician_id": doc["id"]})
        assert len(r.json()["shares"]) == 1

        cases = (await client.get("/api/clinician/cases", headers=doc_h)).json()["items"]
        case = next(c for c in cases if c["analysis_id"] == rid)
        assert case["melanoma_alert"] is True and case["review_count"] == 0

        detail = await client.get(f"/api/clinician/cases/{rid}", headers=doc_h)
        assert detail.status_code == 200
        assert detail.json()["prediction"]["predicted_class"] == MELANOMA

        r = await client.post(f"/api/clinician/cases/{rid}/reviews", headers=doc_h,
                              json={"note": "Please book an in-person skin check."})
        assert r.status_code == 201 and r.json()[0]["note"] == "Please book an in-person skin check."
        blank = await client.post(f"/api/clinician/cases/{rid}/reviews", headers=doc_h, json={"note": "  "})
        assert blank.status_code == 422

        # The patient sees the note.
        status = (await client.get(f"/api/history/{rid}/sharing", headers=patient_h)).json()
        assert status["reviews"][0]["clinician_name"] == "Role Tester"

        # After unsharing, access ends, but the note stays in the patient's record.
        r = await client.delete(f"/api/history/{rid}/sharing/{doc['id']}", headers=patient_h)
        assert r.json()["shares"] == [] and len(r.json()["reviews"]) == 1
        assert (await client.get(f"/api/clinician/cases/{rid}", headers=doc_h)).status_code == 404
        assert (await client.post(f"/api/clinician/cases/{rid}/reviews", headers=doc_h,
                                  json={"note": "late"})).status_code == 404

    async def test_cannot_share_with_non_clinician_or_others_analysis(self, client):
        patient_h, patient = await _signup(client)
        _, other = await _signup(client)
        other_h, _ = await _signup(client)
        _, doc = await _clinician(client)
        rid = await _analysis(patient["id"])

        r = await client.post(f"/api/history/{rid}/sharing", headers=patient_h, json={"clinician_id": other["id"]})
        assert r.status_code == 404
        r = await client.post(f"/api/history/{rid}/sharing", headers=other_h, json={"clinician_id": doc["id"]})
        assert r.status_code == 404
        assert (await client.get(f"/api/history/{rid}/sharing", headers=other_h)).status_code == 404

    async def test_clinician_sees_only_own_shares(self, client):
        patient_h, patient = await _signup(client)
        doc_a_h, doc_a = await _clinician(client)
        doc_b_h, _ = await _clinician(client)
        rid = await _analysis(patient["id"])
        await client.post(f"/api/history/{rid}/sharing", headers=patient_h, json={"clinician_id": doc_a["id"]})

        assert (await client.get(f"/api/clinician/cases/{rid}", headers=doc_a_h)).status_code == 200
        assert (await client.get(f"/api/clinician/cases/{rid}", headers=doc_b_h)).status_code == 404
        ids = [c["analysis_id"] for c in (await client.get("/api/clinician/cases", headers=doc_b_h)).json()["items"]]
        assert rid not in ids

    async def test_demoted_clinician_loses_access(self, client):
        patient_h, patient = await _signup(client)
        doc_h, doc = await _clinician(client)
        rid = await _analysis(patient["id"])
        await client.post(f"/api/history/{rid}/sharing", headers=patient_h, json={"clinician_id": doc["id"]})
        await _set_role(doc["id"], "patient")
        assert (await client.get(f"/api/clinician/cases/{rid}", headers=doc_h)).status_code == 403

    async def test_admin_role_does_not_open_patient_results(self, client):
        _, patient = await _signup(client)
        admin_h, _ = await _admin(client)
        rid = await _analysis(patient["id"])
        assert (await client.get(f"/api/history/{rid}", headers=admin_h)).status_code == 404
        assert (await client.get(f"/api/clinician/cases/{rid}", headers=admin_h)).status_code == 403


def test_old_database_gets_role_columns(tmp_path):
    """A users table created before roles existed is upgraded in place."""
    import sqlite3
    from sqlalchemy import create_engine
    from app.database import _add_missing_user_columns

    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, email TEXT, hashed_password TEXT)")
    con.execute("INSERT INTO users (name, email, hashed_password) VALUES ('Old', 'old@example.com', 'x')")
    con.commit()
    con.close()

    engine = create_engine(f"sqlite:///{db}")
    with engine.begin() as conn:
        _add_missing_user_columns(conn)
        _add_missing_user_columns(conn)  # running twice is safe
    con = sqlite3.connect(db)
    assert con.execute("SELECT role, clinician_status FROM users").fetchone() == ("patient", None)
