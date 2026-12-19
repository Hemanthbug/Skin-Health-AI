# Skin Health AI: Architecture

This document describes the system as it is in the code on `audit/model-errors` (December 2026). The diagrams use [Mermaid](https://mermaid.js.org/), which GitHub renders automatically. Ready-made PNG and SVG copies of every diagram, for slides or reports, are in [`docs/diagrams/`](diagrams/). The `.mmd` files there are the sources; after editing a diagram here, re-export it with `npx @mermaid-js/mermaid-cli -i docs/diagrams/<name>.mmd -o docs/diagrams/<name>.png -t neutral -b white -s 2`.

**In one sentence:** a React web app sends a skin photo (or video) to a FastAPI backend. The backend runs a two-model ensemble (ConvNeXt-Tiny + DINOv2-Base, trained on Dermnet and Fitzpatrick17k), applies two safety policies (a tested confidence level and a melanoma safety rule), explains the result with Grad-CAM, stores everything in a database and returns it to the browser.

---

## 1. System context

Who uses the system, and what it talks to.

```mermaid
flowchart LR
    patient(["👤 Patient / member of public"])
    clinician(["🩺 Clinician<br/>(admin-approved)"])
    admin(["🛡️ Admin"])
    dev(["🛠️ Developer / ML engineer"])

    subgraph SHA["Skin Health AI"]
        web["React web app<br/>(Vite, Tailwind)"]
        api["FastAPI backend<br/>(Python 3.11)"]
    end

    ow[("OpenWeatherMap API<br/>weather, UV, air quality")]
    dm[("DailyMed (NLM)<br/>medicine label images")]
    aad[("AAD guidance pages<br/>(links only)")]

    patient -- "upload photo, read result,<br/>save report" --> web
    clinician -- "reviews shared results,<br/>writes notes" --> web
    admin -- "approves clinicians,<br/>manages roles" --> web
    web -- "REST /api (JWT)" --> api
    api -- "optional local conditions" --> ow
    web -- "label images (reference only)" --> dm
    web -. "links" .-> aad
    dev -- "train / evaluate / calibrate<br/>(offline scripts)" --> api
```

---

## 2. Deployment view (current: one Mac)

```mermaid
flowchart TB
    subgraph Browser
        spa["Single-page app<br/>localhost:5173"]
    end
    subgraph Host["Developer Mac (Apple Silicon)"]
        vite["Vite dev server<br/>proxy /api → :8000"]
        uv["Uvicorn + FastAPI<br/>localhost:8000"]
        gpu["PyTorch on MPS (GPU)"]
        db[("SQLite<br/>skin_health_ai.db")]
        fs[("File storage<br/>uploads/ · outputs/gradcam · outputs/shap · frames")]
        models[("models/candidates/<br/>ensemble-fitz-v1/ensemble.json<br/>+ ConvNeXt + DINOv2 best.pt<br/>+ confidence.json")]
        env[".env<br/>MODEL_PATH, DATABASE_URL,<br/>JWT secret, API keys"]
    end
    spa <--> vite <--> uv
    uv --> gpu
    uv <--> db
    uv <--> fs
    uv -- "loads at startup" --> models
    uv -- "reads" --> env
```

For a public launch, this would become: static frontend on a CDN, backend in a container behind HTTPS, PostgreSQL instead of SQLite, object storage for images with automatic deletion, and secrets in a secrets manager (see section 10).

---

## 3. Backend components (packages)

```mermaid
flowchart TB
    main["main.py<br/>FastAPI app · CORS · startup loads the model"]

    subgraph API["① HTTP layer (routers)"]
        direction LR
        authR["auth/routes<br/>/api/auth"]
        careR["care_team/routes<br/>/api/account · /api/clinician<br/>/api/admin · sharing"]
        predR["prediction/routes<br/>/api/predict · /api/history"]
        envR["environment/routes<br/>/api/environment"]
        kbR["recommendation/routes<br/>/api/knowledge"]
        expR["explainability/routes<br/>/api/explain · /api/files"]
    end

    subgraph SVC["② Services"]
        direction LR
        authS["auth/service + security<br/>bcrypt · JWT · require_roles"]
        predS["prediction/service<br/>image pipeline"]
        vidS["video/service + processor<br/>frames → aggregate"]
        envS["environment/service<br/>OpenWeatherMap client"]
    end

    subgraph POL["③ Safety & guidance policies"]
        direction LR
        conf["ml/confidence_policy<br/>Likely · Not sure · Unconfirmed"]
        safe["recommendation/safety<br/>melanoma rule + warning signs"]
        eng["recommendation/engine<br/>+ guidance · disclaimer"]
        kb["recommendation/disease_knowledge<br/>19-class knowledge base"]
    end

    subgraph ML["④ ML runtime"]
        direction LR
        loader["ml/model_loader<br/>singleton · picks model type"]
        rc["ml/research_classifier<br/>classifier · adapters · ensemble"]
        legacy["ml/image_model<br/>legacy ConvNeXt · predict_image()"]
        cam["explainability/gradcam<br/>+ shap_explainer"]
    end

    subgraph DATA["⑤ Persistence"]
        direction LR
        dbm["database.py<br/>async SQLAlchemy"]
        orm["*/models.py<br/>ORM entities"]
        files["utils/file_utils<br/>upload checks · storage"]
    end

    main --> API
    API --> SVC
    SVC --> POL
    SVC --> ML
    SVC --> DATA
    loader --> rc
    loader --> legacy
```

Routers only call services. The services (mainly `prediction/service` and `video/service`) put together the policies, the ML runtime and persistence. The policies never call the model; they only read its scores.

---

## 4. UML class diagram: ML runtime

```mermaid
classDiagram
    direction LR

    class ModelLoader {
        <<module singleton>>
        -_model : nn.Module
        -_class_mapping : dict~int,str~
        -_model_info : dict
        -_preprocessing : str
        +load_image_model(model_path, class_mapping_path) bool
        +get_image_model() nn.Module
        +get_class_mapping() dict
        +get_inference_transform() Transform
        +get_confidence_policy() dict
        +get_model_info() dict
        -_load_research_candidate(path) bool
        -_load_research_ensemble(path) bool
        -_attach_policy(path) void
    }

    class AppModel {
        <<interface>>
        +backbone
        +num_classes : int
        +forward(x) (logits, embedding)
    }

    class ConvNeXtSkinClassifier {
        <<legacy>>
        +backbone : ConvNeXt-Tiny
        +num_classes : int
        +forward(x) (logits, embedding)
    }

    class ResearchClassifier {
        +backbone : timm model
        +head : Linear
        +scale : float
        +features(x) Tensor
        +forward(x) logits
    }

    class AppModelAdapter {
        +inner : ResearchClassifier
        +forward(x) (logits, features)
    }

    class EnsembleAdapter {
        +members : ModuleList~ResearchClassifier~
        +forward(x) (log mean prob, features)
    }

    class FullImage {
        +size : int
        +call(img) Image
    }

    class ConfidencePolicy {
        <<module>>
        +load_policy(checkpoint, version) dict
        +assess(confidence, policy, input_type) dict
    }

    class MelanomaSafetyRule {
        <<module>>
        +RULE_VERSION = "melanoma-check-v1"
        +SCORE_THRESHOLD = 0.10
        +TOP_RANKS = 3
        +WARNING_SIGNS : list
        +melanoma_safety_alert(scores) dict
    }

    class GradCAM {
        <<module>>
        +generate_gradcam(model, tensor, class_idx, device, image_path) dict
    }

    AppModel <|.. ConvNeXtSkinClassifier
    AppModel <|.. AppModelAdapter
    AppModel <|.. EnsembleAdapter
    AppModelAdapter o-- "1" ResearchClassifier
    EnsembleAdapter o-- "2..*" ResearchClassifier
    ModelLoader --> AppModel : holds one
    ModelLoader ..> ConfidencePolicy : attaches policy
    ModelLoader ..> FullImage : research preprocessing
    GradCAM ..> AppModel : hooks backbone.stages[-1]
```

**Which model is loaded?** `MODEL_PATH` in `.env` decides:

| `MODEL_PATH` points to | Loaded as | Preprocessing |
|---|---|---|
| `ensemble.json` (`research-ensemble-v1`) | `EnsembleAdapter` (current default: ConvNeXt-Tiny + DINOv2-Base; members may mix backbones) | full image, padded to 224 |
| `best.pt` (`research-classifier-v1/v2`) | `AppModelAdapter` | full image, padded to 224 |
| legacy `.pth` + `class_mapping.json` | `ConvNeXtSkinClassifier` | resize 256, center-crop 224 |

`confidence.json` beside the checkpoint is used only if its hash matches the weights.

Grad-CAM hooks `backbone.stages[-1]` on ConvNeXt (7×7 map). A DINOv2 backbone has no stages, so Grad-CAM uses the last block's first LayerNorm and reshapes its patch tokens (16×16 map). An ensemble uses its first member.

---

## 5. UML class diagram: API response schemas

```mermaid
classDiagram
    direction TB
    class ImagePredictionResponse {
        +analysis_id : int
        +input_type : str
        +status : str
        +created_at : datetime
        +journal : dict
        +model_info : dict
    }
    class VideoPredictionResponse {
        +n_frames_total : int
        +n_frames_analysed : int
        +gradcam_frames : list
    }
    class PredictionOut {
        +predicted_class : str
        +confidence : float
        +top_3_predictions : list~TopPrediction~
    }
    class CertaintyOut {
        +status : confident | not_sure | uncalibrated
        +title : str
        +message : str
        +threshold : float
        +tested_accuracy : float
    }
    class SafetyAlertOut {
        +rule_version : str
        +triggered : bool
        +melanoma_score : float
        +reasons : list~str~
        +title, message, next_step, model_limit : str
        +warning_signs : list~WarningSign~
        +source : str
    }
    class TriageOut {
        +status = review_required
        +model_validated = False
        +next_step, emergency_advice, prompt_advice : str
    }
    class ExplainabilityOut {
        +gradcam_image_url : str
        +model_input_url : str
        +shap_plot_url : str
    }
    class RecommendationOut {
        +risk = uncertain
        +summary : str
        +care_steps : list
        +urgent_warning : list
        +disclaimer : str
    }
    class DiseaseContextOut
    class SkinLayerInfo
    class TopPrediction {
        +class_name : str
        +confidence : float
    }

    ImagePredictionResponse *-- PredictionOut
    ImagePredictionResponse *-- SafetyAlertOut
    ImagePredictionResponse *-- TriageOut
    ImagePredictionResponse *-- ExplainabilityOut
    ImagePredictionResponse *-- RecommendationOut
    ImagePredictionResponse *-- DiseaseContextOut
    ImagePredictionResponse *-- SkinLayerInfo
    PredictionOut *-- CertaintyOut
    PredictionOut *-- "3" TopPrediction
    VideoPredictionResponse ..|> ImagePredictionResponse : same fields + video
```

---

## 6. Data model (UML / entity relationship)

```mermaid
erDiagram
    USERS ||--o{ UPLOADED_FILES : uploads
    USERS ||--o{ ANALYSIS_RECORDS : owns
    UPLOADED_FILES ||--o{ ANALYSIS_RECORDS : "analysed in"
    ANALYSIS_RECORDS ||--|| PREDICTION_RESULTS : has
    ANALYSIS_RECORDS ||--|| RECOMMENDATION_RECORDS : has
    ANALYSIS_RECORDS ||--o| ANALYSIS_JOURNALS : "may have"
    ANALYSIS_RECORDS ||--o{ ENVIRONMENT_RECORDS : "may link"
    ANALYSIS_RECORDS ||--o{ REPORT_SHARES : "shared via"
    USERS ||--o{ REPORT_SHARES : "patient / clinician"
    ANALYSIS_RECORDS ||--o{ CLINICIAN_REVIEWS : "reviewed in"
    USERS ||--o{ CLINICIAN_REVIEWS : writes

    USERS {
        int id PK
        string name
        string email UK
        string hashed_password
        string role "patient | clinician | admin"
        string clinician_status "null | pending | approved | rejected"
        datetime created_at
    }
    REPORT_SHARES {
        int id PK
        int analysis_id FK
        int patient_id FK
        int clinician_id FK
        datetime created_at
    }
    CLINICIAN_REVIEWS {
        int id PK
        int analysis_id FK
        int clinician_id FK
        text note
        datetime created_at
    }
    UPLOADED_FILES {
        int id PK
        int user_id FK
        string file_type "image | video"
        string stored_filename UK
        string file_path
        string mime_type
        int file_size
    }
    ANALYSIS_RECORDS {
        int id PK
        int user_id FK
        int uploaded_file_id FK
        string input_type
        string status
        datetime created_at
    }
    PREDICTION_RESULTS {
        int id PK
        int analysis_id FK
        string prediction_class
        float confidence
        json top_3_predictions
        string disease_group
        string risk_level "always uncertain"
        string gradcam_path
        string shap_path
    }
    RECOMMENDATION_RECORDS {
        int id PK
        int analysis_id FK
        text summary
        json care_steps
        json urgent_warning
        text disclaimer
        json recommendation_json "includes analysis_metadata: model, certainty, safety_alert, explainability"
    }
    ANALYSIS_JOURNALS {
        int analysis_id PK, FK
        string tracking_label
        text notes
    }
    ENVIRONMENT_RECORDS {
        int id PK
        int analysis_id FK "nullable"
        float temperature
        float humidity
        float uv_index
        float aqi
        string city
    }
```

`recommendation_json.analysis_metadata` keeps the model version, certainty and safety alert exactly as shown at analysis time, so the history page replays what the user saw.

---

## 6b. Roles and access (three logins, one account system)

Every account signs in through the same login page. The **role** on the account decides what it can do. The backend checks the role from the database on every request (`require_roles`), so a change made by an admin takes effect immediately.

```mermaid
flowchart LR
    signup(["Sign up"]) --> patient["Patient<br/>(every new account)"]
    signup -. "ticks 'request clinician access'" .-> pending["Patient<br/>clinician_status = pending"]
    pending -- "admin approves" --> clinician["Clinician"]
    pending -- "admin rejects" --> patient
    script(["scripts/set_user_role.py<br/>(first admin only)"]) --> admin["Admin"]

    patient -- "shares one analysis" --> share[("report_shares")]
    share -- "grants read access" --> clinician
    clinician -- "writes note" --> review[("clinician_reviews")]
    review -- "visible to" --> patient
    admin -- "changes roles" --> patient & clinician
```

| | Patient | Clinician | Admin |
|---|---|---|---|
| Analyse own photos and videos, history, reports | ✅ | ✅ | ✅ |
| Share own analysis with an approved clinician, and remove access | ✅ | ✅ | ✅ |
| Read analyses shared with them, and add notes | ❌ | ✅ (only those shared with them) | ❌ |
| Approve clinicians, change roles | ❌ | ❌ | ✅ (not their own role) |
| Read other people's photos or results | ❌ | Only when shared | ❌ |

**Rules**
- Nobody can choose clinician or admin at sign-up. The first admin is set from the command line on the server.
- An admin manages accounts but can't open patients' results. This keeps the account manager separate from the medical data.
- A clinician who is demoted, or whose access a patient removes, loses access straight away. Notes already written stay in the patient's record.

---

## 7. Sequence diagram: analysing a photo

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant W as React app<br/>(Upload → Result)
    participant R as /api/predict/image
    participant S as prediction/service
    participant F as file_utils
    participant M as model_loader<br/>(EnsembleAdapter)
    participant P as confidence_policy
    participant A as safety (melanoma rule)
    participant E as recommendation/engine
    participant G as gradcam
    participant D as Database

    U->>W: choose photo, crop/rotate in ImageCropper
    W->>R: POST multipart image + JWT
    R->>S: run_image_prediction(file, user)
    S->>F: validate type/size, save to uploads/
    S->>M: get_inference_transform(), model(tensor)
    M-->>S: probabilities for all 19 classes
    S->>P: assess(top score, policy)
    P-->>S: Likely match / Not sure / Unconfirmed
    S->>A: melanoma_safety_alert(all class scores)
    A-->>S: triggered? + reasons + warning signs
    S->>E: build_recommendation(...)
    E-->>S: review-only guidance + disclaimer
    S->>G: generate_gradcam(model, tensor, class)
    G-->>S: heatmap overlay URL
    S->>D: save file, analysis, prediction, recommendation (+metadata)
    S-->>R: ImagePredictionResponse
    R-->>W: JSON
    W->>U: Result page: safety alert, predictions + certainty,<br/>heatmap, medicine reference, report download
```

---

## 8. Activity diagram: how the result page decides what to show

```mermaid
flowchart TD
    start([Class scores for all 19 classes]) --> top3{"Melanoma/moles class<br/>in top 3, or score ≥ 10%?"}
    top3 -- yes --> alert["🔴 Red banner: 'Have this spot checked<br/>for skin cancer' (shown above results)<br/>Medicine examples hidden"]
    top3 -- no --> check["Warning-sign checklist shown<br/>below results"]
    check --> ticked{"User ticks any<br/>warning sign?"}
    ticked -- yes --> alert
    ticked -- no --> conf

    alert --> conf{"Model has a valid<br/>confidence.json, and input is a photo?"}
    conf -- no --> unc["ℹ️ 'Unconfirmed result'"]
    conf -- yes --> thr{"Top score ≥ tested<br/>threshold (42.4%)?"}
    thr -- yes --> likely["✅ 'Likely match: X'<br/>right ~91% of the time in testing"]
    thr -- no --> unsure["❓ 'Not sure': retake photo<br/>or see a clinician"]

    unc & likely & unsure --> always["Always shown: top-3 list, Grad-CAM,<br/>emergency symptoms, disclaimer,<br/>medicine reference (not a prescription)"]
```

---

## 9. Frontend structure

```mermaid
flowchart LR
    subgraph Pages
        landing[Landing]
        login[Login / Signup]
        dash[Dashboard]
        upload[Upload]
        result[Result]
        history[History]
        profile[Profile]
    end
    subgraph Components
        cropper[ImageCropper]
        envc[EnvironmentCard]
        summary[PredictionSummary<br/>+ certainty]
        safety[SafetyAlert]
        expl[ExplanationPanel / GradCamViewer]
        meds[MedicineLibrary]
        journal[AnalysisJournal]
        table[HistoryTable / AnalysisComparison]
    end
    subgraph Utils
        client["api/client.js<br/>axios, JWT interceptor"]
        reports["utils/reports.js<br/>text report, CSV"]
        medsdata["utils/medicines.js<br/>DailyMed references"]
        crop["utils/cropGeometry.js"]
    end
    upload --> cropper & envc
    cropper --> crop
    result --> summary & safety & expl & meds & journal
    history --> table
    meds --> medsdata & reports
    Pages --> client
```

Routes: `/`, `/login`, `/signup`, and the login-protected `/dashboard`, `/upload`, `/result/:id`, `/history` and `/profile`.

---

## 10. Offline ML pipeline (training → app)

```mermaid
flowchart LR
    subgraph Data
        raw[("Dermnet-derived<br/>data/raw_images")]
        fitz[("Fitzpatrick17k<br/>skin types I–VI<br/>(research use, local only)")]
        ham[("HAM10000<br/>dermoscopy")]
        ddi[("DDI<br/>clinical, skin tones I–VI<br/>(evaluation only)")]
    end
    audit["audit_model_errors.py<br/>prepare_review_dataset.py<br/>pixel-hash dedup"]
    split["split.json<br/>train 1817 · val 455 · test 682"]
    prep["prepare_fitzpatrick.py<br/>label map · dHash dedup<br/>train 7579 · val 1622 · test 1590"]
    bench["compare_backbones.py<br/>frozen linear probes,<br/>cross-source test"]
    ft["finetune_classifier.py --fitz<br/>ConvNeXt-Tiny · DINOv2-Base"]
    ens["ensemble-fitz-v1<br/>(2 members)"]
    cal["calibrate_confidence.py --fitz<br/>threshold on val, test once"]
    melc["eval_melanoma_ddi.py<br/>skin-tone melanoma check"]
    app(["App: MODEL_PATH"])

    raw --> audit --> split --> bench & ft
    fitz --> prep --> bench & ft
    ham -. "experiment only" .-> ft
    ft --> ens --> cal --> app
    ens --> melc
    ddi --> melc
```

**Rules the pipeline follows**
- Models and thresholds are chosen on validation only, and the test split is scored once.
- DDI is never used for training.
- Weights and restricted datasets are never committed to git.

---

## 11. Key design decisions

| Decision | Why |
|---|---|
| One `MODEL_PATH` switch for legacy, single and ensemble models | Swap models without code changes, and roll back instantly |
| ConvNeXt + DINOv2 ensemble trained with Fitzpatrick17k as default | Same Dermnet accuracy as the old five-model ensemble (73.5% vs 74.2%), but 72.4% vs 22.3% on Fitzpatrick17k photos, and 18 of 21 DDI melanomas flagged instead of 3. About 90% accurate on the two-thirds of photos answered "likely" |
| DINOv2 instead of ConvNeXt V2 | ConvNeXt V2 scored slightly higher, but its weights are non-commercial only. DINOv2 is Apache-2.0 and held up best on photos from a source it never saw |
| "Likely / Not sure" from a tested threshold | Shows confident answers only when they were right about 90% of the time in testing |
| Melanoma rule independent of the top prediction, plus a user checklist | The model misses most clinical melanomas, so the checklist catches what the model can't see |
| Risk always "uncertain"; no automatic prescription | The model has not passed clinical validation |
| Metadata snapshot per analysis | History shows exactly what the user saw, even after a model change |
| Photos and heatmaps only through signed links that expire after 1 hour | `<img>` tags can't send the login token, so the API signs each link after checking who may see the analysis. There are no public file folders |
| Grad-CAM explains the result, but isn't presented as a lesion outline | It is a coarse 7×7 class-activation map, not segmentation |

## 12. Known gaps (before public launch)

- Roles exist, but clinician approval is a manual admin step. There is no licence-verification service yet.
- SQLite and local file storage. Move to PostgreSQL and object storage with a retention policy.
- Single process that holds the model. A production deployment needs a worker or GPU service, rate limiting and HTTPS.
- No clinician has reviewed the guidance text yet. Regulatory (FDA) and licensing review are still needed.
- Training data: about 9.4k images (Dermnet + Fitzpatrick17k). The Fitzpatrick17k label mapping needs clinician review, and there is no test set from a source the model never trained on (SCIN would provide one).
