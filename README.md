# Skin-Health-AI

Research image analysis using a ConvNeXt classifier, aligned Grad-CAM views,
optional local weather, a follow-up journal, comparison, and report export.

**December 2026 update:** the local app uses a refitted 19-class classification head.
The original checkpoint is preserved. Environmental SHAP has been disabled because
the previous synthetic surrogate did not explain the image classifier.
See [the system architecture and UML diagrams](docs/ARCHITECTURE.md) for how the parts fit together.
See [the model audit](docs/MODEL_CARD.md) for metrics, limitations, and reproduction.
The [latest error audit](docs/MODEL_ERROR_AUDIT.md) records remaining failure modes
and the local review-queue workflow. The [dataset structure review](docs/DATASET_REVIEW.md)
corrects ambiguous nested-folder labels in the earlier evaluation.

New workflow: upload → optionally crop the area → compare the exact model input
with class activation → save observations → compare two analyses in History.
Results offer text report download and browser Print / Save PDF. History exports
the currently displayed page as CSV. Model scores do not measure healing.

---

## Architecture

```
User → React Frontend (Vite + Tailwind)
         ↓ JWT-authenticated REST
       FastAPI Backend
         ├── ConvNeXt-Tiny classifier (19 research categories)
         ├── Grad-CAM heatmap explainability
         ├── Follow-up journal, comparison, and report export
         ├── OpenWeather API (temperature, humidity, UV, AQI, PM2.5, PM10)
         ├── Excel disease knowledge base (20 disease records)
         ├── Medical recommendation engine (safe language)
         └── SQLite / PostgreSQL database
```

---

## Quick start (local development)

### Run this existing checkout

With the existing root `venv/`, `.env`, and frontend dependencies installed:

```bash
./start.sh
```

Open http://127.0.0.1:5173. Press Ctrl+C to stop both services.
The launcher runs from the project root so model, data, and database paths resolve consistently.
The supplied checkpoint has 19 prediction classes; the knowledge base contains 20 disease records.

### Prerequisites
- Python 3.11+
- Node.js 20+
- Git

### 1. Set up a fresh clone

Clone the repository, then run setup from its root:

```bash
git clone https://github.com/Hemanthbug/Skin-Health-AI.git
cd Skin-Health-AI
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r backend/requirements.txt
cp .env.example .env
python -c 'import secrets; print(secrets.token_hex(32))'
```

Use the generated value for `JWT_SECRET_KEY` in the root `.env`. Add an
`OPENWEATHER_API_KEY` only if using weather. Never commit the real `.env`.

```bash
cd frontend
npm ci
cd ..
./start.sh
```

App: http://127.0.0.1:5173 · API docs: http://127.0.0.1:8000/docs

### 2. Restore research artifacts separately

See [team model and dataset setup](docs/TEAM_SETUP.md) for the artifact manifest,
checksum verification and official dataset access instructions.

The GitHub repository contains code, tests, documentation and class labels.
It deliberately excludes model weights, datasets, uploaded patient images,
heatmaps, databases, credentials and generated experiment outputs.

To enable predictions, provision an authorized checkpoint matching
`models/class_mapping.json`, and set `MODEL_PATH` in `.env`. The current default is
`MODEL_PATH=models/candidates/ensemble-fitz-v1/ensemble.json` (ConvNeXt-Tiny + DINOv2-Base,
trained on Dermnet + Fitzpatrick17k; see [the classifier benchmark](docs/CLASSIFIER_BENCHMARK.md)).
No model weights, including these and older checkpoints such as
`models/candidates/head-refit/convnext_skin_best.pth`, are included in GitHub. Set `DISEASE_KB_PATH` to an authorized copy of the knowledge
spreadsheet if using it. Missing model files do not produce real predictions.
See [model limitations](docs/MODEL_CARD.md) and [triage evaluation](docs/TRIAGE_STATUS.md).
Keep research data in private, appropriately licensed storage; do not add it to Git.

### 3. Train the model (required for predictions)

```bash
cd skin-health-ai

# Place dataset at:
# data/raw_images/train/<class_folder>/
# data/raw_images/test/<class_folder>/

# Optional: place Excel knowledge base at:
# data/skin_disease_features.xlsx

python notebooks/02_train_convnext.py
# OR open notebooks/02_train_convnext.ipynb in Jupyter
```

Training outputs saved to `models/`:
- `convnext_skin_best.pth` — best model checkpoint
- `class_mapping.json` — class index mapping
- `training_history.json` — per-epoch metrics
- `confusion_matrix.png` — test set confusion matrix
- `classification_report.txt` — per-class precision/recall/F1

---

## API endpoints

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| GET | `/health` | — | Health check |
| POST | `/api/auth/signup` | — | Create account |
| POST | `/api/auth/login` | — | Login → JWT |
| GET | `/api/auth/me` | JWT | Current user |
| POST | `/api/predict/image` | JWT | Skin image → full analysis |
| POST | `/api/predict/video` | JWT | Skin video → frame analysis |
| GET | `/api/history` | JWT | Past analyses |
| GET | `/api/history/{id}` | JWT | Single analysis |
| POST | `/api/environment/by-location` | JWT | Env data by GPS |
| POST | `/api/environment/by-city` | JWT | Env data by city |
| POST | `/api/environment/by-zip` | JWT | Env data by ZIP |
| GET | `/api/environment/current` | JWT | Last env record |
| GET | `/api/knowledge/diseases` | JWT | All 20 disease records |
| GET | `/api/knowledge/disease/{name}` | JWT | Single disease record |
| GET | `/api/files/{gradcam\|frames\|uploads}/{file}?exp=…&sig=…` | Signed link | Serve a photo or heatmap. Links come from result responses and expire after 1 hour |
| POST | `/api/account/clinician-request` | JWT | Ask an admin for clinician access |
| GET/POST | `/api/history/{id}/sharing` | JWT (owner) | See or add clinicians who can view an analysis |
| DELETE | `/api/history/{id}/sharing/{clinician_id}` | JWT (owner) | Remove a clinician's access |
| GET | `/api/clinician/cases` | Clinician | Analyses shared with me |
| GET | `/api/clinician/cases/{id}` | Clinician | Full shared result |
| GET/POST | `/api/clinician/cases/{id}/reviews` | Clinician | Read or add review notes |
| GET | `/api/admin/users` | Admin | List accounts (`?pending_only=true`) |
| POST | `/api/admin/users/{id}/clinician-decision` | Admin | Approve or reject a clinician |
| PUT | `/api/admin/users/{id}/role` | Admin | Change a role |

### Roles

There are three roles: **Patient** (every new account), **Clinician** (approved by an admin) and **Admin**. All three use the same login page. Create the first admin from the command line, after signing up in the app:

```bash
venv/bin/python scripts/set_user_role.py you@example.com admin
```

After that, admins approve clinicians on the Admin page. Details: [docs/ARCHITECTURE.md §6b](docs/ARCHITECTURE.md#6b-roles-and-access-three-logins-one-account-system).

---

## Running tests

```bash
cd backend
pip install pytest pytest-asyncio httpx
pytest tests/ -v
```

84 tests covering: auth, knowledge base, environment, prediction pipeline,
security hardening, ML units, SHAP, Grad-CAM, video processor.

---

## Project structure

```
skin-health-ai/
├── backend/
│   ├── app/
│   │   ├── auth/           JWT auth (signup, login, /me)
│   │   ├── users/          User ORM model
│   │   ├── prediction/     Image + video prediction pipeline
│   │   ├── environment/    OpenWeather integration + risk logic
│   │   ├── explainability/ Grad-CAM + SHAP
│   │   ├── recommendation/ Medical rec engine + disease KB
│   │   ├── video/          Frame extraction + aggregation
│   │   ├── ml/             ConvNeXt model + transforms
│   │   ├── utils/          Logger, exceptions, file utils
│   │   ├── main.py         FastAPI app entry point
│   │   ├── config.py       Settings from .env
│   │   └── database.py     Async SQLAlchemy
│   ├── tests/              71 pytest tests
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── pages/          8 pages (Landing → Result → History)
│   │   ├── components/     Reusable UI components
│   │   ├── api/            Axios client + JWT interceptor
│   │   └── hooks/          useAuth context
│   ├── Dockerfile
│   └── package.json
├── notebooks/
│   └── 02_train_convnext.py / .ipynb
├── models/                 Saved model checkpoints
├── data/                   Dataset + Excel KB
├── uploads/                Uploaded images/videos
├── outputs/                Grad-CAM, SHAP, frames
├── docker-compose.yml
└── nginx.conf
```

---

## Docker deployment

```bash
# Build and start all services
docker-compose up --build -d

# View logs
docker-compose logs -f backend

# Stop
docker-compose down
```

---

## Technology stack

| Layer | Technology |
|---|---|
| Deep learning | PyTorch, ConvNeXt-Tiny (timm), ImageNet pretrained |
| Image XAI | Grad-CAM (hook-based, backward pass) |
| Tabular XAI | Unavailable: the classifier has image inputs only |
| Backend | FastAPI, SQLAlchemy (async), SQLite/PostgreSQL |
| Auth | JWT (python-jose), bcrypt (passlib) |
| Environment | OpenWeather API (weather + UV + air pollution) |
| Disease KB | Excel → 20 structured disease records |
| Frontend | React 18, Vite, Tailwind CSS, Recharts |
| Testing | pytest, pytest-asyncio, httpx |
| Deployment | Docker, Docker Compose, nginx |

---

## Medical disclaimer

This application is for **educational and research purposes only**.
It does not provide medical diagnoses or replace consultation with a
licensed dermatologist. All AI outputs include explicit safe language
and disclaimers. Never use this system as a substitute for professional
medical advice.

## Current analysis behavior

The app shows experimental condition rankings, uncalibrated model scores and image heatmaps. It includes a manually browsed US OTC medicine reference library with published packaging and source-linked label summaries. It does not diagnose, prescribe from predictions, or issue disease-table risk labels. Neither experimental triage checkpoint is active. See [triage status and evaluation](docs/TRIAGE_STATUS.md) for results and limitations.
