# Skin Health AI — Backend

Real-Time Environmental Skin Health Analyzer using ConvNeXt, Grad-CAM, SHAP, and OpenWeather API.

---

## Requirements

- Python 3.11 or 3.12
- pip

---

## Local setup

### 1. Clone and enter the backend directory

```bash
cd skin-health-ai/backend
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Then open `.env` and set:

| Variable | Required | Description |
|---|---|---|
| `JWT_SECRET_KEY` | **Yes** | Random 64-char secret. Generate with `python -c "import secrets; print(secrets.token_hex(32))"` |
| `OPENWEATHER_API_KEY` | Phase 6+ | Free key from [openweathermap.org](https://openweathermap.org/api) |
| `DATABASE_URL` | Optional | Defaults to SQLite. Set to `postgresql+asyncpg://...` for production |

### 5. Run the development server

```bash
uvicorn app.main:app --reload --port 8000
```

API will be available at:
- `http://localhost:8000` — API root
- `http://localhost:8000/docs` — Swagger UI (development only)
- `http://localhost:8000/redoc` — ReDoc (development only)
- `http://localhost:8000/health` — Health check

---

## Project structure

```
backend/
├── app/
│   ├── main.py              # FastAPI app, CORS, routers, lifespan
│   ├── config.py            # All settings from .env
│   ├── database.py          # Async SQLAlchemy engine + session
│   ├── auth/                # JWT auth: signup, login, get_current_user
│   ├── users/               # User ORM model + Pydantic schemas
│   ├── prediction/          # Image + video prediction (Phase 4, 9)
│   ├── environment/         # OpenWeather integration (Phase 6)
│   ├── explainability/      # Grad-CAM + SHAP (Phase 5, 7)
│   ├── recommendation/      # Medical rec engine + Excel KB (Phase 8)
│   ├── video/               # Frame extraction + aggregation (Phase 9)
│   ├── ml/                  # Model loader, ConvNeXt, transforms (Phase 3–4)
│   └── utils/               # Logger, exceptions, file utils
├── requirements.txt
├── .env.example
└── README.md
```

---

## API endpoints (Phase 1)

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| GET | `/health` | — | Health check |
| POST | `/api/auth/signup` | — | Register new user |
| POST | `/api/auth/login` | — | Login, returns JWT |
| GET | `/api/auth/me` | JWT | Current user profile |

### Example: signup

```bash
curl -X POST http://localhost:8000/api/auth/signup \
  -H "Content-Type: application/json" \
  -d '{"name": "Dr. Jane Smith", "email": "jane@example.com", "password": "SecurePass123"}'
```

### Example: login

```bash
curl -X POST http://localhost:8000/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "jane@example.com", "password": "SecurePass123"}'
```

### Example: protected route

```bash
curl http://localhost:8000/api/auth/me \
  -H "Authorization: Bearer <your_token>"
```

---

## Switching to PostgreSQL

1. Install the async driver: `pip install asyncpg`
2. Update `.env`:
   ```
   DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/skin_health_db
   ```
3. Restart the server — `init_db()` will create all tables.

---

## Medical disclaimer

This application is for **educational and research purposes only**. It does not provide medical diagnoses or replace consultation with a licensed healthcare professional. All AI outputs include an explicit disclaimer and safe language as required by medical AI best practices.
