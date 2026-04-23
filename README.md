# Healthcare Monorepo (Next.js + FastAPI + Chroma)

This repository contains:

- `frontend/`: Next.js web app
- `backend/`: FastAPI API with local vector store (Chroma when available)

## Features

- Endpoints:
  - `POST /ingest`
  - `POST /search`
  - `POST /qa`
  - `POST /prep-pack`
  - `POST /feedback`
  - `POST /recommend-physician`
- Default local vector store via Chroma (auto-fallback to local index on unsupported systems)
- Provider records loaded from `backend/app/data/providers.csv`
- Policy documents loaded from `backend/app/docs/*.txt`
- Citation-aware responses from `/qa`
- Safety guardrails:
  - Non-medical-advice disclaimer
  - Emergency red-flag detection/response

## Project Structure

```text
.
|-- backend/
|   |-- app/
|   |   |-- data/providers.csv
|   |   |-- docs/*.txt
|   |   |-- guardrails.py
|   |   |-- main.py
|   |   |-- models.py
|   |   `-- vectorstore.py
|   |-- requirements.txt
|   `-- run_backend.ps1
|-- frontend/
|   |-- app/
|   |   |-- globals.css
|   |   |-- layout.js
|   |   `-- page.js
|   |-- package.json
|   `-- run_frontend.ps1
|-- run_backend.ps1
`-- run_frontend.ps1
```

## Prerequisites

- Python 3.12
- Node.js 18+

## Run Locally

### 1) Backend

```powershell
cd backend
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Or from repo root:

```powershell
.\run_backend.ps1
```

### 2) Frontend

```powershell
cd frontend
npm install
npm run dev
```

Or from repo root:

```powershell
.\run_frontend.ps1
```

Frontend runs on `http://localhost:3000` and calls backend on `http://localhost:8000`.

## API Usage

### Ingest docs into Chroma

```bash
curl -X POST http://localhost:8000/ingest -H "Content-Type: application/json" -d "{\"rebuild\": true}"
```

### Search

```bash
curl -X POST http://localhost:8000/search -H "Content-Type: application/json" -d "{\"query\":\"referrals\",\"top_k\":3}"
```

### QA (with citations and safety guardrails)

```bash
curl -X POST http://localhost:8000/qa -H "Content-Type: application/json" -d "{\"question\":\"What is our telehealth follow-up policy?\"}"
```

### Prep Pack

```bash
curl -X POST http://localhost:8000/prep-pack -H "Content-Type: application/json" -d "{\"provider_id\":\"P1001\",\"question\":\"what should I review before seeing a diabetes patient?\"}"
```

### Feedback

```bash
curl -X POST http://localhost:8000/feedback -H "Content-Type: application/json" -d "{\"question\":\"...\",\"answer\":\"...\",\"rating\":1,\"comment\":\"helpful\"}"
```

### Physician Recommendation (member perspective)

```bash
curl -X POST http://localhost:8000/recommend-physician -H "Content-Type: application/json" -d "{\"specialty\":\"Primary Care\",\"member_city\":\"Frisco\",\"member_state\":\"TX\",\"member_plan\":\"ppo\",\"top_k\":3,\"max_copay\":40,\"in_network_only\":true,\"accepting_new_patients_only\":true,\"telehealth_required\":false}"
```

Returned details include:
- distance and ranked match score
- accepting new patients
- telehealth enabled
- plan accepted and plan coverage percent
- copay and estimated member cost
- contact/location details

## Notes

- Chroma data persists under `backend/.chroma`.
- `/ingest` should be called after adding or changing files in `backend/app/docs/`.
- On Windows, if Chroma cannot be installed (missing C++ build tools), the API auto-falls back to a local persisted index at `backend/.local_index.json`.
- To enable Chroma later, install C++ Build Tools and run:
  - `pip install -r backend/requirements-chroma.txt`
