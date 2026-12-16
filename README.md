# Gender Vision AI

Industry-style monorepo: **Next.js GUI** + **FastAPI inference API** on one Vercel project via [Services](https://vercel.com/docs/services).

## Architecture

| Service | Root | Public? | Role |
|---------|------|---------|------|
| `web` | `web/` | Yes — `/(.*)` | Next.js UI (on-device ONNX + API mode) |
| `api` | `api/` | Yes — `/api/(.*)` | FastAPI health / model / predict |

**Binding:** `web` → `api` as `API_URL` (internal URL for server-side fetches; does not expose the API by itself).

```
Browser ──► /              ──► web (Next.js)
Browser ──► /api/v1/*      ──► api (FastAPI)
web SSR ──► API_URL/health ──► api (private binding)
```

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Liveness + model present |
| `GET` | `/api/v1/model` | Model metadata |
| `POST` | `/api/v1/predict` | Multipart `file` → gender scores |
| — | `/api/docs` | OpenAPI UI |

## Deploy on Vercel

1. Import `https://github.com/DrMufi/Smart-Gender-Recognition-Using-AI`
2. **Root Directory:** repository root (where `vercel.json` lives) — do **not** set it to `web`
3. Deploy

Or CLI from repo root:

```powershell
npx vercel --yes
```

Local multi-service:

```powershell
npx vercel dev
```

## Local development (split)

```powershell
# UI only
cd web
npm install
npm run dev

# API only (from repo root)
cd api
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

## Training / model refresh

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\export_tfjs.py
python scripts\export_onnx.py
Copy-Item web\public\model\gender.onnx api\model\gender.onnx -Force
```

## Layout

```
vercel.json          # services + rewrites + bindings
api/                 # FastAPI service
web/                 # Next.js service
scripts/             # train / export helpers
Gender_Face_Classification.ipynb
```
