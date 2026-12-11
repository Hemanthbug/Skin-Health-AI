# SkinHealth AI — Frontend

React 18 + Vite + Tailwind CSS + Recharts frontend for the SkinHealth AI system.

## Setup

```bash
cd skin-health-ai/frontend
npm install
npm run dev
```

Opens at **http://localhost:5173**

The Vite dev server proxies all `/api` and `/outputs` requests to `http://localhost:8000`,
so the backend must be running before you analyse images.

## Pages

| Route | Page | Description |
|---|---|---|
| `/` | Landing | Marketing page with features and disclaimer |
| `/signup` | Signup | Create account |
| `/login` | Login | Sign in with JWT |
| `/dashboard` | Dashboard | Overview, env card, recent history |
| `/upload` | Upload | Drag-drop image/video + location |
| `/result/:id` | Result | Full analysis: Grad-CAM, SHAP, recommendation |
| `/history` | History | Paginated past analyses |
| `/profile` | Profile | User info + disclaimer + sign out |

## Production build

```bash
npm run build
# Outputs to dist/ — serve with any static host or nginx
```
