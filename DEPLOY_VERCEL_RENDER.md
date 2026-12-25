# Deploy ResearchPilot on Vercel + Render (100% Free Lite Mode)

This guide deploys ResearchPilot with **no credit card and no paid services** using:
- **Vercel** (Hobby Free) — React frontend + `/api/*` same-origin proxy
- **Render** (Free Web Service, 512 MB RAM) — FastAPI backend (`LITE_MODE=true`)
- **Neon** (Free Postgres, 1 GB persistent — does not expire in 30 days)
- **Qdrant Cloud** (Free cluster, 1 GB RAM / 4 GB disk)
- **Gemini API** (Free tier) — `gemini-3.5-flash-lite` + `gemini-embedding-001` (768 dims)

> **Honest Lite Mode Trade-offs (vs. full Oracle Cloud deployment in [DEPLOY.md](DEPLOY.md)):**
> - **Embeddings:** Uses Gemini `gemini-embedding-001` (768-d, 100 RPM / 1,000 RPD free) + hashed sparse lexical vectors in Qdrant instead of local `BAAI/bge-m3`.
> - **Reranking & verification:** Uses lightweight lexical overlap scoring instead of local PyTorch cross-encoders (`bge-reranker-v2-m3`, `nli-deberta-v3-base`), so everything fits in 512 MB RAM.
> - **Rate limits & job queue:** Uses in-process async tasks and in-memory limiters instead of Redis/`arq` (state resets if Render spins down).
> - **Uploaded PDFs:** Render Free has an ephemeral `/tmp` disk, so PDF files may need re-upload after a service restart/redeploy while Postgres rows & Qdrant vectors stay persisted.
> - **Cold starts:** Render Free sleeps after 15 minutes of inactivity; the first request wakes it up in ~20–40 seconds.

---

## Step 1 — Create Free PostgreSQL on Neon (2 minutes)

1. Go to https://neon.tech and sign up with GitHub.
2. Click **Create Project** → name it `researchpilot` → Free plan.
3. Copy the **Connection String** (looks like `postgresql://user:pass@ep-xxx.neon.tech/neondb?sslmode=require`).
   - *Save this as `DATABASE_URL`.* (Our backend automatically converts `postgresql://` → `postgresql+asyncpg://` and handles `sslmode=require`.)

---

## Step 2 — Create Free Vector DB on Qdrant Cloud (2 minutes)

1. Go to https://cloud.qdrant.io and sign up with GitHub.
2. Click **Create Cluster** → choose the **Free** tier (1 GB RAM / 4 GB disk).
3. Copy:
   - **Cluster URL** (e.g. `https://xxxx.aws.cloud.qdrant.io`) → save as `QDRANT_URL`
   - **API Key** → save as `QDRANT_API_KEY`

---

## Step 3 — Deploy Backend on Render (5 minutes)

1. Go to https://dashboard.render.com and sign in with GitHub.
2. Click **New + → Blueprint** (or **New + → Web Service** if you prefer manual setup).
3. Select your repo: **`bhavithareddy-17/Research-Pilot`**.
4. Render reads `render.yaml` automatically! Fill in the 4 secret env vars it prompts for:
   - `DATABASE_URL` → your Neon connection string from Step 1
   - `QDRANT_URL` → your Qdrant Cloud cluster URL from Step 2
   - `QDRANT_API_KEY` → your Qdrant Cloud API key from Step 2
   - `GEMINI_API_KEY` → your free-tier key from Google AI Studio
   - `ALLOWED_ORIGINS` → temporarily set `https://researchpilot.vercel.app` (you'll update this to your exact Vercel URL in Step 5)
5. Click **Apply** and wait for the build to finish.
6. Copy your live Render URL (e.g. `https://researchpilot-api-xxxx.onrender.com`).
7. Test readiness: open `https://<YOUR-RENDER-URL>/api/v1/ready` — both `postgres` and `qdrant` should say `"ok"`.

---

## Step 4 — Deploy Frontend on Vercel (3 minutes)

1. First, update **`frontend/vercel.json`** in your repo with your real Render URL:
   ```json
   "destination": "https://<YOUR-RENDER-URL>/api/:path*"
   ```
   Commit and push to `main`.
2. Go to https://vercel.com/new and import **`bhavithareddy-17/Research-Pilot`**.
3. Configure:
   - **Root Directory:** `frontend`
   - **Framework Preset:** `Vite`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
4. Click **Deploy**.
5. Copy your live Vercel URL (e.g. `https://research-pilot-abc.vercel.app`).

---

## Step 5 — Update `ALLOWED_ORIGINS` on Render

1. Go back to Render → your `researchpilot-api` service → **Environment**.
2. Set `ALLOWED_ORIGINS` to your exact Vercel URL (e.g. `https://research-pilot-abc.vercel.app`).
3. Save changes (Render auto-redeploys).

---

## Step 6 — Create Your First Invite Code & Sign In

Run this once locally against your **Neon** database (or in Render's Shell tab if available):
```powershell
cd backend
$env:DATABASE_URL="<YOUR_NEON_CONNECTION_STRING>"
..\.venv\Scripts\python.exe -m app.auth.cli create-invite --label "owner" --max-uses 5 --days 30
```
Copy the printed `rp_...` invite code.

Now open your live **`https://<YOUR-VERCEL-URL>`**:
1. Click **Create account**, enter your email, a **10+ character password**, and your `rp_...` invite code.
2. Upload a research paper PDF in **Library** and wait for status **`Ready`**.
3. Click **Ask**, ask a question, inspect claims & citations, and explore **Inspector** and **Usage**!
