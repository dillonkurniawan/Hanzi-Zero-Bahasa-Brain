# Hanzi Zero Bahasa Brain

A local Mandarin learning web app with vocabulary practice, adaptive Confucius AI recommendations, learner performance tracking, and optional Gemini assistance.

## Start the app

1. Install the Python packages required by the project.
2. Copy `.env.example` to `.env`.
3. Put your Gemini key in `.env` as `GEMINI_API_KEY=your_key`.
4. Run `python3 Web_Server.py` or open `Start Learning App.command` on macOS.

The app works with its local AI when Gemini is not configured.

Learner histories, runtime databases, and learner-derived model artifacts are
intentionally not published. Build the vocabulary database locally with
`python3 Build_Book1_2_DB.py`; each installation records and trains on its own
local data.

## Security

The `.env` file is ignored by Git and must never be committed. If a key is ever exposed publicly, revoke it in Google AI Studio and create a replacement.

For a deployed or shared installation, set `ADMIN_PASSWORD`, `LEARNER_PASSWORD`, or individual learner passwords such as `USER001_PASSWORD` in `.env` instead of relying on the development defaults.

## Deploy on Vercel

1. Import this GitHub repository into Vercel.
2. Leave the framework preset as **Other**; `vercel.json` supplies the routing.
3. In Supabase, create a project and run [`supabase/schema.sql`](supabase/schema.sql)
   once in the SQL Editor.
4. In Vercel Project Settings → Environment Variables, add `SUPABASE_URL` and
   `SUPABASE_SECRET_KEY`. Find the URL in the project's Connect dialog and the
   `sb_secret_...` key under Supabase Settings → API Keys. The secret key is
   server-only and must never be added to browser code. The legacy
   `SUPABASE_SERVICE_ROLE_KEY` variable remains supported for older projects.
5. Add `GEMINI_API_KEY` as a Secret if Gemini features are needed.
6. Also add strong `ADMIN_PASSWORD`, `LEARNER_PASSWORD`, and `SESSION_SECRET` values.
7. Deploy or redeploy the project.

The development passwords are deliberately disabled on Vercel. Login remains
locked until the Vercel password variables above are configured.

Vercel rebuilds clean SQLite reference databases from the published CSV sources
inside the function's temporary writable directory. Learner vocabulary and
knowledge attempts are written to Supabase and synchronized into each function
instance for adaptive practice, admin performance, and ML training. If the two
Supabase variables are absent, Vercel rejects attempt writes instead of falsely
reporting that temporary data was saved. Trained model files remain temporary.
