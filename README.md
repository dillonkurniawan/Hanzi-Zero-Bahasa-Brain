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
