# FP&A Copilot
FastAPI on Vercel, PostgreSQL, a Groq tool-calling agent and BM25 policy retrieval. Demo data is synthetic.

    Browser -> FastAPI (Vercel) -> PostgreSQL
                    |-> agent -> variance, anomalies, what-if, policy search -> LLM

## Local setup
1. Install PostgreSQL and remember the postgres password.
2. Copy .env.example to .env and fill it in.
3. `pip install -r requirements.txt pytest`
4. `python setup_db.py`, then `uvicorn app:app --reload`

For production, set DATABASE_URL to a hosted PostgreSQL database and run setup_db.py once against it.
