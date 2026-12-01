# CLAUDE.md — Fake-Product-Review-Detection

You are helping Manav Parekh finish this repo so it is **tested, honest, working, deployed and live**. It's a portfolio project for AI/ML roles, so honesty about the evaluation matters more than high scores.

**What this is:** Python. `scraper.py` / `scan_product.py` collect reviews; `preprocess.py` and `utils.py` (including `rule_based_label`) clean and label them; `train_model.py` trains TF-IDF + Logistic Regression and Naive Bayes (pickles in the repo); `inference.py` and `app.py` (Flask) serve predictions. `evaluate.py` dedups, uses stratified 5-fold CV with TF-IDF inside the pipeline, and writes `RESULTS.md`. CI runs `evaluate.py` and uploads `RESULTS.md`.

**Known results (run on 1 Dec 2026, 258 unique reviews):** majority baseline accuracy 0.601. LR and NB score **1.000** on every metric, and **the hand-written rules alone also score 1.000**. So the labels were produced by the rules, and the models are imitating the rules, not detecting fake reviews. `evaluate.py` prints this warning itself.

## Sprints

**Sprint 0 — Baseline and honest results.** Create a venv, `pip install -r requirements.txt`, download the NLTK stopwords, run `python evaluate.py` and show the output. Commit `RESULTS.md`. Rewrite the README's results section in plain words: the numbers, why 1.000 here means label leakage and not skill, and what would make a real claim. No inflated wording anywhere ("accurately detects fake reviews" etc.).

**Sprint 1 — Tests, pinning, cleanup.** Pin `requirements.txt` to the versions that just worked. Add `pytest` tests for preprocessing, the rule labeller, inference (loads the model, returns a label and probability for a sample text, handles empty or very long input), and the Flask endpoints with the test client. CI runs pytest, then `evaluate.py`. Check that `app.py` loads only the repo's own pickles and validates input. List the data files and say which are generated, which are scraped, and whether they should stay in the repo.

**Sprint 2 — Real labelled data.** Find a **public, human- or source-labelled** fake-review dataset whose **license allows reuse**. Show me the options with their license and what the label actually means (for example, "computer-generated vs original" is a different task from "deceptive vs truthful"). Wait for my choice. Train on it with a held-out test set, keep the leakage-safe pipeline, report precision, recall, F1 and a confusion matrix against the baseline, and run a cross-dataset check (train on one, test on the other) if feasible. Update `RESULTS.md` and the README with exactly what the model is now good at, and its limits.

**Sprint 3 — Deploy and make it live.** A paste-a-review demo: the user pastes text and gets a prediction with probability and a short explanation (top TF-IDF terms). **The live demo must not scrape third-party sites from the server**, because that breaks their terms and gets blocked; keep the scraper as a local tool and say so. Serve with `gunicorn` on **Render Free**, or as a **Hugging Face Space**; compare the two and recommend one. Add `/health`, a `Procfile` or Dockerfile, and `DEPLOYMENT.md` with my click steps. Smoke test the live URL.

**Sprint 4 — Uptime and polish.** `uptime.yml`; README with live link, a screenshot, the evaluation summary table, the limitations section and a CI badge.

---

## Working rules (apply to every sprint)

1. **Sprints.** Work one sprint at a time. For each sprint: write a short plan (goal, files you'll touch, tests you'll add, commands you'll run) → **stop and wait for my approval** → implement → run tests → update the README status table → report → stop. Do not start the next sprint until I say so.
2. **Verify for real.** Run the actual install, build, lint and tests and paste the real output (trim long logs to the relevant part). Never say "should work". If something is blocked (network, credentials, permissions, a tool not installed), say so plainly and tell me what I need to do.
3. **Tests.** Never weaken, skip or delete a test assertion to make CI green. Find the root cause and explain it. New features get tests in the same sprint.
4. **Honesty in README.** The README must say clearly what is real and what is simulated, mocked, in-memory or limited. Never claim features that don't exist. Keep a "Status" table (Feature | Status: ✅ real / 🟡 partial / 🧪 simulated / ❌ not built | Notes).
5. **Secrets.** Never ask me for, print, or write passwords, tokens, API keys or connection strings into any file or command output. I enter credentials myself in dashboards (Atlas, Supabase, Neon, Vercel, Render, Google AI Studio) and in my local `.env`. Only commit `.env.example` with placeholders. Make sure `.env*` (except `.env.example`) is in `.gitignore`. If you find a secret in the code or git history, stop and tell me.
6. **Git.** Small commits with clear conventional messages (`feat:`, `fix:`, `test:`, `docs:`, `ci:`, `chore:`). Show me the diff summary and proposed message; commit when I say "commit". Push to `main` only after tests pass locally and I say "push". Don't rewrite public history unless a secret requires it, and ask me first.
7. **Free tier only.** Use free plans (Vercel Hobby, Render Free, MongoDB Atlas M0, Neon Free, Supabase Free, Hugging Face Spaces, Google AI Studio free tier). Ask before anything that needs a card or costs money.
8. **CI.** After each push, check the GitHub Actions run with `gh run list` / `gh run view --log-failed` and fix it at the root cause until it's green.

## Staying live for 35 days without me (scheduled health check)

Add **one** workflow per repo (not per file): `.github/workflows/uptime.yml`.
- Triggers: `schedule` once a day at an off-peak minute (e.g. `cron: '23 2 * * *'`) plus `workflow_dispatch`.
- `env: CHECK_UNTIL: 'YYYY-MM-DD'` set to **the deploy date + 35 days**. First step: if today is after `CHECK_UNTIL`, print "uptime window ended" and exit 0. That way it stops by itself.
- Then `curl -fsS --retry 3 --retry-delay 30 --max-time 120` each live URL: the frontend, and the backend `/health` (or `/api/health`) endpoint. If any check fails, the job fails and GitHub emails me.
- Every deployed backend gets a `/health` endpoint that returns `{ status: "ok", db: "ok" | "down", version }` and does one cheap DB query, so the daily check also counts as real database activity.
- **Do not** build a keep-awake pinger that hits a free Render service every few minutes. Render treats that as abusing the free tier, and running several free services 24/7 would use up the 750 free hours a month and get them all suspended. Free Render services sleep after 15 minutes idle and take about a minute to wake. Say that in the README ("first request may take ~1 minute") instead.
- Add the live URL to the README top and give me the exact `gh repo edit --homepage <url>` command to run.

## How to report after each sprint

Keep it short:
- **Changed:** files and what changed
- **Tests/CI:** real command output (pass/fail counts) and the CI run link/status
- **Live:** URLs and whether the smoke test passed
- **Needs Manav:** dashboard steps, credentials to enter, decisions to make
- **Next sprint plan** (waiting for approval)
