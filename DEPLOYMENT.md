# Deployment

**Live:** <https://fake-review-detector-l5li.onrender.com> (Render Free, Blueprint from `render.yaml`, deployed 5 Dec 2026). Uptime variables are set: `LIVE_URL` = that URL, `CHECK_UNTIL` = 2027-01-09.

The live demo is the Flask app in `app.py`, served by `gunicorn`. It loads `models/review_classifier.joblib` (1 MB), needs no database, no API keys and no secrets, and **never fetches third-party websites**: the Product-URL feature (`/api/analyze-url`) is off unless `ENABLE_URL_SCAN=1` is set, and app.py forces it off whenever the `RENDER` or `SPACE_ID` variable exists, so it cannot be switched on by mistake on either host. **Do not add `ENABLE_URL_SCAN` to the Render environment.** The scrapers (`scraper.py`, `scan_product.py`) are local command-line tools only: scraping Amazon or other stores from a public server breaks their terms and gets the server's IP blocked.

## Render Free vs Hugging Face Spaces

| | Render Free (web service) | Hugging Face Spaces (Docker, CPU basic) |
|---|---|---|
| Cost / card | Free, no card | Free, no card |
| Setup | One Blueprint click; `render.yaml` is in the repo | Create a Space, then push this repo to it (or set up a sync Action with an HF token) |
| Deploys on `git push` to GitHub | Yes, automatically | Only if you also push to the Space's own git remote |
| Sleep | After **15 min** idle; first request takes about **1 minute** | After **48 h** idle; wake-up takes a few minutes |
| Resources | 512 MB RAM, 0.1 CPU, 750 free hours a month shared across all your free services | 16 GB RAM, 2 vCPU |
| URL | `https://fake-review-detector-l5li.onrender.com` (Render added the `-l5li` suffix) | `https://<user>-<space>.hf.space` |
| Fits this app? | Yes: the gunicorn worker uses about 210 MB (measured in CI) | Yes, with lots of room |

**Recommendation: Render Free.** The repo already lives on GitHub, the Blueprint makes it one click, every push to `main` redeploys automatically, and no token has to be stored anywhere. The 15-minute sleep is the cost; the README warns visitors that the first request may take about a minute. Choose Hugging Face instead if you want the demo listed on your HF profile or want it to stay awake longer. The `Dockerfile` works there unchanged.

Do **not** add a keep-awake pinger. Render treats frequent pings to a free service as abuse, and it would use up the 750 free hours. The daily check in `.github/workflows/uptime.yml` is enough.

## Option A: Render (recommended)

1. Go to <https://dashboard.render.com> and sign in with GitHub (no card needed).
2. Click **New +** → **Blueprint**.
3. Connect the GitHub repository **ManavParekh13/Fake-Product-Review-Detection** (grant Render access to it if asked).
4. Render reads `render.yaml` and shows one service, **fake-review-detector** (Free plan). Click **Apply** / **Deploy Blueprint**.
5. Wait for the build (about 3–5 minutes). The log should end with `Booting worker` and the service turns **Live**.
6. Copy the URL at the top of the service page (for example `https://fake-review-detector.onrender.com`).
7. Smoke test it from a terminal (the first call may take a minute if it was asleep):
   ```bash
   curl -fsS https://YOUR-URL/health
   curl -fsS -X POST https://YOUR-URL/api/predict -H "Content-Type: application/json" \
     -d '{"text":"These are great. The battery lasts forever and noise cancellation is excellent."}'
   ```
   `/health` must return `{"db":"n/a","model":"ok","status":"ok","version":"2.0.0+<commit>"}`.
8. Turn on the daily uptime check and set the repo homepage:
   ```bash
   gh variable set LIVE_URL --body "https://YOUR-URL" -R ManavParekh13/Fake-Product-Review-Detection
   gh variable set CHECK_UNTIL --body "YYYY-MM-DD" -R ManavParekh13/Fake-Product-Review-Detection   # deploy date + 35 days
   gh repo edit ManavParekh13/Fake-Product-Review-Detection --homepage "https://YOUR-URL"
   gh workflow run uptime.yml -R ManavParekh13/Fake-Product-Review-Detection
   ```
9. Replace the placeholder live link at the top of `README.md` with your URL if Render gave a different one.

## Option B: Hugging Face Spaces

1. Go to <https://huggingface.co/new-space>. Name it `fake-review-detector`, SDK **Docker**, template **Blank**, hardware **CPU basic (free)**, visibility **Public**. Create.
2. Push this repo to the Space. HF asks for a write **access token** as the git password; create it at <https://huggingface.co/settings/tokens> and paste it only into the git prompt, never into a file:
   ```bash
   git remote add space https://huggingface.co/spaces/YOUR-HF-USER/fake-review-detector
   git push space main
   ```
   The Space README needs this front matter at the top, which HF adds when you create the Space. If the push is rejected because of it, pull the Space first (`git pull space main --allow-unrelated-histories`) and keep both READMEs' content:
   ```yaml
   ---
   title: Fake Review Detector
   sdk: docker
   app_port: 7860
   ---
   ```
3. Wait for the **Running** badge, then smoke test `https://YOUR-HF-USER-fake-review-detector.hf.space/health` as in step 7 above, and do step 8 with that URL.

## Running the production server locally

```bash
docker build -t fake-review-detector .
docker run --rm -p 7860:7860 fake-review-detector
curl http://127.0.0.1:7860/health
```

On Windows without Docker, `python app.py` runs the same app with Flask's development server (gunicorn does not run on Windows).
