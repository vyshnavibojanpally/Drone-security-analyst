# Deploy to Hugging Face Spaces (free)

The repo is ready: `Dockerfile`, `requirements.txt`, and `README.md` (its front matter tells Spaces to use Docker on port 7860).

## One-time setup (you)
1. Create a free account at huggingface.co.
2. New Space → **SDK: Docker** → template **Blank** → hardware **CPU basic (free)** → visibility **Public**.
3. Space → **Settings → Variables and secrets → New secret**: `GEMINI_API_KEY` = your key.
4. Create an access token with **write** permission (Settings → Access Tokens).

## Push the code
```bash
cd ~/Desktop/flytbase
git init && git add . && git commit -m "Drone Security Analyst prototype"
git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
git push space HEAD:main        # username + the write token as password
```
The build takes a few minutes; the app is then at `https://<your-username>-<space-name>.hf.space`.

## Before you submit
- Run the app once locally **with** `GEMINI_API_KEY` set, so `data/llm_cache.json` holds the AI summary and alert
  assessments, then commit that file. The live app then shows them even if the free quota runs out.
- Free Spaces go to sleep after a period with no visitors and wake on the next visit (about a minute).
  Open the link yourself shortly before submitting and again while they review.
- Check the link in a private window: it must open without a login.
