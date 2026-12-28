# Deploy — LLM Gateway with Smart Fallbacks

Free madhe live karayche 2 options. Donhi madhe Dockerfile toch
chalto — app `$PORT` var bind hoto (Render swata PORT deto,
Hugging Face sathi 7860).

## Option 1: Render (recommended, ~5 min)
1. [render.com](https://render.com) var GitHub ne login kar (free, card nahi)
2. **New → Blueprint** → he repo connect kar → **Apply**
   (`render.yaml` sagla setup karto: free plan, Docker, /health check)
3. Deploy zala ki URL milel: `https://llm-gateway.onrender.com`
4. Env vars `render.yaml` madhe already ahet — free Pollinations
   provider default ahe, key/card nahi lagat.

**Free tier limit:** 15 min idle nantar instance zopto, pudhcha
request ~50 second cold start gheto. Demo/resume sathi theek ahe.

## Option 2: Hugging Face Space (Docker, free)
1. [huggingface.co/new-space](https://huggingface.co/new-space) →
   SDK: **Docker** → blank template
2. Repo che files Space madhe push kar (Dockerfile sah)
3. Space chya README chya var he frontmatter taka:

```yaml
---
title: LLM Gateway with Smart Fallbacks
emoji: 🚪
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
```

4. Space Settings → Variables madhe taka:
   `PORT=7860`, `OPENAI_BASE_URL=https://text.pollinations.ai`,
   `OPENAI_API_KEY=free`, model var (khali bagh)
5. URL: `https://huggingface.co/spaces/<username>/llm-gateway`

Model env var: llm-gateway/multi-agent = `OPENAI_MODEL=openai`,
rag-pipeline = `OPENAI_CHAT_MODEL=openai`.

## ⚠️ Public karnya aadhi (IMPORTANT)
- `TEAMS_JSON` madhe swatachi secret key taka. Nahi tar built-in
  `demo-key-123` saglyanna open rahil (60 req/min) — free provider
  cha quota dusre vapartil.
- `METRICS_TOKEN` set kara, nahi tar `/metrics` saglyanna dista.
- `PROVIDER_ORDER=openai,mock` thevla ahe: free provider fail zala
  tari mock answer yeto, demo kadhi hard-fail hot nahi.
- Rate limit/budget counters in-memory ahet — restart var reset.

## Local check
```bash
docker build -t llm-gateway . && docker run -e PORT=7860 -p 7860:7860 llm-gateway
curl localhost:7860/health
```
