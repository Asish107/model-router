# Dynamic AI Model Router & Analysis Web Service 🔀

An asynchronous, production-ready **Model Router Web Service** built with **FastAPI**, **AsyncOpenAI**, and **OpenRouter** accessing Google, OpenAI, and Anthropic models.

Instead of routing every prompt to an expensive frontier AI model or using a small model for complex reasoning/code, this router automatically categorizes incoming prompts and document attachments to select the optimal model tier (`fast`, `mid`, `frontier`).

Slack integration is provided by the independently deployable
[`Asish107/slack-ai-model-router`](https://github.com/Asish107/slack-ai-model-router)
worker. Both the web UI and Slack use this service as the single source of truth
for classification, model selection, fallbacks, usage, and session memory.

---

## 🔑 How to get & configure OpenRouter API Key

[OpenRouter](https://openrouter.ai/) provides an OpenAI-compatible unified API endpoint. With a single API key, you can access top models from Google, OpenAI, Anthropic, and open-weights models.

### 1. Obtain an API Key
1. Sign up at [OpenRouter.ai](https://openrouter.ai/).
2. Go to **Keys** and create a new key (`sk-or-v1-...`).
3. Add a small credit balance (or use free promotional credits).

### 2. Configure Environment Variable
In your terminal, set your key:
```bash
export OPENROUTER_API_KEY=sk-or-v1-your-actual-key-here
```

### 3. How OpenRouter Connects to Models in Code
OpenRouter uses the standard `openai` Python SDK by pointing `base_url` to OpenRouter:

```python
import asyncio, os
from openai import AsyncOpenAI

async def call_model():
    client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY")
    )

    response = await client.chat.completions.create(
        model="google/gemini-3.5-flash-lite",
        messages=[{"role": "user", "content": "Explain quantum computing in 2 sentences."}]
    )
    print(response.choices[0].message.content)

asyncio.run(call_model())
```

---

## 🌟 Key Features

- ⚡ **Dynamic Task Classification**: Automatically categorizes user prompts into 7 task categories (`simple_qa`, `code_generation_debugging`, `math_logic`, `complex_reasoning`, `creative_architecture`, etc.).
- 🎯 **Tiered Capability Lineup**:
  - **Fast Tier** (`google/gemini-3.5-flash-lite`): Simple Q&A, formatting, summarization, and translation (Google).
  - **Mid Tier** (`anthropic/claude-sonnet-5`): Code generation, debugging, math, and STEM reasoning (Anthropic).
  - **Frontier Tier** (`openai/gpt-5.6-sol`): Complex multi-step reasoning and system architecture (OpenAI).
- 🛡️ **Production Resilience**: One-retry fallback to the `fast` tier on API failures or request timeouts.
- 💸 **Cost & Abuse Guardrails**: Configurable input size, output token, and per-client request limits.
- 📁 **Document & Code File Analysis**: Upload and analyze `.py`, `.js`, `.ts`, `.json`, `.csv`, `.md`, `.txt`, and `.pdf` files.
- 🧠 **Multi-Turn Session Memory**: In-memory `SessionManager` maintaining context per `session_id`.
- 📊 **Evaluation Benchmark Suite**: Evaluates classifier accuracy across 24 hand-labeled examples with confusion breakdown matrices.
- 💻 **Interactive Web UI**: Modern single-page chat interface with real-time tier badges, latency metrics, and file attachment chips.

---

## 🏗️ Architecture Flow

```mermaid
graph TD
    A[Web UI / API client] --> B[FastAPI Web Server /route]
    S[Slack mention] --> W[Slack Socket Mode worker]
    W --> B
    B --> C[Async Task Classifier]
    C -->|Classify Prompt| D{Routing Table}
    D -->|simple / formatting / summaries| E[Fast Tier: Gemini 3.5 Flash-Lite]
    D -->|code / math| F[Mid Tier: Claude Sonnet 5]
    D -->|complex / architecture| G[Frontier Tier: GPT-5.6 Sol]
    E --> H[OpenRouter API]
    F --> H
    G --> H
    H -->|Fallback on Error| E
    H --> I[Response + Metadata Output]
    I --> A
    I --> W
    W --> S
```

## 📸 Observability Demo

The local Grafana dashboard tracks both services, API traffic, errors, latency,
model routing, token usage, fallbacks, and Slack delivery outcomes.

![Grafana service health showing the Router API and Slack worker up](docs/images/grafana-service-health.jpg)

![Grafana model-tier routing and Slack delivery outcomes](docs/images/grafana-routing-metrics.jpg)

---

## 🛠️ Installation & Setup

```bash
# 1. Clone repository
git clone https://github.com/Asish107/model-router.git
cd model-router

# 2. Install dependencies
pip install -r requirements.txt

# 3. Export API Key
export OPENROUTER_API_KEY=sk-or-v1-your-key-here

# Protect routing and session endpoints in deployed environments
export APP_ENV=production
export ROUTER_SERVICE_TOKEN=replace-with-a-long-random-secret

# Cost and abuse limits
export MAX_PROMPT_CHARS=20000
export MAX_UPLOAD_BYTES=5242880
export MAX_OUTPUT_TOKENS=800
export RATE_LIMIT_REQUESTS=20
export RATE_LIMIT_WINDOW_SECONDS=60

# Keep expensive GPT-5.6 Sol calls disabled until deliberately needed
export ENABLE_FRONTIER=false

# 4. Start Web Server
uvicorn app:app --reload --port 8000
```

Open **`http://localhost:8000/`** in your browser to launch the Web UI.

When `ROUTER_SERVICE_TOKEN` is set, clients must send it as a bearer token:

```bash
curl http://localhost:8000/route \
  -H "Authorization: Bearer $ROUTER_SERVICE_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Hello"}'
```

The browser UI has a Router Service Token field for local testing. For a public web deployment, replace this shared-secret input with user authentication and a server-side session; do not distribute the shared service token to untrusted users.

Production authentication fails closed: when `APP_ENV=production`, the service refuses to start and protected endpoints return unavailable if `ROUTER_SERVICE_TOKEN` is missing. Development mode permits an unset token for local-only testing.

Uploads are read in chunks and rejected once they exceed `MAX_UPLOAD_BYTES` (5 MiB by default), before document extraction begins.

The built-in rate limiter is intentionally process-local and suitable for a single application instance. Before horizontally scaling, move rate-limit state to Redis or another shared store so limits apply across every replica.

The frontier model is opt-in. With the default `ENABLE_FRONTIER=false`, prompts classified as complex reasoning or architecture use the mid tier instead. Set it to `true` only when you intentionally want GPT-5.6 Sol usage.

The Docker image binds to the platform-provided `PORT` environment variable and defaults to port 8000 locally.

## Security

Keep `OPENROUTER_API_KEY` and `ROUTER_SERVICE_TOKEN` in environment variables or
your deployment platform's secret manager. Never commit `.env` files or paste
real credentials into documentation, screenshots, logs, issues, or pull
requests. The repository ignores `.env` and `.env.local`; `.env.example`
contains placeholders only.

## Observability

The API emits structured JSON logs and returns an `X-Request-ID` header on every request. Incoming `X-Request-ID` values are propagated, which lets a caller correlate its logs with the API logs.

Operational metrics include HTTP request counts and latency, routing decisions, fallbacks, and reported token usage. Prompts, attachments, API keys, service tokens, and session IDs are not used as metric labels or deliberately written to logs.

```bash
# Readiness requires a configured OpenRouter client
curl http://localhost:8000/ready

# Metrics use the same bearer-token protection as routing endpoints
curl http://localhost:8000/metrics \
  -H "Authorization: Bearer $ROUTER_SERVICE_TOKEN"
```

### Local Grafana dashboard

With the Router API running on port `8010` using
`ROUTER_SERVICE_TOKEN=local-test-token`, and the Slack worker metrics server
running on port `9091`, start the local monitoring stack:

```bash
docker compose -f docker-compose.monitoring.yml up -d
```

Open:

- Grafana: `http://127.0.0.1:3001` (`admin` / `admin` for local use)
- Prometheus targets: `http://127.0.0.1:9090/targets`

The provisioned **AI Model Router Overview** dashboard shows service uptime,
request volume, error rate, latency percentiles, tier selection, model tokens,
fallbacks, and Slack outcomes. Prometheus retains seven days of local metrics in
a Docker volume.

Stop the dashboards without deleting metrics:

```bash
docker compose -f docker-compose.monitoring.yml down
```

To deliberately delete the local Grafana and Prometheus data as well, add `-v`
to that command.

---

## 🧪 Evaluation Benchmark

Run the classifier benchmark suite against `eval_data.json`:

```bash
python eval.py
```

Sample output:
```text
======================================================================
RESULTS SUMMARY
======================================================================
Total Samples: 24
Correct:       24
Incorrect:     0
Accuracy:      100.00%
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves interactive Web Chat UI |
| `GET` | `/health` | Public health check, auth status, and active sessions count |
| `GET` | `/ready` | Readiness check for model access and production authentication |
| `GET` | `/metrics` | Protected Prometheus metrics endpoint |
| `POST` | `/route` | Protected routing API endpoint (accepts prompt, session_id, attachments, api_key) |
| `POST` | `/upload_route` | Protected multipart file upload routing endpoint |
| `DELETE` | `/session/{id}` | Protected endpoint that clears conversation state |
