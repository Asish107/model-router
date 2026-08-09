# Dynamic AI Model Router & Analysis Web Service 🔀

An asynchronous, production-ready **Model Router Web Service** built with **FastAPI**, **AsyncOpenAI**, and **OpenRouter** accessing Google, OpenAI, and Anthropic models.

Instead of routing every prompt to an expensive frontier AI model or using a small model for complex reasoning/code, this router automatically categorizes incoming prompts and document attachments to select the optimal model tier (`fast`, `mid`, `frontier`).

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
        model="google/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Explain quantum computing in 2 sentences."}]
    )
    print(response.choices[0].message.content)

asyncio.run(call_model())
```

---

## 🌟 Key Features

- ⚡ **Dynamic Task Classification**: Automatically categorizes user prompts into 7 task categories (`simple_qa`, `code_generation_debugging`, `math_logic`, `complex_reasoning`, `creative_architecture`, etc.).
- 🎯 **Tiered Capability Lineup**:
  - **Fast Tier** (`google/gemini-2.5-flash`): Simple Q&A, data formatting, translation (Google).
  - **Mid Tier** (`openai/gpt-4o-mini`): Advanced code generation, math & STEM reasoning (OpenAI).
  - **Frontier Tier** (`anthropic/claude-3.5-sonnet`): Complex multi-step reasoning, system architecture (Anthropic).
- 🛡️ **Production Resilience**: One-retry fallback to `fast` tier on API failures or request timeouts.
- 📁 **Document & Code File Analysis**: Upload and analyze `.py`, `.js`, `.ts`, `.json`, `.csv`, `.md`, `.txt`, and `.pdf` files.
- 🧠 **Multi-Turn Session Memory**: In-memory `SessionManager` maintaining context per `session_id`.
- 📊 **Evaluation Benchmark Suite**: Evaluates classifier accuracy across 24 hand-labeled examples with confusion breakdown matrices.
- 💻 **Interactive Web UI**: Modern single-page chat interface with real-time tier badges, latency metrics, and file attachment chips.

---

## 🏗️ Architecture Flow

```mermaid
graph TD
    A[User Prompt / File Attachment] --> B[FastAPI Web Server /route]
    B --> C[Async Task Classifier]
    C -->|Classify Prompt| D{Routing Table}
    D -->|simple_qa / formatting| E[Fast Tier: Gemini 2.5 Flash]
    D -->|code / math| F[Mid Tier: OpenAI GPT-4o-Mini]
    D -->|complex / architecture| G[Frontier Tier: Claude 3.5 Sonnet]
    E --> H[OpenRouter API]
    F --> H
    G --> H
    H -->|Fallback on Error| E
    H --> I[Response + Metadata Output]
```

---

## 🛠️ Installation & Setup

```bash
# 1. Clone repository
git clone https://github.com/your-username/model-router.git
cd model-router

# 2. Install dependencies
pip install fastapi uvicorn openai pymupdf httpx

# 3. Export API Key
export OPENROUTER_API_KEY=sk-or-v1-your-key-here

# Protect routing and session endpoints in deployed environments
export ROUTER_SERVICE_TOKEN=replace-with-a-long-random-secret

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
| `POST` | `/route` | Protected routing API endpoint (accepts prompt, session_id, attachments, api_key) |
| `POST` | `/upload_route` | Protected multipart file upload routing endpoint |
| `DELETE` | `/session/{id}` | Protected endpoint that clears conversation state |
