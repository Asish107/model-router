import time
import base64
import hmac
import logging
import os
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from threading import Lock
from typing import Optional, Dict, Any, List
from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

import config
from model import AsyncModelClient
from session_manager import SessionManager
from router import ModelRouter
from file_processor import extract_file_content
from observability import (
    HTTP_LATENCY,
    HTTP_REQUESTS,
    RequestTimer,
    configure_logging,
    metric_path,
    new_request_id,
    observe_route,
    request_id_var,
    should_observe_http_path,
)


configure_logging(os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

def validate_production_settings() -> None:
    """Fail startup when a production deployment is missing required secrets."""
    if config.is_production() and not os.environ.get("ROUTER_SERVICE_TOKEN", "").strip():
        raise RuntimeError("ROUTER_SERVICE_TOKEN is required when APP_ENV=production.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    validate_production_settings()
    yield


app = FastAPI(
    title="Model Router Web Service",
    description="High-concurrency model routing web service using OpenRouter across Google, OpenAI, and Anthropic.",
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def observe_http_request(request: Request, call_next):
    request_id = new_request_id(request.headers.get("X-Request-ID"))
    token = request_id_var.set(request_id)
    timer = RequestTimer()
    status_code = 500
    path = metric_path(request.url.path)
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        elapsed = timer.elapsed()
        if should_observe_http_path(path):
            HTTP_REQUESTS.labels(request.method, path, str(status_code)).inc()
            HTTP_LATENCY.labels(request.method, path).observe(elapsed)
        logger.info(
            "request_completed method=%s path=%s status=%s duration_seconds=%.4f",
            request.method,
            path,
            status_code,
            elapsed,
        )
        request_id_var.reset(token)

# Long-lived singleton instances initialized at app startup
client = AsyncModelClient()
sessions = SessionManager()
router = ModelRouter(model_client=client, session_manager=sessions)
request_times = defaultdict(deque)
request_times_lock = Lock()


def require_service_token(authorization: Optional[str] = Header(None)) -> None:
    """Validate the shared bearer token when service authentication is enabled."""
    expected_token = os.environ.get("ROUTER_SERVICE_TOKEN", "").strip()
    if not expected_token:
        if config.is_production():
            raise HTTPException(
                status_code=503,
                detail="Router service authentication is not configured.",
            )
        return

    scheme, _, supplied_token = (authorization or "").partition(" ")
    token_is_valid = (
        scheme.lower() == "bearer"
        and bool(supplied_token)
        and hmac.compare_digest(supplied_token, expected_token)
    )
    if not token_is_valid:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid service token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def enforce_rate_limit(request: Request) -> None:
    """Apply a process-local fixed-window guardrail to protected API calls."""
    client_id = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - config.RATE_LIMIT_WINDOW_SECONDS
    with request_times_lock:
        timestamps = request_times[client_id]
        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()
        if len(timestamps) >= config.RATE_LIMIT_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Try again later.",
                headers={"Retry-After": str(config.RATE_LIMIT_WINDOW_SECONDS)},
            )
        timestamps.append(now)


def enforce_request_guardrails(request: "RouteRequest") -> None:
    attachment_chars = sum(len(item.content) for item in request.attachments or [])
    if len(request.prompt) + attachment_chars > config.MAX_PROMPT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Prompt and attachments exceed the {config.MAX_PROMPT_CHARS}-character limit.",
        )


async def read_upload_limited(file: UploadFile) -> bytes:
    """Read an upload incrementally and reject it once the byte limit is exceeded."""
    content = bytearray()
    chunk_size = 64 * 1024
    while chunk := await file.read(chunk_size):
        content.extend(chunk)
        if len(content) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds the {config.MAX_UPLOAD_BYTES}-byte limit.",
            )
    return bytes(content)


class AttachmentModel(BaseModel):
    filename: str = Field(..., description="Name of attached document or code file.")
    content: str = Field(..., description="Text or extracted context content of attached file.")


class RouteRequest(BaseModel):
    prompt: str = Field(..., description="The user prompt to route and process.")
    session_id: Optional[str] = Field(None, description="Optional session ID to maintain conversation state.")
    system_prompt: Optional[str] = Field(None, description="Optional system instruction.")
    api_key: Optional[str] = Field(None, description="Optional OpenRouter API key for live model calls.")
    attachments: Optional[List[AttachmentModel]] = Field(None, description="Optional attached document or code files.")


class RouteResponse(BaseModel):
    response: str
    category: str
    tier: str
    model: str
    fallback_used: bool
    latency_seconds: float
    usage: Dict[str, Any]
    classification_reasoning: str
    session_id: Optional[str] = None
    primary_error: Optional[str] = None


@app.get("/health", tags=["System"])
async def health_check():
    """Health check and active session status."""
    return {
        "status": "healthy",
        "api_key_configured": client.is_available(),
        "service_auth_configured": bool(os.environ.get("ROUTER_SERVICE_TOKEN", "").strip()),
        "frontier_enabled": config.ENABLE_FRONTIER,
        "active_sessions": sessions.get_active_count(),
        "default_timeout_seconds": config.DEFAULT_TIMEOUT,
    }


@app.get("/ready", tags=["System"])
async def readiness_check():
    ready = client.is_available() and (
        not config.is_production()
        or bool(os.environ.get("ROUTER_SERVICE_TOKEN", "").strip())
    )
    if not ready:
        raise HTTPException(status_code=503, detail="Router service is not ready.")
    return {"status": "ready"}


@app.get("/metrics", tags=["System"])
async def metrics(_: None = Depends(require_service_token)):
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/route", response_model=RouteResponse, tags=["Routing"])
async def route_prompt(
    request: RouteRequest,
    _: None = Depends(require_service_token),
    __: None = Depends(enforce_rate_limit),
):
    """
    Main routing endpoint.
    Accepts prompt + optional attachments + optional session_id + optional api_key, classifies, routes to model tier, and returns answer.
    """
    if not request.prompt.strip() and not request.attachments:
        raise HTTPException(status_code=400, detail="Prompt or attached file is required.")
    enforce_request_guardrails(request)

    att_dicts = [{"filename": a.filename, "content": a.content} for a in request.attachments] if request.attachments else None

    try:
        result = await router.route_and_execute(
            prompt=request.prompt,
            session_id=request.session_id,
            system_prompt=request.system_prompt,
            api_key=request.api_key,
            attachments=att_dicts,
        )
        observe_route(result)
        return result
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/upload_route", response_model=RouteResponse, tags=["Routing"])
async def upload_file_route(
    file: UploadFile = File(...),
    prompt: Optional[str] = Form(""),
    session_id: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    _: None = Depends(require_service_token),
    __: None = Depends(enforce_rate_limit),
):
    """
    Direct multipart file upload routing endpoint.
    Accepts uploaded file (.py, .js, .pdf, .txt, .json, .csv, etc.), extracts content, and routes for AI analysis.
    """
    try:
        content_bytes = await read_upload_limited(file)
        extracted_text = extract_file_content(file.filename, content_bytes)
        if len(prompt or "") + len(extracted_text) > config.MAX_PROMPT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Prompt and attachment exceed the {config.MAX_PROMPT_CHARS}-character limit.",
            )
        attachments = [{"filename": file.filename, "content": extracted_text}]

        result = await router.route_and_execute(
            prompt=prompt or f"Analyze the attached file '{file.filename}'",
            session_id=session_id,
            api_key=api_key,
            attachments=attachments,
        )
        observe_route(result)
        return result
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"File upload error: {err}")


@app.delete("/session/{session_id}", tags=["Session"])
async def clear_session(
    session_id: str = Path(..., description="The session ID to clear"),
    _: None = Depends(require_service_token),
    __: None = Depends(enforce_rate_limit),
):
    """Clear conversation history for a given session ID."""
    cleared = sessions.clear_session(session_id)
    if not cleared:
        return {"message": f"Session '{session_id}' not found or already empty."}
    return {"message": f"Session '{session_id}' cleared successfully."}


@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def serve_ui():
    """Interactive Web Chat UI for Model Router with Document/Code Upload support."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Router Chat & Analysis</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --accent-fast: #10b981;
            --accent-mid: #3b82f6;
            --accent-frontier: #8b5cf6;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --border-color: #334155;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            display: flex;
            height: 100vh;
            overflow: hidden;
        }

        #sidebar {
            width: 320px;
            background: #111827;
            border-right: 1px solid var(--border-color);
            padding: 24px;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }

        #sidebar h2 { font-size: 1.25rem; color: #fff; display: flex; align-items: center; gap: 8px; }
        .tier-badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
        }
        .badge-fast { background: rgba(16, 185, 129, 0.2); color: var(--accent-fast); border: 1px solid var(--accent-fast); }
        .badge-mid { background: rgba(59, 130, 246, 0.2); color: var(--accent-mid); border: 1px solid var(--accent-mid); }
        .badge-frontier { background: rgba(139, 92, 246, 0.2); color: var(--accent-frontier); border: 1px solid var(--accent-frontier); }

        #chat-container {
            flex: 1;
            display: flex;
            flex-direction: column;
            height: 100%;
        }

        #messages {
            flex: 1;
            overflow-y: auto;
            padding: 32px;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }

        .msg {
            max-width: 80%;
            padding: 16px 20px;
            border-radius: 16px;
            line-height: 1.6;
            font-size: 0.95rem;
        }

        .msg.user {
            align-self: flex-end;
            background: #2563eb;
            color: white;
            border-bottom-right-radius: 4px;
        }

        .msg.assistant {
            align-self: flex-start;
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-bottom-left-radius: 4px;
        }

        .meta-tag {
            font-size: 0.75rem;
            color: var(--text-secondary);
            margin-top: 10px;
            display: flex;
            gap: 12px;
            align-items: center;
            flex-wrap: wrap;
        }

        #input-area {
            background: #111827;
            border-top: 1px solid var(--border-color);
            padding: 16px 32px 20px 32px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        #file-chips {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }

        .file-chip {
            background: #1e293b;
            border: 1px solid var(--border-color);
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 0.8rem;
            color: #38bdf8;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .file-chip span.remove {
            color: #ef4444;
            cursor: pointer;
            font-weight: bold;
        }

        #input-container {
            display: flex;
            gap: 12px;
            align-items: center;
        }

        textarea {
            flex: 1;
            background: #1e293b;
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 14px 18px;
            color: white;
            font-family: inherit;
            font-size: 0.95rem;
            resize: none;
            outline: none;
            height: 54px;
        }
        textarea:focus { border-color: #3b82f6; }

        .btn-attach {
            background: #1e293b;
            border: 1px solid var(--border-color);
            color: var(--text-secondary);
            border-radius: 12px;
            width: 48px;
            height: 48px;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            font-size: 1.2rem;
            transition: all 0.2s;
        }
        .btn-attach:hover { background: #334155; color: #38bdf8; border-color: #38bdf8; }

        button.btn-send {
            background: #2563eb;
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0 24px;
            height: 48px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.2s;
        }
        button.btn-send:hover { background: #1d4ed8; }
        button.btn-send:disabled { opacity: 0.5; cursor: not-allowed; }

        .stat-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 16px;
            font-size: 0.85rem;
        }
        .stat-card label { color: var(--text-secondary); font-size: 0.75rem; display: block; margin-bottom: 4px; }
        .stat-card input {
            width: 100%;
            background: #0f172a;
            border: 1px solid var(--border-color);
            border-radius: 6px;
            padding: 8px;
            color: white;
            font-size: 0.85rem;
            outline: none;
        }

        .btn-clear {
            background: transparent;
            border: 1px solid var(--border-color);
            color: var(--text-secondary);
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 0.8rem;
        }
        .btn-clear:hover { background: #334155; color: white; }
    </style>
</head>
<body>
    <div id="sidebar">
        <h2>🔀 Model Router</h2>
        <p style="font-size:0.85rem; color: var(--text-secondary);">
            Dynamic task classification & document/code analysis via OpenRouter (Google, OpenAI, Anthropic).
        </p>

        <div class="stat-card">
            <label>OpenRouter API Key (Optional)</label>
            <input type="password" id="apikey-input" placeholder="sk-or-v1-...">
        </div>

        <div class="stat-card">
            <label>Router Service Token (Required when enabled)</label>
            <input type="password" id="service-token-input" placeholder="Bearer token">
        </div>

        <div class="stat-card">
            <label>Session ID</label>
            <input type="text" id="session-input" value="session-demo-1">
        </div>

        <div class="stat-card">
            <label>Active Tier Lineup</label>
            <div style="display:flex; flex-direction:column; gap:6px; margin-top:8px;">
                <div><span class="tier-badge badge-fast">fast</span> Google Gemini 3.5 Flash-Lite</div>
                <div><span class="tier-badge badge-mid">mid</span> Anthropic Claude Sonnet 5</div>
                <div><span class="tier-badge badge-frontier">frontier</span> OpenAI GPT-5.6 Sol</div>
            </div>
        </div>

        <div class="stat-card">
            <label>Supported Files</label>
            <div style="font-size:0.75rem; color:var(--text-secondary); margin-top:6px; line-height:1.4;">
                📄 <b>Documents</b>: .pdf, .txt, .md, .csv, .json<br>
                💻 <b>Code</b>: .py, .js, .ts, .html, .css, .cpp, .go, .rs
            </div>
        </div>

        <button class="btn-clear" onclick="clearSession()">Clear Conversation State</button>
    </div>

    <div id="chat-container">
        <div id="messages">
            <div class="msg assistant">
                Hello! Enter any prompt or attach code / documents below (📄 .pdf, 💻 .py, .js, .json, .csv). The router will automatically categorize the task and route it to the optimal model tier.
            </div>
        </div>

        <div id="input-area">
            <div id="file-chips"></div>
            <div id="input-container">
                <input type="file" id="file-input" style="display:none" onchange="handleFileSelect(event)" multiple>
                <button class="btn-attach" onclick="document.getElementById('file-input').click()" title="Attach document or code file">📎</button>
                <textarea id="prompt-input" placeholder="Type a message or instruction for attached files..." onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendPrompt();}"></textarea>
                <button class="btn-send" id="send-btn" onclick="sendPrompt()">Send</button>
            </div>
        </div>
    </div>

    <script>
        let attachedFiles = []; // [{filename: str, content: str}]

        async function handleFileSelect(event) {
            const files = event.target.files;
            for (let i = 0; i < files.length; i++) {
                const file = files[i];
                try {
                    const content = await readFileAsText(file);
                    attachedFiles.push({ filename: file.name, content: content });
                } catch (e) {
                    alert('Error reading file ' + file.name + ': ' + e.message);
                }
            }
            renderChips();
            event.target.value = '';
        }

        function readFileAsText(file) {
            return new Promise((resolve, reject) => {
                const reader = new FileReader();
                reader.onload = (e) => resolve(e.target.result);
                reader.onerror = (e) => reject(e);
                reader.readAsText(file);
            });
        }

        function renderChips() {
            const chipsDiv = document.getElementById('file-chips');
            chipsDiv.innerHTML = '';
            attachedFiles.forEach((file, index) => {
                chipsDiv.innerHTML += `
                    <div class="file-chip">
                        📄 ${escapeHtml(file.filename)}
                        <span class="remove" onclick="removeFile(${index})">&times;</span>
                    </div>
                `;
            });
        }

        function removeFile(index) {
            attachedFiles.splice(index, 1);
            renderChips();
        }

        async function sendPrompt() {
            const input = document.getElementById('prompt-input');
            const prompt = input.value.trim();
            const sessionId = document.getElementById('session-input').value;
            const apiKey = document.getElementById('apikey-input').value.trim();
            const serviceToken = document.getElementById('service-token-input').value.trim();

            if (!prompt && attachedFiles.length === 0) return;

            const msgs = document.getElementById('messages');
            let userDisplay = escapeHtml(prompt);
            if (attachedFiles.length > 0) {
                const fileNames = attachedFiles.map(f => `📄 ${escapeHtml(f.filename)}`).join(', ');
                userDisplay = `<div><b>[Attached Files: ${fileNames}]</b></div>${userDisplay ? '<div>' + userDisplay + '</div>' : ''}`;
            }

            msgs.innerHTML += `<div class="msg user">${userDisplay}</div>`;
            input.value = '';
            const currentAttachments = [...attachedFiles];
            attachedFiles = [];
            renderChips();

            msgs.scrollTop = msgs.scrollHeight;

            const sendBtn = document.getElementById('send-btn');
            sendBtn.disabled = true;

            const loadingId = 'loading-' + Date.now();
            msgs.innerHTML += `<div class="msg assistant" id="${loadingId}">Analyzing files & routing to model tier...</div>`;
            msgs.scrollTop = msgs.scrollHeight;

            try {
                const reqBody = { prompt: prompt, session_id: sessionId };
                if (apiKey) reqBody.api_key = apiKey;
                if (currentAttachments.length > 0) reqBody.attachments = currentAttachments;

                const res = await fetch('/route', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        ...(serviceToken ? { 'Authorization': `Bearer ${serviceToken}` } : {})
                    },
                    body: JSON.stringify(reqBody)
                });

                if (!res.ok) {
                    const errPayload = await res.json().catch(() => ({ detail: `HTTP ${res.status} Error` }));
                    throw new Error(errPayload.detail || `HTTP ${res.status} Server Error`);
                }

                const data = await res.json();
                document.getElementById(loadingId).remove();

                const badgeClass = data.tier === 'frontier' ? 'badge-frontier' : (data.tier === 'mid' ? 'badge-mid' : 'badge-fast');

                msgs.innerHTML += `
                    <div class="msg assistant">
                        <div>${escapeHtml(data.response).replace(/\\n/g, '<br>')}</div>
                        <div class="meta-tag">
                            <span class="tier-badge ${badgeClass}">${data.tier}</span>
                            <span>Category: <b>${data.category}</b></span>
                            <span>Model: <b>${data.model}</b></span>
                            <span>Latency: <b>${data.latency_seconds}s</b></span>
                        </div>
                    </div>
                `;
            } catch(e) {
                document.getElementById(loadingId).remove();
                msgs.innerHTML += `<div class="msg assistant" style="border-color: #ef4444;">Error: ${e.message}</div>`;
            } finally {
                sendBtn.disabled = false;
                msgs.scrollTop = msgs.scrollHeight;
            }
        }

        async function clearSession() {
            const sessionId = document.getElementById('session-input').value;
            const serviceToken = document.getElementById('service-token-input').value.trim();
            await fetch('/session/' + sessionId, {
                method: 'DELETE',
                headers: serviceToken ? { 'Authorization': `Bearer ${serviceToken}` } : {}
            });
            document.getElementById('messages').innerHTML = '<div class="msg assistant">Session state cleared.</div>';
        }

        function escapeHtml(text) {
            return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
        }
    </script>
</body>
</html>"""
