# AVITECHNO Enterprise AIOps & MLOps Platform v1.0

A Senior AI Engineer portfolio lab by Avinash Kumar. Predict infrastructure incident risk and retrieve approved troubleshooting knowledge from sample runbooks. Local-first, CPU-only, free offline inference after dependencies are installed.

## Quick start — Windows
Extract this ZIP to a new folder, e.g. D:\Projects\AVITECHNO-AIOps-ML. Install Python 3.12. Open PowerShell in the extracted project directory:
```powershell
py -3.12 -m venv .venv
$Python = ".\.venv\Scripts\python.exe"
& $Python -m pip install -r requirements.txt
& $Python -m ml.train
& $Python -m unittest discover -s tests -v
& $Python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 and http://127.0.0.1:8000/docs. Use Ctrl+C to stop. Alternatively run Start.cmd (subject to your organization's PowerShell script-signing policy). The explicit commands above do not require changing execution policy.

Linux/macOS: `python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`, then use `.venv/bin/python` for the same train/test/uvicorn commands.
Docker: `docker compose up --build` (requires Docker). No live cloud credentials are needed for the local demo.

## Architecture
```mermaid
flowchart TD
    T[Telemetry generator] --> S[(SQLite)]
    S --> M[Train and validate three models]
    M --> V[Versioned model]
    V --> P[FastAPI predict]
    R[Approved runbooks] --> I[Vector index]
    I --> A[Retrieval and optional LLM]
    P --> D[Web dashboard]
    A --> D
    P --> O[Metrics and drift]
```

## Data and model
6,000 seeded synthetic records: 60% train, 20% validation, 20% test. SQL persists and extracts six features with an incident label. Compare logistic regression, random forest and histogram gradient boosting. Select validation PR AUC, tune F1 threshold on validation and evaluate held-out test. ROC AUC quality gate 0.60 is a demo gate, not an enterprise acceptance criterion. Model version, checksum, dataset hash, feature list, threshold and metrics written to artifacts/<version>/; current.txt is updated atomically. Restart API after training to load the new version. Preserve the previous version to roll back by restoring its version pointer and restarting, only for trusted artifacts.

Synthetic labels represent a simulated relationship, not proven forecasting. Real project requires defined future prediction horizon, temporal/group splitting, validated incident labels, calibration, security approval and real-world evaluation.

## API
GET /healthz, /readyz; GET /model; POST /predict; POST /ask; GET /drift; GET /metrics.
Example:
```powershell
$body = @{cpu_pct=85;memory_pct=82;disk_pct=73;latency_ms=140;error_rate_pct=4;packet_loss_pct=2} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType application/json -Body $body
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType application/json -Body (@{question="How to investigate WAN packet loss?"}|ConvertTo-Json)
```
Set APP_API_KEY to a random secret if testing protected endpoints, send X-API-Key header or enter key in dashboard. APP_ENV=production requires a nonempty key. Local mode is intended for loopback only. Never expose directly to the public internet.

## Optional semantic RAG
Default: TF-IDF vectors, NumPy similarity, verbatim approved runbooks with IDs (no generative AI, no API costs).
API mode: OpenAI-compatible service supporting /embeddings and /chat/completions with Bearer auth. Check provider terms and model compatibility. Configure via PowerShell environment variables (do not commit secrets):
```powershell
$env:AI_PROVIDER="api"
$env:LLM_BASE_URL="https://YOUR_APPROVED_PROVIDER/v1"
$env:LLM_API_KEY="YOUR_SECRET"
$env:EMBEDDING_MODEL="YOUR_EMBEDDING_MODEL"
$env:CHAT_MODEL="YOUR_CHAT_MODEL"
& $Python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Only use synthetic/public data with external providers unless your organization authorizes otherwise. API mode sends knowledge snippets and user questions to configured provider. It may incur costs. This path is mocked in tests, not validated against a real provider.
Optional FAISS: install requirements-vector.txt and set VECTOR_BACKEND=faiss before starting. This adds an exact similarity vector index; not a production multi-tenant vector DB. FAISS package availability depends on OS/Python.
Reset local mode with `$env:AI_PROVIDER="local"` and `$env:VECTOR_BACKEND="numpy"` before launch.

## JD mapping
| JD skill | Implementation / status |
|---|---|
| Python and SQL | Executed synthetic data pipeline, SQLite queries |
| ML frameworks | Executed scikit-learn models and evaluation |
| Production inference | Tested local FastAPI prediction with validation and model version |
| ML pipelines and MLOps | Training/evaluation, quality gate, model manifest, CI template |
| LLMs, prompting, RAG | Tested offline retrieval; API generation/embeddings mocked |
| Vector database | NumPy exact retrieval; optional FAISS index, external vector database extension |
| Cloud ML | Azure ML custom deployment template, AWS/GCP roadmap; not deployed |
| Docker/Kubernetes | Dockerfile, Compose, manifests, probes, HPA; not runtime tested |
| MLflow | Optional local tracking adapter; not runtime tested |
| Monitoring | Tested counters and sample shift heuristic; not production-scale monitoring |
| Security/governance | API key, input validation, artifact integrity, source grounding, human approval requirement; further controls needed |
| Performance/cost | Simpler CPU model selected by metrics; optimization exercises in guide |

## Project files
- app/main.py, dashboard.html, rag.py — API, dashboard and knowledge retrieval
- ml/train.py — data, train, validate, evaluate and version
- data/runbooks.json — eight sample IT runbooks
- tests/test_system.py — local and mocked API integration tests
- docs/DEPLOYMENT.md — Docker, Kubernetes, Azure ML, MLflow, architecture governance
- docs/INTERVIEW.md — interview answers, 14-day practice plan
- docs/TEST_RESULTS.md — executed local test results
- deploy/ — deployment manifests
- .github/workflows/ci.yml — automated CI workflow, no automatic deployment

## Limitations and production hardening
This is a portfolio lab, not a certified production system. No live infrastructure, cloud resources or real credentials are included. Protect data, use SSO/RBAC, trustworthy artifact provenance, TLS, audit logs, rate limits and centralized observability. Current drift detection is process-local; insufficient samples yields no signal. The LLM cannot execute actions. Neither prompts nor API keys alone are complete security controls. Use per-document authorization, groundedness evaluations and human approval. Test all optional integrations before production.

## SQL and performance practice
Run queries in data/analysis.sql against the SQLite DB generated during training. With API running, execute `python scripts/benchmark.py --requests 100 --workers 4` to obtain measured local RPS, failures and p50/p95 successful request latency. Do not treat local performance as cloud SLA.

## AVITECHNO branding
The dashboard includes the original orange tiger company logo and saved AVITECHNO favicon. Assets are served locally from app/static, including the favicon for Swagger and ReDoc. The original v1.0 ML pipeline and APIs are unchanged. For an existing installation, stop Uvicorn and copy the app folder from this archive into the same project path, preserving .venv, artifacts, data and MLflow logs. Restart the server and refresh the browser.


## End-user IT Support Chatbot

Open `/chatbot` from the dashboard. The chatbot uses the same authenticated
`POST /ask` endpoint, Ollama-compatible embeddings and optional FAISS vector
index. The knowledge catalog contains 40 sample operational runbooks covering
employee support and infrastructure administration. They are original,
generic guidance, not verified company-specific procedures or live incident
data. Review them with your IT and security teams before employee rollout.

Each question is independent; visible chat history stays in the browser tab
and is not saved by the application. Source cards show the retrieved text and
similarity (not confidence or accuracy). If generation omits citations or
cites an unknown runbook, the API returns retrieved excerpts instead.
Citation validation is not a guarantee of factual grounding. Do not provide
passwords, MFA codes, recovery keys or sensitive business data. No commands
are executed and no tickets are created. Production rollout requires
individual identity, role-based access, abuse controls and knowledge governance.

For local testing, run the normal unittest suite and browse
`http://127.0.0.1:8000/chatbot` after starting the application. For Docker
Desktop Kubernetes, keep the existing Ollama configuration and update the
serving image to a validated image published by the CI workflow.


## Local knowledge management lab (document ingestion)

The separate local authoring service accepts approved TXT, Markdown, DOCX
and text-based PDF documents (maximum 4 MiB per file, 80,000 extracted
characters, 300 catalog chunks). Documents are split into overlapping
chunks and stored in a SQLite catalog. The chatbot loads active chunks
at startup when KB_CATALOG_PATH points to that catalog. Uploaded document
citations start with DOC-. Disable a document then restart the chatbot to
remove it from retrieval. Disable retains the extracted text in SQLite.

Windows:
```powershell
$Python = "$PWD\.venv\Scripts\python.exe"
& $Python -m pip install -r requirements.txt
$env:KB_CATALOG_PATH = "$PWD\knowledge-private\knowledge.db"
$env:KB_ADMIN_KEY = & $Python -c "import secrets; print(secrets.token_urlsafe(32))"
# Copy this value privately into the local portal's Administrator key field.
$env:KB_ADMIN_KEY
& $Python -m uvicorn app.knowledge_admin:app --host 127.0.0.1 --port 8010
```

Open http://127.0.0.1:8010 and upload docs/KNOWLEDGE_DEMO.txt after
explicitly approving it. In a second PowerShell window set the same
KB_CATALOG_PATH, configure the existing AI_PROVIDER and VECTOR_BACKEND
environment variables and run app.main:app on localhost port 8005.
Ask: "What should I do for Orion lab printer calibration code ORN-482?"
Restart the chatbot after catalog changes; the admin portal does not
mutate the live chatbot index. The normal deployment without a catalog
continues serving the bundled 40 runbooks.

Do not commit the SQLite catalog or any real company files, and use only
approved non-sensitive sample content. The knowledge-private folder is
ignored by Git and Docker; serving CI runs only the bundled demo catalog.
The portal requires a separate administrator key and is designed for
loopback-only access, not a production service. It is not malware scanning,
SSO or RBAC; file parser limits are not a sandbox. Use trusted documents,
keep parser dependencies updated, and do not upload secrets. Scanned PDFs
need separate OCR. Persistent vectors, shared multi-replica knowledge
storage, cross-pod refresh and production access control are future work;
the SQLite catalog persists but the FAISS index is rebuilt at startup.

## Persistent semantic embedding cache

For the local API-mode RAG lab, set a private cache path before launching
the chatbot. The first startup computes document embeddings; subsequent
startups reuse the exact normalized float32 matrix when the ordered corpus,
embedding endpoint, model name and revision are unchanged. FAISS IndexFlatIP
is reconstructed from these vectors rather than loading a serialized native
index. Query embedding and LLM generation still call the configured API.

```powershell
$env:KB_CATALOG_PATH = "$PWD\knowledge-private\knowledge.db"
$env:KB_EMBED_CACHE_PATH = "$PWD\knowledge-private\embeddings.db"
$env:KB_EMBED_REVISION = "nomic-embed-text-local-v1"
```

Keep the revision value stable between restarts. If you update or replace the
embedding model under the same Ollama tag, change KB_EMBED_REVISION before
restarting. Corpus changes (including disable) automatically invalidate the
cache. A checksum/shape/norm mismatch triggers a rebuild; an unwritable or
unusable cache falls back to in-memory vectors. The cache database contains
potentially sensitive embeddings and must stay in knowledge-private, excluded
from Git and Docker. Use a trusted local filesystem; the checksum detects
accidental corruption, not malicious changes by a local writer.

To verify cold and warm starts, instantiate KnowledgeBase twice and print
embedding_cache_status (miss, hit, disabled or write_failed), matrix shape
and FAISS index size. Tests cover cache reuse, content/revision invalidation,
checksum failure and invalid upstream responses. This is optional local
persistence, not a shared multi-pod vector database or persistent HNSW index.

## RAG quality evaluation lab

The 23 public, hand-labelled cases in `data/rag_eval.json` include 20
answerable IT queries and three unrelated queries. Run the deterministic
TF-IDF baseline without a private catalog, then compare semantic retrieval
with the existing Ollama + FAISS configuration.

```powershell
$env:AI_PROVIDER = "local"
$env:VECTOR_BACKEND = "numpy"
Remove-Item Env:\KB_CATALOG_PATH -ErrorAction SilentlyContinue
Remove-Item Env:\KB_EMBED_CACHE_PATH -ErrorAction SilentlyContinue
& $Python -m scripts.rag_evaluate --answers --gate
Start-Process ".\artifacts\rag-evaluation\index.html"
```

For semantic retrieval, restore the API/FAISS variables from the preceding
section and run `python -m scripts.rag_evaluate --output artifacts/rag-semantic`.
Add `--answers` to measure end-to-end latency, citation validity and answer
type, rather than retrieval alone. This can be slow with a CPU-hosted LLM.
Reports contain expected/retrieved identifiers and metrics, not questions,
document text or generated answers; keep private-corpus reports local.
The retrieval benchmark labels cover the public runbooks only, so a private
catalog may change the rankings and abstention results.

Hit rate measures at least one relevant result; recall@K measures fraction
of labelled relevant documents retrieved; precision@K divides relevant hits
by K even if fewer than K results are returned; MRR averages the inverse
first relevant rank (zero for misses). Positive cases have these metrics;
negative cases measure abstention instead. Latency excludes startup and
uses the nearest-rank p95. The optional gate requires hit rate >= 0.85,
MRR >= 0.70, and abstention >= 0.66. With answers it also requires valid
citation structure and human approval flags for all cases.

GitHub Actions runs the offline baseline before publishing the image and
uploads the JSON and HTML report separately. Unit tests include a mocked
prompt-injection/fabricated-citation case. Citation validity and fallback
are structural checks, not proof of factual accuracy or prompt-injection
resistance. The small benchmark is not an independent production test set;
human review of generated answers remains necessary.

### Troubleshoot live LLM timeout

If Ollama generation times out, the evaluation now records each upstream
HTTP failure with its stage and exception type, continues the remaining
cases, writes both reports and exits nonzero. A generation failure keeps its
measured retrieval result; retrieval failures are excluded from ranking
averages and counted separately, never treated as abstentions.
Citation and approval rates count failed answer cases as failures.
An initialization failure still stops the evaluator before any cases run.

For a small CPU-hosted generation smoke test use a bounded completion:

```powershell
$env:LLM_MAX_TOKENS = "160"
$env:LLM_TIMEOUT_SECONDS = "120"
& $Python -m scripts.rag_evaluate --answers --limit 3 --output artifacts/rag-genai-smoke
```

The token cap is optional; it may truncate answers, so document the value
when comparing experiments. Run the full dataset without `--limit` for
benchmark results. `--limit` cannot be used with the regression gate.
Remove LLM_MAX_TOKENS from your environment to restore the default API
generation behavior. A timeout does not prove a retrieval or model-quality
failure, but it must be counted as an operational failure.

## Multi-turn IT support chatbot

The chatbot at `/chatbot` now sends a bounded client-carried conversation
to `POST /chat`. Existing `POST /ask` remains single-turn and unchanged.
The browser keeps at most four successful exchanges (initial topic and
three most recent exchanges) in memory, not localStorage, cookies or a
server-side conversation database. Different tabs do not share memory,
and replicas need neither sticky sessions nor a shared session store.

Choose **Auto-detect follow-up**, **Follow up on previous question** or
**Start a new topic** before sending. Auto mode uses a small English
heuristic, not an LLM classifier. For ambiguous questions, Hindi/Hinglish
or missed follow-up detection, select the explicit follow-up option.
New topics reset the active context after successful completion. Clear
chat, reload, or API key change clears local conversation memory. Earlier
visible transcript messages may remain until Clear chat.

For follow-ups, retrieval searches the previous topic question plus the
current question; API generation receives bounded prior exchanges as
untrusted context, not evidence. It still requires current retrieved
runbook citations. Local TF-IDF mode returns excerpts rather than tailored
LLM answers. Requests use the existing API-key policy and are counted under
the existing ask metrics. Client-carried history is not authenticated
server-side memory, cannot be trusted as instructions, and is sent to the
configured model in API mode. No server-side history retention is added.
Enterprise identity/RBAC and per-document permissions remain future work.

Example using the local lab:

```powershell
$body = @{
    question = "What next?"
    history = @(@{question="WAN packet loss VPN latency"; answer="Check VPN tunnel state."})
    context_mode = "follow_up"
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri "http://127.0.0.1:8011/chat" -Method Post -ContentType "application/json" -Body $body
```

Expected: context_used true, history_turns_used 1, RB-002 retrieved.
No history in a later request means no memory is reused. The tests use
offline TF-IDF and a mock LLM and validate bounds, context isolation,
authorization and fabricated-citation fallback. This does not prove full
adversarial resistance or provide enterprise SSO.

## Local JWT authentication and role-based access control (lab)

The default legacy mode retains the existing optional APP_API_KEY behavior.
An opt-in RBAC mode replaces that shared key for protected application
routes with 15-minute signed JWTs (fixed HS256 algorithm, issuer, audience,
required claims and expiry checks). Every authenticated request checks the
current account and revision in the private SQLite database. Passwords
are salted scrypt hashes. Missing/invalid tokens return 401; authenticated
users without the necessary role receive 403. The local login throttle
serializes password hashing and limits attempts per process.

| API | user | helpdesk | admin |
|---|---|---|---|
| /ask, /chat, /auth/me | yes | yes | yes |
| /model, /predict, /drift | no | yes | yes |
| /metrics, /auth/users | no | no | yes |

Health/readiness, UI shells and API documentation remain public. Account
creation and disable/enable are local operator CLI actions only. Disabling
or re-enabling an account changes its revision and invalidates old tokens.
The read-only user list excludes hashes and salts. The separate knowledge
administration app on port 8010 retains its own key and is not integrated
into this RBAC model. All authenticated chatbot users can retrieve all
active configured knowledge chunks; there is no per-document ACL.

Initialize the private database; the CLI asks for passwords interactively:

```powershell
$env:APP_USER_DB = "$PWD\knowledge-private\auth.db"
& $Python -m app.access add labadmin admin
& $Python -m app.access add labhelpdesk helpdesk
& $Python -m app.access add labuser user
& $Python -m app.access list
$env:APP_JWT_SECRET = & $Python -c "import secrets; print(secrets.token_urlsafe(48))"
$env:APP_AUTH_MODE = "rbac"
& $Python -m uvicorn app.main:app --host 127.0.0.1 --port 8013
```

Use distinct strong passwords and do not print the signing secret or JWTs.
Dashboard and chatbot display independent sign-in forms in RBAC mode; token
is stored only in page memory, not cookies or localStorage. Navigate or
reload to log in again. Sign-out clears the local page token and does not
revoke a copied JWT; disable/re-enable the account to invalidate all old
tokens. Keep the DB and signing secret private. For a shared deployment,
use TLS, an external identity provider, shared rate limiting, managed
secrets, a shared user store, identity-based document ACLs and audit logs.
This local lab deliberately refuses APP_ENV=production with RBAC enabled.
Do not enable it in the existing Kubernetes manifest yet; Prometheus
requires a separate authenticated machine identity in that mode.

### Recover local lab credentials

If account creation reports a password mismatch, retry the add command
for that account only. To recover an existing account, use the local
operator CLI:

```powershell
$env:APP_USER_DB = "$PWD\knowledge-private\auth.db"
& $Python -m app.access reset-password labadmin
& $Python -m app.access verify-password labadmin
```

The reset preserves the account role and active status, replaces its
salt/hash, and increments the revision (invalidating existing tokens).
The verification command checks the password locally without issuing or
printing a JWT. Never paste passwords or tokens into chat or command-line
arguments. Do not delete the existing database to recover access.
