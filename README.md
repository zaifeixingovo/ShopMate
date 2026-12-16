# ShopMate

ShopMate is a standalone e-commerce support-agent workbench. It combines a source-aware knowledge assistant with deterministic order tools, a human-review queue, and a small operations UI. It is an original implementation based on a common customer-support use case; it is not a copy of another project's source code.

## What works

- **Customer inbox:** create, search, reopen, and delete persisted conversations; stream assistant replies over Server-Sent Events (SSE).
- **Evidence-backed FAQ:** retrieve enabled articles with a BM25 keyword ranker and a character n-gram TF-IDF ranker, fuse rankings with Reciprocal Rank Fusion (RRF), and show the source article behind a reply.
- **Safe fallback:** when retrieval has no evidence for a low-risk question, decline to guess and ask for details without automatically handing the customer off. Greetings and product inquiries continue conversationally; product availability is not claimed because no live catalog is connected. Create a human-review item for explicit human requests, complaints, and urgent safety, security, or financial-risk cases.
- **Human reply loop:** after a handoff, the staff workbench exposes a manual reply composer in that session. Replies are saved as human-agent messages and close the pending follow-up item; they are not silently added to the FAQ.
- **Order tools:** look up seeded demo orders. If an order question arrives without an order number, ask for it and resume lookup when the customer replies. Refund questions show a policy/eligibility prompt; the demo agent never submits a refund or changes an order.
- **Knowledge operations:** add, edit, enable/disable, and delete articles.
- **Human-review flywheel:** write an approved answer to the knowledge base and close its review item in one API action.
- **Optional LLM:** set `DEEPSEEK_API_KEY` to enable DeepSeek Flash for intent classification and grounded answer phrasing. The default local mode has no model dependency at runtime and keeps tool routing, retrieval, citations, and fallback deterministic.
- **Persistence and deployment:** SQLite for local development; PostgreSQL 16 and Docker Compose for a self-contained deployment. The UI runs behind Nginx and proxies API/SSE requests.
- **Schema and quality:** Alembic migrations, pytest workflow/retrieval/API coverage, Ruff checks, TypeScript production build, and GitHub Actions CI.

## Architecture

```text
React + TypeScript UI
  ├── customer inbox ── SSE ── FastAPI
  ├── knowledge console ───────┤
  └── human-review queue ──────┤
                               ├── LangGraph: understand → route
                               │     ├── knowledge → BM25 + char n-gram → RRF → grounded answer
                               │     ├── order query / refund-policy tool
                               │     ├── greeting / product inquiry → conversational clarification
                               │     └── explicit human request / complaint / high-risk issue → handoff
                               ├── manual agent reply → conversation history + close handoff ticket
                               └── SQLAlchemy ── SQLite or PostgreSQL
```

## Run locally with Conda

Create and activate the project environment:

```bash
conda env create -f environment.yml
conda activate shopmate
cp .env.example .env
```

To use the model, add your DeepSeek key to `.env`. Leave it blank to run the deterministic demo mode. Do not commit `.env` or paste an API key into source code.

The `shopmate` environment installs Python 3.11, Node.js 22, backend libraries, and frontend build tools from conda-forge; `nodefaults` avoids Conda's Anaconda default channels. It uses SQLite locally, so no database server is needed for development.

Start the API from the project root:

```bash
uvicorn shopmate.api:app --app-dir src --reload --port 8000
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open <http://localhost:5174>. API docs are at <http://localhost:8000/docs>. The frontend dev server proxies `/api` and `/health` to the FastAPI service.

## Docker Compose

Copy `.env.example` to `.env`, set `DEEPSEEK_API_KEY` if needed, and start the application:

```bash
docker compose up --build
```

Open <http://localhost:8080>. Postgres data is persisted in a named volume. Set a strong `POSTGRES_PASSWORD` before a shared deployment. Keep the API behind a trusted network/reverse proxy: this initial workbench has no user login or role-based access control and is intended for local development or a protected demo network, not direct public exposure.

## Example flows

1. Ask **“邮费是多少？”**. The assistant retrieves the shipping article and returns its citation.
2. Ask **“帮我查下物流”**, then send **“240802”** when prompted. The assistant looks up the seeded demo order and tracking number.
3. Greet the assistant or ask about an unsupported low-risk topic. It responds normally or asks for details without creating a review item. Explicit human requests, complaints, and urgent safety/security/financial risks enter the review queue.
4. Open **待补充问题**, enter a reviewed answer, and save it to the knowledge base. The source becomes available to subsequent queries.

Seeded IDs such as `OD-240801` are synthetic demo records. They are not connected to a live shop, payment provider, carrier, or customer account.

## Checks

Backend:

```bash
pytest -p no:cacheprovider
ruff check src tests
```

Frontend:

```bash
cd frontend
npm run build
```

The tests cover Chinese tokenization, hybrid ranking, disabled knowledge filtering, low-risk clarification without handoff, greeting and product inquiries, explicit/high-risk escalation, cited answers, clarification/resume for order lookup, SSE persistence, review creation, and knowledge-base write-back.

## Deliberate scope and current limits

- The rankers are local BM25 and character n-gram TF-IDF; this build does not claim Milvus, BGE embeddings/reranking, or a measured Recall@5 benchmark.
- Demo order lookup and refund guidance are read-only. There is no real refund execution, external order API, customer identity verification, or live human-agent transport.
- When DeepSeek is configured, answer text streams from the model token-by-token through SSE while the worker persists the completed turn. Local mode streams its deterministic, source-grounded answer in short chunks.
- Langfuse/MCP integration, semantic embedding search, authentication/RBAC, rate limiting, and production secrets management are future work.
- DeepSeek calls require a valid key, network access, and a model/account that supports the configured model. If the LLM call fails, knowledge answers fall back to the retrieved source text and rule-based routing remains available.
