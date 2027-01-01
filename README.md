# ShopMate

ShopMate is a standalone e-commerce support-agent workbench. It combines source-aware RAG, intent-specific ReAct agents, local MCP tools, a human-review queue, and an operations UI. It is an original implementation based on a common customer-support use case; it is not a copy of another project's source code.

## What works

- **Customer inbox:** create, search, reopen, and delete persisted conversations; stream assistant replies over Server-Sent Events (SSE).
- **Evidence-backed RAG:** seed editable store policies, chunk enabled articles with overlap, embed them using local Ollama `bge-m3`, retrieve semantic neighbors from standalone Milvus, and fuse exactly two knowledge retrieval paths: BM25 and BGE-M3 dense-vector search, using RRF. Product and order database tools are separate business lookups, not additional knowledge-retrieval paths.
- **Six domain routes:** map fine-grained intents to `other_agent`, `store_qa_agent`, `product_consult_agent`, `order_query_agent`, `after_sales_agent`, and `complaint_human_agent`. The router selects a domain; each domain agent uses bounded tool calls and current context to decide what to query.
- **Conversation state:** keep the latest eight messages verbatim and persist a bounded extractive summary for older turns on the support session. Order lookup can pause for an order number and resume from the saved intent; summaries prioritize order IDs and user facts while requiring tools to re-check mutable facts.
- **Request tracing:** assign a local trace ID to each streamed turn and store it with the conversation record for debugging.
- **Optional LLM observability:** attach the Langfuse LangChain callback to each LangGraph turn when both Langfuse keys are configured; the trace ID is included as trace metadata.
- **Evidence-aware handoff:** when the knowledge base cannot support an answer, or a product cannot be found in the catalog, the assistant declines to guess and creates a human follow-up item. Explicit human requests, complaints, and urgent safety, security, or financial-risk cases use the same handoff path.
- **Human reply loop:** after a handoff, the staff workbench exposes a manual reply composer in that session. Replies are saved as human-agent messages and close the pending follow-up item; they are not silently added to the FAQ.
- **Store data:** seed 60 clothing/accessory SKUs with color/size variants and per-variant inventory, plus more than 300 customer-scoped orders containing product SKU, quantity, color, size, lifecycle status and tracking events. Product and order records are served as store facts to agents; the model is not prompted to answer with fixed sample templates.
- **Order and after-sales tools:** domain agents use MCP tools for product/variant search, item-specific order search, order detail/recent-order lookup, refund eligibility, refund-request registration, and human-review ticket creation. A product hint such as “卫衣” searches matching customer orders instead of silently selecting an unrelated recent order. Refund registration is idempotent and reports “application recorded / pending review”; it never claims approval or settlement.
- **Knowledge operations:** add, edit, enable/disable, and delete articles.
- **Human-review flywheel:** write an approved answer to the knowledge base and close its review item in one API action.
- **LLM orchestration:** set `DEEPSEEK_API_KEY` to enable DeepSeek Flash for intent understanding and bounded ReAct tool calls. Agents select MCP/RAG tools from the current question and conversation, then phrase replies from returned evidence. Database records remain the source of truth for prices, stock, orders, and refund eligibility. Without a configured model, deterministic grounded fallbacks remain available.
- **Persistence and deployment:** SQLite for local development; PostgreSQL 16 and Docker Compose for a self-contained deployment. The UI runs behind Nginx and proxies API/SSE requests.
- **Schema and quality:** Alembic migrations, pytest workflow/retrieval/API coverage, Ruff checks, TypeScript production build, and GitHub Actions CI.
- **Routing and evaluation:** `evaluation/route_cases.json` labels 47 routing, escalation and high-risk cases; `scripts/evaluate_routes.py` reports per-route Precision/Recall/F1, route accuracy, handoff precision/recall, high-risk handoff recall and required-tool Precision/Recall. The labeled set is a regression baseline, not live-customer performance.

## Architecture

```text
React + TypeScript UI
  ├── customer inbox ── SSE ── FastAPI
  ├── knowledge console ───────┤
  ├── demo clothing catalog ────┤
  └── human follow-up queue ────┤
                               ├── LangGraph router + domain agent nodes
                               │     ├── router → other / store-QA / product / order / after-sales / complaint-human
                               │     ├── ReAct loop: DeepSeek tool choice ↔ MCP stdio tools
                               │     │      └── product variants, item/order search, policies, refund request, handoff
                               │     ├── optional DeepSeek Flash: classify intent / phrase grounded answer
                               │     ├── knowledge → chunk → Ollama BGE-M3 → standalone Milvus
                               │     │              + BM25 + BGE-M3 dense vectors → RRF (two paths only)
                               │     └── missing evidence / human request / complaint / high risk → handoff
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

Pull the local semantic embedding model in WSL:

```bash
ollama pull bge-m3
```

ShopMate connects to standalone Milvus; it does not use Milvus Lite. For native WSL development, start Milvus, etcd and MinIO through Docker Compose, then keep `MILVUS_URI=http://127.0.0.1:19530` in `.env`:

```bash
docker compose up -d milvus
```

In the Compose application the API uses `http://milvus:19530` on the private service network. Check `/api/rag/status` to confirm Ollama, BGE-M3, and the Milvus collection are ready. When Ollama is unavailable, retrieval falls back to BM25; the agent still hands off when available evidence does not support an answer.

Langfuse is optional. Install its callback dependencies with `python -m pip install -e '.[observability]'`, then set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` in the local `.env`. `LANGFUSE_BASE_URL` is also accepted for compatibility. Configured traces may include prompts and model responses, so avoid sending personal or other sensitive customer data.

The product, order, policy, refund, and handoff tools are exposed as an MCP server over local stdio and invoked by their corresponding LangGraph domain-agent nodes. The API starts the MCP tool process on demand; no additional network port or real store credentials are required. Refund simulation writes a local audit row and always tells the customer that no real payment changed.

The `shopmate` environment installs Python 3.11, Node.js 22, backend libraries, and frontend build tools from conda-forge; `nodefaults` avoids Conda's Anaconda default channels. SQLite is used for local application records, while standalone Milvus runs in Docker Compose for BGE-M3 vectors.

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

Open <http://localhost:8080>. Compose starts a private Ollama service, pulls `bge-m3`, and persists Ollama, standalone Milvus, etcd, MinIO, and PostgreSQL data in named volumes. Milvus is bound to localhost on port 19530 by default. Set strong `POSTGRES_PASSWORD`, `MINIO_ROOT_USER`, and `MINIO_ROOT_PASSWORD` values before shared deployment. Keep the API behind a trusted network/reverse proxy: this workbench has no user login or role-based access control and is intended for local development or a protected network, not direct public exposure.

## Example flows

1. Ask **“邮费是多少？”**. The assistant retrieves the shipping article and returns its citation.
2. Ask **“帮我查下物流”**, then send **“240802”** when prompted. The assistant looks up the seeded demo order and tracking number.
3. Ask **“你们有哪些衣服？”** or **“这件连衣裙有货吗？”**. The assistant reads the demo clothing catalog and gives its listed price and inventory.
4. Ask **“我上次买的是什么？”**. The assistant checks order references in the conversation and then the demo customer's latest seeded order.
5. Ask about a policy absent from the knowledge base or an unknown product. The assistant creates a human follow-up; a staff reply can be sent in the same conversation.
6. Open **待跟进**, enter a reviewed answer, and save it to the knowledge base. The source becomes available to subsequent queries.

The 10 clothing products, prices, stock counts, customer account, and order IDs such as `OD-240801` are synthetic demo records. They are not connected to a live shop, payment provider, carrier, or customer account.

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

The tests cover Chinese tokenization, semantic plus lexical RRF ranking, disabled knowledge filtering, automatic handoff on missing evidence, demo product and inventory lookup, recent-order conversation context, explicit/high-risk escalation, cited answers, clarification/resume for order lookup, SSE persistence, review creation, and knowledge-base write-back.

## Deliberate scope and current limits

- Semantic retrieval uses local BGE-M3 embeddings stored in standalone Milvus, fused only with BM25 through RRF. No measured retrieval benchmark is claimed until an adjudicated support knowledge set is evaluated.
- Demo order lookup and refund guidance are read-only. There is no real refund execution, external order API, customer identity verification, or live human-agent transport.
- When DeepSeek is configured, answer text streams from the model token-by-token through SSE while the worker persists the completed turn. Local mode streams its deterministic, source-grounded answer in short chunks.
- MCP integration, authentication/RBAC, rate limiting, external observability, and production secrets management remain future work.
- A RoBERTa classifier is not trained or enabled: prompt plus deterministic workflow routing is the baseline; fine-tuning should follow a labeled intent dataset and baseline evaluation rather than synthetic accuracy claims.
- DeepSeek calls require a valid key, network access, and a model/account that supports the configured model. If the LLM call fails, knowledge answers fall back to the retrieved source text and rule-based routing remains available.
