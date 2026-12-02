# Riko — Full-Stack AI Companion

**Riko** is an end-to-end AI companion platform combining a **fine-tuned open-weight LLM (Qwen3)**, a **custom FastAPI OpenAI-compatible inference server**, and a **stateful Next.js 16 agent application** with long-term rolling memory, Redis caching, tool calling, and row-level security.

> Built as a hands-on engineering lab to own the entire LLM lifecycle—from dataset preparation, QLoRA fine-tuning, and Weights & Biases evaluation to self-hosted SSE token streaming and production-style agent infrastructure.

---

## Engineering Highlights

- **End-to-End LLM Ownership:** Fine-tuned `Qwen/Qwen3-0.6B` with 4-bit QLoRA adapters, padding-masked causal LM loss, and Weights & Biases evaluation (`eval_loss`, perplexity, and side-by-side generation tables), then merged and published to HuggingFace Hub ([`nadil-dulnidu/ai-girlfriend-Qwen3-finetuned-model-new`](https://huggingface.co/nadil-dulnidu/ai-girlfriend-Qwen3-finetuned-model-new)).
- **Drop-In OpenAI-Compatible Inference Server:** Built a Python FastAPI service (`finetune-model/`) exposing `POST /v1/chat/completions` with Bearer API key auth, local disk model caching, and non-blocking SSE token streaming via `TextIteratorStreamer`.
- **Two-Tier Long-Term Memory:** Implemented fire-and-forget rolling summarization that compresses older turns into a persistent summary watermark once a conversation exceeds 30 messages while keeping the latest 20 messages verbatim.
- **Time-Aware Tool Calling:** Equipped Riko with a `get_datetime` tool via Vercel AI SDK v7 so she can anchor free-form user memories to the current ISO timestamp and reason naturally about relative dates.
- **Cache-Aside Data Layer + RLS:** Paired Upstash Redis (TTL-based caching with write invalidation and graceful DB fallback) with Supabase PostgreSQL protected by Clerk JWT Row-Level Security policies.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Model & Fine-Tuning** | `Qwen/Qwen3-0.6B`, QLoRA (`peft`, `bitsandbytes`), HuggingFace `Trainer` & `datasets`, Weights & Biases |
| **Inference Server** | Python 3.13, FastAPI, PyTorch, HuggingFace `transformers`, `TextIteratorStreamer`, `uv` |
| **Frontend & API** | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, shadcn/ui, Framer Motion |
| **AI Orchestration** | Vercel AI SDK v7 (`ai`, `@ai-sdk/openai-compatible`, `@ai-sdk/react`), Zod tool schemas |
| **Auth, DB & Cache** | Clerk (JWT auth), Supabase PostgreSQL (RLS), Upstash Redis (REST cache-aside) |

---

## System Architecture

Riko is split into two decoupled services connected by an OpenAI-compatible HTTP contract—allowing the inference backend to be swapped between self-hosted Qwen3 and hosted providers without changing frontend code.

![High-level system architecture](assets/high-level-system-digram.png)

### End-to-End Chat & Streaming Flow (`POST /api/chat`)

Every message runs through Clerk authentication, Supabase ownership checks, Redis cache-aside reads, dynamic system prompt assembly, SSE streaming (with up to 5 tool-calling steps), and asynchronous post-turn summarization:

![Chat request and streaming sequence diagram](assets/Chat%20Request%20%26%20Streaming%20Sequence%20Diagram.png)

---

## Architecture Deep Dive

### 1. Fine-Tuning & Evaluation Pipeline (`notebooks/`)

- **Dataset & Preprocessing:** Splits [`nadil-dulnidu/ai-girlfriend-chat-dataset`](https://huggingface.co/datasets/nadil-dulnidu/ai-girlfriend-chat-dataset) (90% train / 10% eval) and masks pad tokens with `-100` in `labels` so training and evaluation loss reflect only real response tokens.
- **QLoRA Training & Evals:** Trains 4-bit NF4 LoRA adapters (`r=16`, `lora_alpha=32`) with step-level evaluation, `load_best_model_at_end=True`, and experiment tracking in **Weights & Biases** (`train/loss`, `eval/loss`, `eval/perplexity`, and qualitative `eval/generations` comparison tables).
- **Publishing:** Merges LoRA adapters back into the base weights and uploads the standalone model to HuggingFace Hub for the inference server to pull and cache on startup.

![Fine-tuning, evaluation, and model publishing pipeline](assets/Fine-Tuning%2C%20Evaluation%20%26%20Model%20Publishing%20Pipeline.png)

#### Training & Evaluation Results (Weights & Biases — `qwen3-0.6b-qlora-v2`)

| Metric / Setting | Value |
|---|---|
| **Base Model & Method** | `Qwen/Qwen3-0.6B` · 4-bit NF4 QLoRA (`r=16`, `alpha=32`, `q_proj`/`v_proj`) |
| **Trainable Parameters** | `2,293,760` / `598,343,680` (**0.3834%**) |
| **Dataset Split** | `432` train / `48` eval (`480` total, `MAX_LEN=256`, pad masked `-100`) |
| **Schedule & Optimizer** | `12` epochs (`168` steps), effective batch `32`, LR `1e-4`, `paged_adamw_8bit` (`14m 01s` on CUDA) |
| **Best Checkpoint** | **Step 70** (`eval_loss = 1.6239`, `eval/perplexity = 5.07`, restored via `load_best_model_at_end`) |
| **Published Artifact** | [`nadil-dulnidu/ai-girlfriend-Qwen3-finetuned-model-new`](https://huggingface.co/nadil-dulnidu/ai-girlfriend-Qwen3-finetuned-model-new) |

- **Convergence & Early Overfitting Detection:** `train/loss` decreased steadily from `1.403` (step 14) to `0.802` (step 168), while `eval/loss` reached its minimum (`1.6239`) at **step 70 (~epoch 5)** before climbing to `1.7225` by step 154. With `load_best_model_at_end=True`, `Trainer` automatically reverted to the step-70 weights (`eval/perplexity ≈ 5.07`).
- **Qualitative Gains & System-Prompt Design:** On held-out prompts (`eval/generations`, 25 samples), the base model produced meta-commentary (*"Okay, so Mikasa is the one responding..."*), whereas the fine-tuned model adopted warm, direct conversational tone. Because the dataset contains mixed persona names (e.g., *Mikasa* / *Kaito*), Riko's runtime **dynamic system prompt** in `chat-app/` anchors her identity and memories cleanly at inference time.

| Training Loss (`train/loss`) | Validation Loss (`eval/loss`) |
|---|---|
| ![Training loss curve](assets/train-loss.png) | ![Validation loss curve](assets/eval-loss.png) |

![Validation perplexity](assets/eval-perplexity.png)

![Held-out qualitative evaluations in Weights & Biases](assets/eval-generations.png)

---

### 2. FastAPI Inference Server (`finetune-model/`)

- **OpenAI-Compatible Contract:** Exposes `POST /v1/chat/completions` (streaming and non-streaming) alongside `/health`, `/generate`, and `/generate/stream`, protected by `verify_api_key` middleware.
- **Prompt Formatting & Streaming:** Formats chat history with `tokenizer.apply_chat_template(..., enable_thinking=False)` and runs `model.generate()` in a background thread feeding `TextIteratorStreamer` for low-latency SSE chunks.
- **Local Model Caching:** Downloads from HuggingFace Hub on first boot and saves locally so subsequent restarts load directly from disk.

![FastAPI inference server internals](assets/FastAPI%20Inference%20Server%20Internals.png)

---

### 3. Stateful Agent Layer, Memory & Caching (`chat-app/`)

#### Two-Tier Rolling Summarization & Dynamic Persona
Instead of truncating long conversations, Riko combines **user-configurable persona & memories** (`agent_settings`), a **rolling conversation summary** (`conversations.summary`), the **last 20 verbatim messages**, and real-time **temporal context** (`get_datetime`). Summarization triggers asynchronously (`maybeSummarize`) after a reply once total messages exceed `30` and at least `10` new unsummarized messages have accumulated past the `summarized_through` watermark.

![Rolling summarization and two-tier memory architecture](assets/Rolling%20Summarization%20%26%20Two-Tier%20Memory%20Architecture.png)

#### Database Schema & Cache-Aside Strategy
- **PostgreSQL (Supabase):** Stores `conversations`, `messages` (JSONB `parts` + flattened `content`), and per-user `agent_settings` with Row-Level Security enforcing `(auth.jwt() ->> 'sub') = user_id`.
- **Upstash Redis:** Serves hot reads for `messages:{conversationId}` (120s TTL), `agent_settings:{userId}` (300s TTL), and `summary:{conversationId}` (300s TTL), invalidating on writes and falling back gracefully to Supabase if Redis is unavailable.

![Database schema ERD](assets/Database%20Schema%20%28ERD%29.png)

![Redis cache-aside layer](assets/Redis%20Cache-Aside%20Layer.png)

---

## Project Structure

```text
AI-girlfriend/
├── assets/                       # Excalidraw sources, exported architecture diagrams & blueprints
├── notebooks/
│   └── ai_girlfriend_finetuning.ipynb  # Qwen3 QLoRA fine-tuning, W&B evals & HF Hub publish
├── finetune-model/               # Python FastAPI inference server
│   ├── app/
│   │   ├── main.py               # FastAPI lifespan model loading & router setup
│   │   ├── model.py              # Local model caching & prompt builder
│   │   ├── middleware/auth.py    # Bearer API key verification
│   │   └── routes/               # /v1/chat/completions, /generate, /generate/stream
│   ├── server.py                 # Uvicorn entrypoint
│   └── pyproject.toml            # Python dependencies (uv)
└── chat-app/                     # Next.js 16 full-stack chat application
    ├── app/
    │   ├── (app)/chat/           # Authenticated chat UI
    │   ├── (auth)/               # Clerk sign-in / sign-up routes
    │   └── api/                  # /api/chat, /api/conversations, /api/settings
    ├── components/               # Chat thread, sidebars, Riko settings drawer, shadcn/ui
    ├── lib/
    │   ├── ai/                   # provider.ts, system-prompt.ts, summarize.ts, tools.ts
    │   ├── cache/                # Redis cache-aside (messages, settings, summary)
    │   └── db/                   # Supabase queries & message converters
    └── supabase/migrations/      # PostgreSQL schema & Clerk RLS policies
```

---

## Running Locally

### Prerequisites
- **Node.js 20+** and **npm**
- **Python 3.13+** and [**uv**](https://docs.astral.sh/uv/)
- **Clerk**, **Supabase**, and **Upstash Redis** accounts (GPU recommended for fast inference, CPU supported)

### 1. Start the Inference Server (`finetune-model/`)

```bash
cd finetune-model
uv sync
uv run python server.py
# Downloads model on first run and starts on http://localhost:8000
```

Verify health: `GET http://localhost:8000/health`

### 2. Configure & Start the Chat App (`chat-app/`)

```bash
cd chat-app
cp .env.example .env
```

Populate `.env`:

```env
# Clerk authentication
NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=
CLERK_SECRET_KEY=

# Inference server
QWEN3_API_URL=http://localhost:8000/v1
QWEN3_API_KEY=
QWEN3_MODEL=qwen3-finetuned

# Supabase database
NEXT_PUBLIC_SUPABASE_URL=
NEXT_PUBLIC_SUPABASE_ANON_KEY=
SUPABASE_SERVICE_ROLE_KEY=

# Upstash Redis cache
UPSTASH_REDIS_REST_URL=
UPSTASH_REDIS_REST_TOKEN=
```

Apply the SQL migration in [0001_init.sql](chat-app/supabase/migrations/0001_init.sql) to your Supabase project, then run:

```bash
npm install
npm run dev
# App runs at http://localhost:3000
```

---

## License

MIT — see [LICENSE](LICENSE).
