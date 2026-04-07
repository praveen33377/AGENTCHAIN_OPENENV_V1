<<<<<<< HEAD
---
title: Customer Support Triage OpenEnv
emoji: robot
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# Customer Support Triage OpenEnv

**Project summary**: A real-world customer support environment implementing full OpenEnv API (`step`, `reset`, `state`) with typed Pydantic models and 3 graded tasks (easy/medium/hard). It includes a baseline inference script using OpenAI client and can run in Docker + HF Space.

## Motivation

Real customer support triage and planning is an everyday enterprise workflow with skill, scale and measurable outcomes. This environment models ticket classification, response drafting, and sprint planning with risks, partial rewards, and a deterministic grader.

## Project files

- `openenv_env.py`: Environment class, models, task definitions, reward function, graders.
- `openenv.yaml`: OpenEnv metadata and API contract.
- `server.py`: FastAPI server with `/reset`, `/step`, `/state`, `/health` endpoints.
- `inference.py`: Baseline LLM runner (OpenAI client), runs all 3 tasks and reports scores.
- `Dockerfile`: containerization for HF Spaces + local Docker.
- `requirements.txt`: dependencies.

## Inference compliance notes

- `inference.py` follows the sample inference pattern and uses `from openai import OpenAI`.
- Environment variables are defined in `inference.py`.
- Supported variables are `OPENAI_API_KEY`, `API_BASE_URL`, `MODEL_NAME`, optional `HF_TOKEN`, and optional `LOCAL_IMAGE_NAME` when using `from_docker_image()`.
- Defaults are set only for `API_BASE_URL` and `MODEL_NAME`.
- All LLM calls go through the OpenAI client configured from those variables.
- Stdout logs follow the required structured `START`, `STEP`, and `END` format.

## Environment interface

Observations:
- `step`: integer
- `ticket`: object with id/content/priority/keywords or null
- `task_id`, `task_description`
- `progress`: current ticket vs total

Action schema:
- `action_type`: `classify`, `respond`, `plan`, or `noop`
- `classification`: optional str
- `response`: optional str
- `plan`: optional str

Reward schema:
- `value`: float
- `reason`: text

### API behavior
- `reset(task_id)` returns initial observation
- `step(action)` returns `(observation, reward, done, info)`
- `state()` returns step count, index, done, history

## Tasks

1. **Easy**: priority classification of 3 tickets.
   - `classify` actions only.
   - Grader score: percent completed; reward for correct classification.

2. **Medium**: customer response drafting for 2 tickets.
   - `respond` actions.
   - Reward via keyword match plus partial progress.

3. **Hard**: multi-ticket triage + response + plan.
   - Must classify, respond, and then `plan`.
   - Plan score checks for priority/dependency terms.

## Reward and grader

- Partial progress credit in each step via `progress` function.
- Negative penalties for no-op and wrong or empty outputs.
- Final grader tracks fraction of tickets completed (0.0-1.0).

## Setup

```bash
git clone <your-repo>
cd new1
python -m pip install -r requirements.txt
```

Set these env variables:
- `API_BASE_URL` (your OpenAI endpoint)
- `MODEL_NAME` (e.g., `gpt-4o-mini`)
- `OPENAI_API_KEY`
- `HF_TOKEN` (for Space deployment, optional locally)
- `LOCAL_IMAGE_NAME` (optional, when using `from_docker_image()`)

Copy `.env.example` to `.env` locally and fill in your own tokens. Do not commit `.env`.

## Run locally

```bash
uvicorn server:app --host 127.0.0.1 --port 8080
```

Health check:
- `curl http://127.0.0.1:8080/health` should return 200 and `{ "status": "ok" }`
- if using PowerShell, `Invoke-RestMethod -Uri http://127.0.0.1:8080/health` works without interactive script warning
- avoid calling `0.0.0.0` from client-side tools; it is a bind address, not a reachable hostname

Debug endpoint:
- `curl http://127.0.0.1:8080/debug` returns `active_env` and state for troubleshooting

## Run inference baseline

```bash
python inference.py
```

Expect output with 3 tasks and reproducible reward/grade values.

## Docker

```bash
docker build -t openenv-cs-triage .
docker run -p 8080:8080 -e OPENAI_API_KEY="$OPENAI_API_KEY" -e API_BASE_URL="$API_BASE_URL" -e MODEL_NAME="$MODEL_NAME" openenv-cs-triage
```

## HF Space deploy

1. Create a new Hugging Face Space.
2. Choose `Docker` as the Space SDK.
3. Upload or push this repository to the Space.
4. In the Space `Settings` -> `Variables and secrets`, add:
   - `OPENAI_API_KEY`
   - `API_BASE_URL`
   - `MODEL_NAME`
5. The container serves on port `8080` and exposes `/reset`, `/step`, `/state`, `/health`.

Do not store tokens in committed files; keep them in the Space secrets UI.

## Validation

`openenv validate` checklist:
- `openenv.yaml` presence
- typed models exist
- `step`, `reset`, `state` endpoints exist
- `inference.py` runs

## Notes

- Designed to win by meeting all criteria: realistic domain, 3 graded tasks, partial reward, non-binary signal, full API, container deployment, reproducible baseline.
- This setup is extensible to production by adding session IDs, authentication, dynamic tickets, and richer scoring.
=======
# AGENTCHAIN_OPENENV_V1
A real-world customer support environment
>>>>>>> 2a80a340ccc73134eed3f907516a7eababb3044c
