# smartpathai-aiserver Docker Guide

Run the AI server by itself, or AI server + MongoDB with Compose.

Workspace root = the folder that contains `smartpathai-aiserver/` (this guide calls it `SmartPathAI`).

## File layout

```text
SmartPathAI/
├── docker-compose.yml          # copied from smartpathai-aiserver/dockerFiles/
├── docker-compose.dev.yml
├── .env
└── smartpathai-aiserver/
    ├── Dockerfile              # uvicorn on 8080
    └── dockerFiles/
        ├── docker-compose.yml
        ├── docker-compose.dev.yml
        └── .env.example
```

## Before you start

- Docker Desktop (or Engine + Compose).
- Use `SmartPathAI/` for compose commands.

## Option A: AI server only

```bash
cd SmartPathAI/smartpathai-aiserver
cp .env.example .env     # fill OpenAI + Neo4j (+ Document AI if needed)
docker build -t smartpathai-aiserver .
docker run --rm -p 8000:8080 --env-file .env smartpathai-aiserver
```

The image listens on **8080**. Map host **8000** → container **8080**.

API: [http://localhost:8000/docs](http://localhost:8000/docs)

## Option B: AI server + Mongo with Compose

1. Copy files to the workspace root:

```bash
cd SmartPathAI
cp smartpathai-aiserver/dockerFiles/docker-compose.yml ./docker-compose.yml
cp smartpathai-aiserver/dockerFiles/docker-compose.dev.yml ./docker-compose.dev.yml
cp smartpathai-aiserver/dockerFiles/.env.example ./.env
```

2. Set `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `OPENAI_API_KEY` in root `.env`.

3. Build mode:

```bash
docker compose -f docker-compose.yml up --build
```

The AI `Dockerfile` uses port **8080**. This compose file maps `8000:8000`. Prefer **dev overlay** (below), which runs uvicorn on 8000, or change the mapping to `8000:8080`.

4. Live dev (bind-mount + `--reload` on port 8000):

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

5. Stop:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml down
```

Full website + AI + Mongo: [../Smart-Path-AI/docker.md](../Smart-Path-AI/docker.md).
