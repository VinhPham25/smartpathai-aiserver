# smartpathai-aiserver Docker Guide

This guide covers:
- running the AI server by itself
- running AI server + MongoDB with Docker Compose

## File Structure Example

```text
bdbi/
|- docker-compose.yml
|- docker-compose.dev.yml
|- .env
|- smartpathai-aiserver/
   |- Dockerfile
   |- dockerFiles/
      |- docker-compose.yml
      |- docker-compose.dev.yml
      |- .env.example
```

## Before You Start

- Install Docker Desktop (or Docker Engine + Compose plugin).
- Use project root (`bdbi`) for compose commands.

## Option A: Run AI Server By Itself

1. Go to the AI server folder and copy env template:

```bash
cd bdbi/smartpathai-aiserver
cp dockerFiles/.env.example ./.env
```

2. Edit `./.env` and set:

- `NEO4J_URI`
- `NEO4J_USERNAME`
- `NEO4J_PASSWORD`
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`

3. Build and run:

```bash
docker build -t smartpathai-aiserver .
docker run --rm -p 8000:8000 --env-file .env smartpathai-aiserver
```

AI server URL: `http://localhost:8000`

## Option B: Run AI Server + MongoDB With Compose

1. Copy compose files and env template to project root:

```bash
cd bdbi
cp smartpathai-aiserver/dockerFiles/docker-compose.yml ./docker-compose.yml
cp smartpathai-aiserver/dockerFiles/docker-compose.dev.yml ./docker-compose.dev.yml
cp smartpathai-aiserver/dockerFiles/.env.example ./.env
```

2. Edit root `./.env` and set:

- `NEO4J_URI`
- `NEO4J_USERNAME`
- `NEO4J_PASSWORD`
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`

3. Run build mode:

```bash
docker compose -f docker-compose.yml up --build
```

4. Run live dev mode (AI server code changes reflected without rebuilding):
This mode uses a bind mount for `smartpathai-aiserver` so Python API changes are picked up with auto-reload.
```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

5. Stop:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml down
```
