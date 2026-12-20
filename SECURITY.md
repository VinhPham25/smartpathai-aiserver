# Security Policy

## Supported versions

Only the latest commit on `main` (the deployed version) receives security fixes.

## Reporting a vulnerability

**Please do not open a public issue for security problems.**

Report privately using GitHub's private vulnerability reporting
(repository **Security** tab → **Report a vulnerability**). Include:

- A description of the issue and its impact
- Steps to reproduce, or a proof of concept
- The affected endpoint or file

We aim to acknowledge reports within 5 business days. Please give us a reasonable
chance to fix the problem before disclosing it publicly.

## Scope

In scope: the FastAPI AI service in this repository, including PDF/OCR parsing,
the graph and chat endpoints, and the sandboxed answer-verification code
(`answer_sandbox.py`). Sandbox escapes are treated as high severity.

## Deployment hardening

- Set `AI_SERVICE_TOKEN` here and on the Express server so only the Express server
  can call this service. When it is set, `/docs`, `/redoc` and `/openapi.json` are disabled.
- Never commit `.env` files, API keys, or Google service-account files (`keys/`).
  If a secret is committed by accident, rotate it immediately; deleting it in a later
  commit does not remove it from git history.
