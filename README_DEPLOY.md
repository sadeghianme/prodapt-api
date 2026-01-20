# Deployment Guide: FastAPI Backend to Fly.io

This guide outlines the steps to deploy the FastAPI backend on **Fly.io** with persistent storage for **Chroma DB** embeddings using Fly Volumes.

---

## Prerequisites

* **Fly CLI** installed (`flyctl`)
* Logged in: `flyctl auth login`
* Docker installed (optional, for local testing)

---

## 1. Initial Setup (One-time)

### Create the Fly App

```bash
flyctl apps create semantic-ecom-api

```

### Choose Your Region

Check for the closest region (e.g., Tokyo is `nrt`):

```bash
flyctl regions list | grep -i tokyo

```

### Create a Volume for Chroma

Chroma persistence requires a persistent volume so data isn't lost during redeploys.

```bash
flyctl volumes create chroma_data --size 10 --region nrt

```

> **Note:** Volumes are pinned to a specific hardware host. For this demo, a single volume is sufficient.

---

## 2. Configuration (`fly.toml`)

Ensure you have a `fly.toml` file in your repository root with the following configuration:

```toml
app = "semantic-ecom-api"
primary_region = "nrt"

[build]
  dockerfile = "Dockerfile"

[env]
  CHROMA_PATH = "/app/data/chroma"
  COLLECTION_NAME = "products"

[http_service]
  internal_port = 8000
  force_https = true
  auto_stop_machines = "stop"
  auto_start_machines = true
  min_machines_running = 1
```

---

## 3. Environment Secrets

Set your API keys as Fly secrets. These are encrypted and injected into your container environment.

```bash
# Required for OpenAI embeddings/LLM
flyctl secrets set OPENAI_API_KEY="sk-..."

# (Optional) If your app uses a specific key for Chroma
flyctl secrets set CHROMA_OPENAI_API_KEY="sk-..."

```

---

## 4. Deployment

Deploy the application using the remote builder:

```bash
flyctl deploy --remote-only

```

---

## 5. Verification & Health Check

Monitor the status and logs to ensure the service is running correctly:

* **Check Status:** `flyctl status`
* **Check Logs:** `flyctl logs`
* **Ping Health Endpoint:**
```bash
curl -i https://semantic-ecom-api.fly.dev/health

```



---

## 6. Data Ingestion (One-time)

Because the volume starts empty, you must run the ingestion script inside the Fly machine.

### Option: Ingest via SSH

SSH into the running machine and execute the ingestion command:

```bash
flyctl ssh console -C "python -m app.ingest.ingest data/meta_Amazon_Fashion.jsonl --limit 2000"

```

### Verify Ingestion

Test the recommendation engine with a sample query:

```bash
curl -s -X POST https://semantic-ecom-api.fly.dev/recommend \
  -H "Content-Type: application/json" \
  -d '{"query":"outfit for beach summer","k":5,"use_llm":false}' | python -m json.tool

```

---

## 7. Ongoing Maintenance

### Redeploying

For future updates, run:

```bash
flyctl deploy --remote-only

```
 
Chroma index will persist because it is stored in the `/data/chroma` volume.
