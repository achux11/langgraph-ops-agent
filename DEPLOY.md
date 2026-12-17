# Deploying the agent API

## 1. Run locally with Docker
```bash
docker build -t ops-agent .
docker run -p 8000:8000 -v agent_data:/data ops-agent
```
Open http://localhost:8000/docs to try every endpoint. The `-v agent_data:/data` volume keeps the SQLite
checkpoints, so a request paused for review survives a container restart.

## 2. Deploy to Azure Container Apps (free tier covers a demo)
```bash
az login
az group create -n ops-agent-rg -l eastus
az containerapp up -n ops-agent -g ops-agent-rg --source . --ingress external --target-port 8000
```
`az containerapp up` builds the image in Azure Container Registry and deploys it, then prints the public URL.
Check it with `curl https://<your-url>/health`.

Then record in the README: the public URL, the date you deployed, and `/metrics` after a few test requests.

## 3. What a production version would add
| Need | Approach |
|---|---|
| Auth on the API | Azure Entra ID (easy auth) or an API key in a header |
| Durable state across replicas | Postgres checkpointer instead of SQLite |
| Monitoring | export `/metrics` to Azure Monitor / Application Insights; alert on escalation-rate or latency spikes |
| Real model | `--build-arg REQS=requirements.txt`, `FAKE_LLM=0`, a GPU-enabled workload profile, or a hosted model API |
| Secrets | Azure Key Vault, never in the image |
