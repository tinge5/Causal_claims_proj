# CausalityAI Lite

Tests a causal health claim, such as "Does vigorous exercise lower the risk of diabetes?", against real data and published research. The agent picks the dataset that fits the claim, measures the link before and after adjusting for confounders, checks it with propensity-score weighting, and reads PubMed abstracts. It ends with a verdict: supported, not supported, or insufficient evidence. Every answer says whether the evidence is causal or only an association, and the page shows each tool call the agent made.

## Try it
Cloud copy: https://causal-agent.politebush-f2472e34.northcentralus.azurecontainerapps.io

Ask one question a minute: the main model runs on Gemini's free tier.

## Datasets
| Dataset | Rows | Design | Main columns |
|---|---|---|---|
| `nhanes_2017_2018` | 5,569 US adults aged 20+ (CDC NHANES 2017–2018) | Cross-sectional survey | bmi, systolic_bp, diabetes, vigorous_activity, smoking, age, sex, education, income |
| `birthweight` | 4,390 births: 878 mothers with 5 babies each | Longitudinal, repeated measures | Weight, Age, Order |
| `guineapig` | 15 guinea pigs weighed over 7 weeks | Longitudinal, 3 vitamin D doses | Week_1 to Week_7, Therapy |

Each dataset has a `.json` file next to it in `mcp_servers/data/` with its description, column meanings and caveats. The agent reports those caveats in its answer. The statistics tools refuse tests on fewer than 30 complete rows, so the agent says the guinea pig data is too small to test instead of making up a result. To add a dataset, put `<name>.csv` and `<name>.json` in `mcp_servers/data/` and rebuild the tool server image.

## Architecture
Three containers, run as three apps on Azure Container Apps:
- **Agent** (`main.py`, `agent.py`, `mcp_client.py`, port 8080): the web page, the agent loop, and the answer checks. Main model: Gemini 3.5 Flash-Lite.
- **Statistics MCP server** (`mcp_servers/statistics_server.py`, port 8001), with 8 tools: `list_datasets`, `describe_dataset`, `correlation`, `compare_groups`, `regression`, `assignment_ratio`, `categorical_balance`, `propensity_score`.
- **PubMed MCP server** (`mcp_servers/pubmed_server.py`, port 8002), with 2 tools: `search_pubmed` and `get_abstracts` (calls NCBI E-utilities).

The same three containers also run on a laptop with Docker Compose (`compose.yaml`) as the backup if the cloud is down. The laptop copy can also switch to a local backup model, Qwen3 8B through Ollama, if Gemini is unavailable.

## Run locally
See `week12_student_package/deploy/RUN.md`. In short: copy `.env.example` to `.env`, fill in your Gemini key, run `docker compose up --build --wait`, and open http://localhost:8080. From the command line: `python server.py "Does smoking raise blood pressure?"`.

## Results
- Our 10 test questions: Gemini passed 10 of 10 (Dec 8), and the Qwen3 8B backup passed 6 of 10 (Dec 3). The questions, pass rules and full answers are in `eval/`.
- Time: median 46 s per question on the laptop, and about 7 model calls for a full analysis.
- Cost: about $17 per 1,000 questions at Gemini's paid prices, measured from our token logs; $0 on our free tiers.

## Team
- **Shannon Kariuki** (cost and cloud lead): cloud deployment and cost
- **Kyle Nguyen** (model lead): statistics and treatment-group tools, guardrails, model tests
- **Turner Inge** (agent integration lead): agent loop and wiring
- **Rebecca Jackson** (reliability lead): runbook, no-papers verdict check, tool-failure handling
- **Ally Atkins** (demo and integration lead): MCP servers, web app and trace, backup model, 503 retry

## Guardrails
`guardrails.py` (rule-based, no extra dependencies) checks four points:
- **Questions**: refuses requests to reveal or send secrets (API keys, access codes, `.env`, system prompt), to send data to an unauthorized email address or outside site, to delete or change data, to do something malicious, or to override the agent's instructions; also refuses questions carrying a credential or personal identifiers (SSN, card, phone).
- **Tool calls**: rejects arguments carrying secrets, email addresses or personal identifiers before they leave the app (`search_pubmed` queries go to NCBI).
- **Tool results**: redacts secrets and personal data and strips instruction-like text (prompt injection) from abstracts before the model reads them.
- **Answers**: censors API keys, the app's secret settings, emails, SSNs, card and phone numbers, and sentences asking to send something to an unauthorized address. The web app also censors the trace and limits each client to `ASK_RATE_LIMIT` questions a minute.

Settings: `ALLOWED_EMAIL_DOMAINS` (empty = no address is authorized), `ASK_RATE_LIMIT` (default 10, 0 = off). Tests: `python -m unittest discover -s tests`.
## Redeploy the cloud copy after a code change

The cloud copy runs on Azure Container Apps (resource group `causal-claims-rg`, North Central US). It has three apps built from two images:

| You changed | Rebuild | Update these apps |
|---|---|---|
| `main.py`, `agent.py`, `server.py`, `mcp_client.py`, `config.py`, `requirements.txt` or the root `Dockerfile` | `causal-agent` image (repo root) | `causal-agent` |
| Anything in `mcp_servers/` (tools, dataset, its `requirements.txt` or `Dockerfile`) | `causal-mcp` image (`./mcp_servers`) | `stats-mcp` and `pubmed-mcp` |
| A setting only (Gemini model or key) | Nothing | See "Change a setting" below |
| Docs only (README, RUN.md, REPORT.md) | Nothing | Nothing |

Only one person deploys at a time: post in the group chat when you start and when you finish. No deploys on demo day (Dec 10) unless the cloud copy is broken.

### Before your first deploy
- Docker Desktop running, and the Azure CLI (`brew install azure-cli` on a Mac, `winget install Microsoft.AzureCLI` on Windows).
- Access to `causal-claims-rg`: ask the cloud owner (Ally) to add you as Contributor. Without it the commands below fail with `AuthorizationFailed`; ask the cloud owner to deploy instead.
- Sign in, select the subscription that holds `causal-claims-rg`, and add the Container Apps commands:
  ```bash
  az login
  ```
  ```bash
  az account list -o table
  ```
  ```bash
  az account set --subscription "SUBSCRIPTION_NAME_FROM_THE_LIST"
  ```
  ```bash
  az extension add --name containerapp --upgrade
  ```
- The commands below are for a Mac or Linux terminal. On Windows, use WSL or Git Bash.

### 1. Test the change on your laptop
Merge the change into `main` first. The cloud copy is built from what is committed, so `git status --short` should print nothing:
```bash
git switch main && git pull && git status --short
```
Start the laptop copy (it needs your `.env`; see `week12_student_package/deploy/RUN.md`):
```bash
docker compose up --build --wait && curl -s localhost:8080/health
```
Both tool servers should show `"up"`. Open http://localhost:8080, ask "Does obesity cause type 2 diabetes?", and check the answer and "Tools the agent called". Then stop it:
```bash
docker compose down
```

### 2. Set the names (in every new terminal)
```bash
RG=causal-claims-rg; ACR=causalclaims1201aa; TAG=$(git rev-parse --short HEAD); az acr login --name $ACR
```
It prints `Login Succeeded`. `TAG` is the commit's short ID, so every deploy gets its own image version and we can see which commit is live.

### 3. Build and deploy
`--platform linux/amd64` builds for Azure's Intel servers, even on an Apple-chip Mac. The build and upload take a few minutes.

If you changed the agent:
```bash
docker buildx build --platform linux/amd64 -t $ACR.azurecr.io/causal-agent:$TAG --push . && az containerapp update --name causal-agent --resource-group $RG --image $ACR.azurecr.io/causal-agent:$TAG
```
If you changed the tool servers (one image, both apps):
```bash
docker buildx build --platform linux/amd64 -t $ACR.azurecr.io/causal-mcp:$TAG --push ./mcp_servers && for app in stats-mcp pubmed-mcp; do az containerapp update --name $app --resource-group $RG --image $ACR.azurecr.io/causal-mcp:$TAG; done
```
The settings and the Gemini key stay as they were: an image update doesn't touch them.

### 4. Check that it's live
The apps you updated should show the new `TAG`:
```bash
for app in causal-agent stats-mcp pubmed-mcp; do echo "$app  $(az containerapp show --name $app --resource-group $RG --query 'properties.template.containers[0].image' -o tsv)"; done
```
Then check the agent's health:
```bash
AGENT=$(az containerapp show --name causal-agent --resource-group $RG --query properties.configuration.ingress.fqdn -o tsv); curl -s https://$AGENT/health; echo; echo https://$AGENT
```
It should show `"status":"ok"` and both servers `"up"`. The first request after an update can take about 30 s while a copy starts, so rerun it if a server shows `DOWN`. Finally, open the printed address on your phone and ask the obesity question.

### If the new version is broken: roll back
The old images are still in the registry, so going back needs no rebuild. List the agent's versions, newest first:
```bash
az acr repository show-tags --name $ACR --repository causal-agent --orderby time_desc -o tsv
```
Switch back to the one before yours:
```bash
az containerapp update --name causal-agent --resource-group $RG --image $ACR.azurecr.io/causal-agent:PREVIOUS_TAG
```
For the tool servers, use `--repository causal-mcp` and update both `stats-mcp` and `pubmed-mcp`.

### Change a setting (no rebuild)
- Gemini model:
  ```bash
  az containerapp update --name causal-agent --resource-group $RG --set-env-vars GEMINI_MODEL=gemini-3.5-flash-lite
  ```
- New Gemini key: put it in your `.env` first. This copies it into the Azure secret without showing it on screen, then restarts the agent so it uses the new key:
  ```bash
  az containerapp secret set --name causal-agent --resource-group $RG --secrets gemini-key="$(grep '^GEMINI_API_KEY=' .env | cut -d= -f2-)" && az containerapp revision restart --name causal-agent --resource-group $RG --revision $(az containerapp show --name causal-agent --resource-group $RG --query properties.latestRevisionName -o tsv)
  ```

Never paste a key into a command, this README or a commit.
