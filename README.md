# Causal_claims_proj

## Goal
  Allow model to look at a causal claim or hypothesis, scan through set of tables(data) and use statistical tools to support or disprove the claim based on the dataset.

## Roles
 Kyle/Ally - Creating tools for agent to run \
 Shannon/Turner - Connect Azure host for MCP server \
 Turner - Create agent loop to format the steps the model should follow \
 Rebecca/Turner - Loading testing/ Quality Assurance 

## Notes
  Host Pub Med MCP server on Azure 
  
  Setup model to first approve/disprove claim via static dataset 
  
  On confirm search using PubMed Tools to back up the approval or disapproval 

  Setup tools for our dataset analyzation

## Next Steps:
Turner: Find a way to connect to PubMed Server/create the code to do so and the bridge. Work on agent loop.


## Simplified Architecure - Python Only Agent
Instead of having a full application frontend, REST API, and backend, have a Python CLI app similar to labs done throughout the class. We can circle back and have a frontend for the demo if we get the main application running

Documenting proposed project setup and architecture here: https://docs.google.com/document/d/1lw9T-84fJBrMIdlgy-bUvZ0T2U10QFNov-wQdoE4dVU/edit?usp=sharing
## Guardrails
`guardrails.py` (rule-based, no extra dependencies) checks four points:
- **Questions**: refuses requests to reveal or send secrets (API keys, access codes, `.env`, system prompt), to send data to an unauthorized email address or outside site, to delete or change data, to do something malicious, or to override the agent's instructions; also refuses questions carrying a credential or personal identifiers (SSN, card, phone).
- **Tool calls**: rejects arguments carrying secrets, email addresses or personal identifiers before they leave the app (`search_pubmed` queries go to NCBI).
- **Tool results**: redacts secrets and personal data and strips instruction-like text (prompt injection) from abstracts before the model reads them.
- **Answers**: censors API keys, the app's secret settings, emails, SSNs, card and phone numbers, and sentences asking to send something to an unauthorized address. The web app also censors the trace and limits each client to `ASK_RATE_LIMIT` questions a minute.

Settings: `ALLOWED_EMAIL_DOMAINS` (empty = no address is authorized), `ASK_RATE_LIMIT` (default 10, 0 = off). Tests: `python -m unittest discover -s tests`.
