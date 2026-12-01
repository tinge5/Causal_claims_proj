# Runbook: three things that will break

Write each entry so that a teammate who has never seen the system can act at 2 a.m. Pick failures that are real for YOUR system
(a tool times out, the model server runs out of memory, the API rate-limits you, a cold start, a bad prompt release...).

The first two entries are required. Failure 1 is "the cloud agent or an MCP server is unreachable" (recovery: the laptop containers). Failure 2 is "the model API is down or rate-limited" (the laptop containers use the same API, so they do not help; say what does). Failure 3 is your choice.

## Failure 1: <fill: the cloud agent or an MCP server is unreachable>
Detect: <fill: the metric, log line or alert that tells you>
Act: <fill: the first thing to do>
Roll back: <fill: how to return to the last good version, and how long it takes>

## Failure 2: <fill: the model API is down or rate-limited>
Detect: <fill>
Act: <fill>
Roll back: <fill>

## Failure 3: <fill: name it>
Detect: <fill>
Act: <fill>
Roll back: <fill>
