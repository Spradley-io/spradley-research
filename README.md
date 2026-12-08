# Spradley research for Claude

Tell Claude what you want to learn. It asks what is missing, Spradley writes the interview, and simulated people test it before anyone real sees it.

This is for the Spradley team. Anyone can read it, but using it takes a Spradley platform admin account.

## Install

### Claude Code

```
claude plugin marketplace add Spradley-io/spradley-research
claude plugin install spradley-research@spradley
```

Then type `/mcp` in Claude Code, pick `spradley-studies` and sign in.

### Claude and Claude Desktop

1. **Connect:** Customize, Connectors, add a custom connector, and paste `https://lab.spradley.io/api/mcp/research`. Sign in with your Spradley account.
2. **Add the skill:** download [`spradley-research-skill.zip`](https://github.com/Spradley-io/spradley-research/releases/latest/download/spradley-research-skill.zip), then Customize, Skills, +, Create skill, Upload a skill.

## Try it

> Make an interview for Acme about how people use Copilot.

> Test the Acme interview on three people and tell me what is wrong with it.

> Make the Acme one shorter.

Claude can build and test an interview. It cannot send one: a person does that in the dashboard.

## What is inside

| File | What it is |
|---|---|
| `skills/spradley-research/SKILL.md` | How Claude asks, builds, tests and reports |
| `.mcp.json` | The connection to Spradley |
| `.claude-plugin/` | What Claude Code needs to install it |
