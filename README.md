<p align="center">
  <a href="https://spradley.io">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
      <img src="assets/logo.svg" width="280" alt="Spradley">
    </picture>
  </a>
</p>

<h1 align="center">Spradley Research Skill</h1>

<p align="center">
  Build a research interview without leaving Claude: describe what you want to learn,
  get the interview, and test it on simulated people before anyone real sees it.
  <br>
  <a href="https://spradley.io">spradley.io</a> ·
  <a href="skills/spradley-research/SKILL.md">Read the skill</a> ·
  <a href="https://github.com/Spradley-io/spradley-research/releases/latest/download/spradley-research-skill.zip">Download</a>
</p>

---

## About Spradley

Companies have more data than ever, and still cannot ask their organisation why. Why is
nobody using our AI tools? Why is night shift turnover so high? Why is the reorganisation
not landing?

[Spradley](https://spradley.io) asks. An AI interviewer interviews every employee, in
whatever channel reaches them. The Spradley engine turns the interviews into findings, and
the findings become deliverables for leadership, each with an action.

## What this skill does

This [Claude skill](https://docs.claude.com/en/docs/agents-and-tools/agent-skills) takes a
study from a rough idea to a tested interview. Claude asks for whatever is missing,
Spradley writes the interview, and simulated people take it so Claude can tell you what to
fix. Things you can say:

- *"Just got off a call with Acme. Nobody uses Copilot anymore and the COO wants to know why. Make an interview."*
- *"Interview night shift nurses about why people leave. Ten minutes, in Danish."*
- *"Test the Acme interview on three people and tell me what is wrong with it."*
- *"Make the Acme one shorter, but keep the part about what would bring people back."*
- *"Here are my notes from the meeting. What should we be asking?"*

The skill is a single [SKILL.md](skills/spradley-research/SKILL.md), with the workflows,
guardrails and worked examples inside.

## Install

Two pieces: the skill, and the connection to Spradley. If the connection is missing, the
skill walks you through it. You need a Spradley team account to sign in.

**Claude and Claude Desktop:**

1. Go to **Customize → Connectors**, add a custom connector, paste
   `https://lab.spradley.io/api/mcp/research` and sign in.
2. [Download the skill](https://github.com/Spradley-io/spradley-research/releases/latest/download/spradley-research-skill.zip),
   then go to **Customize → Skills → + → Create skill → Upload a skill**.

**Claude Code:** one install gives you both.

```bash
claude plugin marketplace add Spradley-io/spradley-research
claude plugin install spradley-research@spradley
```

Then run `/mcp` in a session and sign in to `spradley-studies`.

## Guardrails baked into the skill

- **Claude cannot send anything.** It builds and tests. A person sends the study from the
  Spradley dashboard.
- **You always see the interview word for word** before you sign off, never a summary.
- **Simulated people are never findings.** They show whether the interview works, not what
  real people think.
- **Only the Spradley team can use it.** Anyone can read this page, but the tools check
  your account on every call.
