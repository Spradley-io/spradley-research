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
  <a href="#install">Install</a> ·
  <a href="skills/spradley-research/SKILL.md">Read the skill</a>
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

Paste one link. Nothing to download.

1. Open **[Claude connectors](https://claude.ai/customize/connectors)**, then **+ Add → Add custom connector**.
2. Paste this link, then **Continue → Add**:

   ```
   https://lab.spradley.io/api/mcp/research
   ```

3. Press **Connect** and sign in with your Spradley account.

That is it. Open a chat and say *"make an interview for Acme"*.

**On a Claude Team plan?** An owner adds the link once in
[organization connectors](https://claude.ai/admin-settings/connectors). After that, everyone
only does step 3.

<details>
<summary>Claude Code</summary>

```bash
claude plugin marketplace add Spradley-io/spradley-research
claude plugin install spradley-research@spradley
```

Then run `/mcp` in a session and sign in to `spradley-studies`.

</details>

## Guardrails baked into the skill

- **Claude cannot send anything.** It builds and tests. A person sends the study from the
  Spradley dashboard.
- **You always see the interview word for word** before you sign off, never a summary.
- **Simulated people are never findings.** They show whether the interview works, not what
  real people think.
- **Only the Spradley team can use it.** Anyone can read this page, but the tools check
  your account on every call.
