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

That is it. Open a chat and say *"open my Spradley studies"*. The app opens beside the chat.
To keep it one click away, open [Artifacts](https://claude.ai/artifacts) and pin **Spradley studies**.

**On a Claude Team plan?** An owner adds the link once in
[organization connectors](https://claude.ai/admin-settings/connectors). After that, everyone
only does step 3.

<details>
<summary>ChatGPT</summary>

1. Open **[Plugins](https://chatgpt.com/plugins)**, then **+ → Add custom MCP server**.
2. Name it Spradley, paste `https://lab.spradley.io/api/mcp/research`, choose **OAuth**, and press **Create as a plugin**.
3. Sign in with your Spradley account. In a new chat, type **@Spradley**.

</details>

<details>
<summary>Microsoft 365 Copilot (your Microsoft admin does this once)</summary>

Copilot takes no link, so one person makes the agent and everyone else just opens it.

1. In VS Code, install [Microsoft 365 Agents Toolkit](https://aka.ms/M365AgentsToolkit) and sign in to Microsoft 365.
2. **Create a New Agent/App → Declarative Agent → Add an Action → Start with an MCP Server**.
3. Paste `https://lab.spradley.io/api/mcp/research`, choose **OAuth (with dynamic registration)**, and name it Spradley.
4. Under **Lifecycle**, press **Provision**. Try it in [Copilot](https://m365.cloud.microsoft/chat), under Agents.
5. Press **Publish**, then approve it in the Microsoft 365 admin center for the whole team.

</details>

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
- **You always see the interview word for word** before you sign off, in the app or in the chat.
- **Simulated people are never findings.** They show whether the interview works, not what
  real people think.
- **Only the Spradley team can use it.** Anyone can read this page, but the tools check
  your account on every call.
