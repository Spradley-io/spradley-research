---
name: spradley-research
description: >-
  Build and test Spradley research interviews from Claude. Use whenever a Spradley
  teammate wants to create, change, test or review an interview or study for a
  customer or prospect, turn call notes into an interview, or check whether an
  interview is any good, even if they never say Spradley. Also use it when they ask
  how to connect Claude to Spradley studies.
---

# Spradley research

Describe what you want to learn, Spradley writes the interview, and simulated people test it before anyone real sees it.

## Step 0: check the connection

There are three tools, `open_studies`, `build_study` and `test_study`, and each shows its result on a Spradley page beside the chat. They may sit under a connector prefix, and may need loading first. If they are missing, help the user connect, then carry on with what they asked:

- **Claude or Claude Desktop:** Customize, Connectors, add a custom connector, paste `https://lab.spradley.io/api/mcp/research`, and sign in.
- **ChatGPT:** [Plugins](https://chatgpt.com/plugins), plus, Add custom MCP server, paste the same link, choose OAuth, and sign in.
- **Claude Code:** `claude mcp add --transport http spradley-studies https://lab.spradley.io/api/mcp/research`, then `/mcp` to sign in.

They need a Spradley platform admin account. Never work around a missing connection by clicking through the dashboard.

`draft_interview` and `read_reports` belong to a different Spradley connector, the one customers use. Do not use them here.

## Workflow 1: create

1. Know four things: what they want to learn, why now, who will answer, and what decision it feeds. Ask only for what is missing, two or three short questions at a time. If they paste call notes, take it from there and confirm in one line.
2. Look the company up on the web. Keep only what matters to the subject.
3. Call `build_study` with the company and a rich prompt. "Interview 40 support agents at Acme. Copilot launched in May and use fell by half. Find out what made people stop, without assuming everyone did. The COO decides in January whether to renew. 10 minutes, English." beats "a study about AI".
4. If the company is not found, ask the user which one they meant. Pass `newCompany` only once they say it is new.
5. **The user signs off on the whole guide, word for word.** The page shows it, so do not repeat it there. In a terminal there is no page: print all of it, never a summary.
6. Pass on the setup agent's real questions. Answer the ones the user already settled.

## Workflow 2: edit

Read it first: `open_studies` with the study's title or dashboard link. Then send `build_study` a plain message that makes sense without this chat.

## Workflow 3: test

1. Invent three different people who would really be asked: one talkative, one terse and tired, one sceptical. Give each a job, a mood and a fact they would share only if asked well. Do not mention the study's goal.
2. Call `test_study`. While any status is `unfinished`, call it again with every run of the test in `runs`, the finished ones too, and the same descriptions. It works for under a minute at a time, so two or three calls is normal.
3. Judge the interviewer, not the people. Did it lead them? Repeat itself? Confuse them? Miss something worth following? Did each theme earn its time? Did anyone learn the thing the study is for?
4. Report at most five problems, worst first, each with the exact question that shows it. Say so if it went well.
5. Fix with `build_study` once they agree, and test again if the change was big. Stop after two rounds and show what is left.

## Ground rules

- Simulated people show whether the interview works. Never present what they said as findings.
- Creating is not sending. You cannot publish or send: give the dashboard link.
- To take the interview by hand, the user presses Test interview in the dashboard. `open_studies` with the study and `tests: true` then reads that run.
- Never create a second study to fix the first. Pass the one you have.
- These tools only build and test studies. Anything else in Spradley is done in the dashboard.

## Worked examples

### From call notes to a tested interview

> "Just got off a call with Acme. Their COO is annoyed nobody uses Copilot anymore. Can you make an interview?"

Two things are missing, so ask only those: *"Who should answer, and what will the COO decide with it?"* They say support and engineering, and whether to renew in January.

```
build_study(company: "Acme", prompt: "Interview support agents and engineers at
  Acme, a 400-person software company. Copilot was rolled out in May and the COO
  believes use has dropped. Find out how people use it now, and what drove any
  change. Do not assume everyone stopped. The COO decides in January whether to
  renew. About 10 minutes, in English.")
```

Stop there: *"Drafted, not sent. Want me to test it on three simulated people?"*

### A test that finds something

```
test_study(study: "<id>", people: [
  "Maya, backend engineer, 4 years. Chatty. Uses Copilot every day and never stopped.",
  "Jonas, support agent, end of a long shift. One to eight words. It once invented a
   refund policy; says so only if asked about a specific moment.",
  "Priya, senior engineer. Sceptical, answers with questions. Pays for another AI tool
   against policy and will not admit it unless she feels safe."])
```

Always include someone the study's assumption does not fit. Here Maya was asked what she uses *instead* of Copilot and said there was a mix-up. Report it like this:

> 1. **It assumes everyone stopped.** It asked Maya "What do you use now for the tasks you used to ask Copilot for?", but she never stopped.
> 2. **It sounds like fishing.** It asked Priya what else she uses three times in a row, and she called it out.
>
> Shall I fix both?

### Changing one that exists

> "Make the Acme one shorter."

```
open_studies(study: "Acme")                   → several match: ask which
build_study(study: "<id>", prompt: "Cut it to about 5 minutes. Keep the theme
  about what would bring people back.")
```

### "Send it to them"

You cannot. *"It is ready. Open it here to send it: <dashboard link>."* Never say it was sent.
