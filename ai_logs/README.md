# AI logs

The full log of the session with the AI coding assistant (Claude Code) used to build this project.

| file | what |
|---|---|
| `<session>.md` | readable transcript: my messages, the assistant's replies and its tool calls; tool outputs shortened |
| `<session>.jsonl` | the conversation records as logged (user, assistant, system), one JSON object per line |

The session ran out of context once. The summary the assistant wrote at that point is in the log, as
the first user turn after the gap.

Exported with `python scripts/export_ai_logs.py`, which differs from the raw log in three ways:
- **Left out:** the tool's internal records (raw API requests, file-history snapshots, queue state).
  They are not part of the conversation.
- **Images:** embedded images (rendered drawing pages, check sheets, diagram previews) are replaced by
  a placeholder that gives their type and size. The images themselves can be regenerated from `data/`.
- **Redacted:** e-mail addresses other than the repo author's (`[email]`), private-network IP
  addresses (`[internal-ip]`) and my employer's name (`[company]`). Nothing else was changed.
