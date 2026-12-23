# Quality gate checks

Checks that take a whole machine or a long time, for the moments when quality is judged as a whole, such as before a
release. They are not part of `just check` and never run on a pull request or a push. Start them on GitHub with
`gh workflow run quality-gate.yml --ref <branch>`, or run one here.

| Check | Command | What it shows |
|---|---|---|
| [Load](load/README.md) | `just gate-load` | Many calls at once and broken connections end the same way in all five clients, and leave nothing open |
