# Quality gate checks

Resource-intensive and long-running checks for a full quality assessment, such as before a release. They are not part of
`just check` and never run on a pull request or a push. Run them on GitHub with
`gh workflow run quality-gate.yml --ref <branch>`, or run a single check locally.

| Check | Command | What it verifies |
|---|---|---|
| [Client comparison](compare/README.md) | `just gate-compare` | Thousands of generated requests and responses are handled the same way by all five clients |
| [Load](load/README.md) | `just gate-load` | Concurrent calls and dropped connections produce the same outcomes in all five clients, with no leaked requests |
