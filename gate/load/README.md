# Load check

One client program per language sends the same concurrent calls to a loopback Chat Completions server over TLS.
`run.py` builds the clients, runs them, and compares the outcome of each call with the server's request counters. The
check needs no external network access and no API key.

For each scenario, every client creates one provider with `NoRetry` and the test CA of `tck/tls` as its trust anchor.
It sends the first call alone, then all remaining calls concurrently (sequentially in `sequential`), and prints the
number of calls per outcome. The outcome of a failed call is its error kind.

The first call establishes a pooled connection. Without one, some HTTP clients open a connection per call and never
reach the server's concurrent-stream limit. The client keeps its providers open until `run.py` has read the server's
counters, so a request that is still open at that point is one the client failed to release.

| Scenario | Server behaviour | Expected outcome of every call |
|---|---|---|
| `unary` | responds to the first call, then holds the others until all of them are open | `ok`, with all calls but the first open concurrently |
| `stream` | as `unary`, then sends several chunks and ends the stream | `ok`, with all calls but the first open concurrently |
| `close` | keeps the stream open; the client closes it after the first chunk | `closed` |
| `cancel` | keeps the stream open; the client cancels the call after the first chunk | `cancelled` |
| `cut` | drops the connection after the first chunk | `http` |
| `refused` | drops the connection before the response headers | `http` |
| `sequential` | responds and closes the connection after each call; the client sends one call at a time | `ok` |

In every scenario the server must receive each call exactly once and have no open request at the end. The check runs all
scenarios twice: against a server that offers HTTP/2 with a concurrent-stream limit below the number of calls, and
against an HTTP/1.1-only server.
