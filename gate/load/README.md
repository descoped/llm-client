# Load check

One client program per language makes the same calls to a Chat Completions server on loopback, many at once, over TLS.
`run.py` builds them, runs them, and compares what each call ended as with what the server counted. Nothing leaves the
machine and no key is needed.

Every client does the same for each scenario: it builds one provider with `NoRetry` and the test authority of `tck/tls`,
makes the first call alone and then all others at once (except in `sequential`), and prints how many ended in each way.
The first call leaves a connection behind: without one, some HTTP clients open a connection per call and never meet a
server's limit of streams. A failed call ends as its error kind. The client keeps its providers until `run.py` has read the server's counts, so a request that is still open
then is one the client did not let go of.

| Scenario | What the server does | How every call must end |
|---|---|---|
| `unary` | answers the first call, then holds the others until all of them are open | `ok`, all but the first open at once |
| `stream` | the same, then sends some chunks and ends the stream | `ok`, all but the first open at once |
| `close` | keeps the stream open; the client closes it after the first chunk | `closed` |
| `cancel` | keeps the stream open; the client cancels the call after the first chunk | `cancelled` |
| `cut` | drops the connection after the first chunk | `http` |
| `refused` | drops the connection before the head of the answer | `http` |
| `sequential` | answers and closes the connection each time; the client calls one after the other | `ok` |

In every scenario the server must receive each call exactly once and have no request open at the end. All of it runs
twice: against a server that offers HTTP/2 with fewer streams per connection than there are calls, and against one that
speaks HTTP/1.1 only.
