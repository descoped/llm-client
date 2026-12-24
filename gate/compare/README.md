# Client comparison

One client program per language makes the same generated calls, and `run.py` compares what the five clients did. It
finds inputs that the shared test suite does not cover and that one language handles differently. It needs no external
network access and no API key.

`cases.py` generates the cases from the wire scenarios of the shared test suite (`tck/wire`) that use one exchange and
no client option or timing:

- **Every scenario unchanged**
- **Every field changed in four ways:** each field of a request and of a response, for every provider kind and
  operation, is removed, set to `null`, emptied (`""`, `0`, `[]`) and replaced with a value of another type
- **Other response heads:** a list of status codes on every provider kind, delays in `Retry-After` and `Retry-After-Ms`, and
  content types on every operation
- **Random changes:** up to three fields removed, repeated, added or replaced; stream events lost, repeated, swapped or
  cut short; other status codes and headers. A replaced field gets a value from another scenario, a value close to its
  own, or a value of another type

Each client runs every case with `NoRetry` against its own loopback server (`server.py`), which returns the response of
the case and records the request. For each case, the clients must agree on:

- The request: method, path, query, headers and body
- The result, or the error with all its fields
- Every chunk of a stream
- Every event the observer received

A crash is always reported. These differences are not:

| Not compared | Reason |
|---|---|
| The message of an error that is not the provider's, such as `parse` and `configuration` | It contains the wording of each language and its JSON parser |
| How a number is written, such as `1` and `1.0`, and `+` or `%20` for a space in a query | The value is the same |
| Durations and call ids in events, and generated tool call ids | They differ between two runs of the same client |
| Headers that the HTTP client of each language adds, such as `User-Agent` | They are not part of the library's request |

The seed decides the random changes and the scenario in which a field is changed. Every run uses a new seed and prints
it. The same seed generates the same cases as long as `tck/wire` does not change:

```console
$ just gate-compare --seed 7                    # repeat a run
$ just gate-compare --seed 7 --case case-1873   # show one case: request, response, and what each client did
```

A difference is a defect in at least one language, or a gap in the specification. Fix it in the usual order, starting
with a new case in the shared test suite.
