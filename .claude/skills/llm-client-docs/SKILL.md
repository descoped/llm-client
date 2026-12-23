---
name: llm-client-docs
description: >-
  How to write and revise the llm-client documentation in docs/ (docs/guide for developers who use the library,
  docs/developer for people who work on it) so that it is correct, readable and short: written for a developer and for
  an AI assistant that has to write working code from the page alone. Covers what a page contains and what it leaves
  out, the voice (what llm-client does, why it does it, how, with no problem-and-solution framing), SVG diagrams for
  architecture and design and Mermaid for flows and sequences, concept pages versus per-language pages, how every
  statement is checked against the code, how examples are run, and the order of work. Use this whenever a task
  creates, rewrites, reviews, shortens or fact-checks any file under docs/, a diagram, the documentation table in the
  root README.md, llms.txt content, a glossary entry or a code example shown to readers, or asks "document this",
  "write the docs for X", "is the documentation correct", "add a page about Y", "draw the architecture", even when the
  word documentation is not used.
---

# Writing the llm-client documentation

`docs/` is plain GitHub Markdown. The same files are read on GitHub and on the site (`llm-client-site` is the skill
for the site), so a page never depends on the site: links are relative paths, headings get GitHub's ids, figures are
SVG or Mermaid.

The standard in one line: **a human can read a page once and know what to do, and nothing on it is there twice or
there for completeness only.** Documentation that says everything says nothing. A page is finished when nothing more
can be removed without the reader missing it.

## Who reads it

- **A developer** who adds llm-client to a project, or changes it. They know HTTP, JSON and their language. They do
  not know this library's words until a page explains them.
- **An AI assistant** pointed at a page to write code. It reads literally and copies examples, so a page gives exact
  identifiers, the fields a call takes, the closed values (error kinds, finish reasons, chunk kinds) listed in full,
  and an example that runs.

Both are served by the same things: precise names, one complete example, a stated list instead of "and so on". Neither
is served by more words.

## What the documentation says

**What it does, why it is built that way, how to use it**, in that order, where a page has room for all three. The why
is a fact about the design with its reason ("a request that names a capability the model lacks is refused before any
network call, so a bad call costs nothing"), from the spec and the invariants in `.claude/CLAUDE.md`. It is not a
pitch. Do not frame anything as a problem and its solution ("The challenge", "Our approach", "Before and after");
state the behaviour, its limits and the reason in one breath.

## Say it once

Duplication is the main fault to avoid. It makes pages longer and lets them disagree.

- **One home per topic**: the page of the reader it belongs to. Every other page gives one sentence and a link. Before
  writing, read the index and search `docs/` for the topic; if a page owns it, extend that page.
- **Do not restate** the specification, a README, a table in prose, or what a type's field names already say. Link to
  `spec/v0.3.md#...` for the rule; say here what the reader does with it.
- **Do not repeat an example in five languages on one page.** See "Two kinds of guide page".
- **Do not list what a link covers.** If `errors.md` owns the error kinds, other pages say "see errors" and no more.
- **Cut what changes no decision.** For every sentence ask what the reader would miss without it. Internals,
  history, caveats that cannot happen to this reader, reassurance and restated headings go. A page that has a second
  summary of itself has a first one too many.
- The root `README.md` introduces the project and links every page in its documentation table; it does not explain.
  When a page is added, renamed or removed, change its row in `docs/README.md` (the index) and in the root `README.md`.

## Diagrams

A picture beats a paragraph for how parts fit together. Draw before writing prose for these, and let the diagram carry
what it can so the text can be shorter:

- **Architecture and design: SVG.** What the parts are and how they relate: the boundary llm-client owns, the layers
  inside a language implementation, the provider kinds and their wires, specification → shared tests → five
  implementations, where secrets live. These are the diagrams a reader keeps. Write the SVG by hand, starting from
  `assets/diagram-template.svg`: the site's class vocabulary (`box`, `accent`, `part`, `api`, `frame`, `edge`, `head`,
  `title`, `small`, `mono`) with light and dark colours, a `<title>` and a `<desc>` that say in words what the picture
  shows, `viewBox` 720 wide. Save it as `images/<name>.svg` in the group's folder (`docs/images/`,
  `docs/guide/images/`, `docs/developer/images/`) and place it with `![what it shows](images/<name>.svg)` on a line of
  its own. The site draws it in the reader's chosen theme; GitHub draws it in the system's.
- **Flows and sequences: Mermaid.** What happens in order: the lifecycle of a call, the retry loop, how chunks fold
  into a response, the order a change takes. A fenced `mermaid` block (flowchart or sequenceDiagram).
- Never ASCII art, never a screenshot of a diagram.

One diagram, one idea. At most about twelve boxes. Labels are the same plain words as the text beside it. No line
crosses another. If a reader who knows none of the library's words cannot say what it shows, redraw it. A diagram
never repeats a table that would do: what is a list of facts is a table.

**The topology comes first.** How it all works is the first thing a reader gets: `docs/how-it-works.md` is the first
page after the index, `docs/images/topology.svg` (the parts a call passes through) is the first picture in the root
`README.md` and section 2 of the landing page, and `docs/images/repository.svg` shows how the repository is built and
tested. Every other page assumes them and links to the page rather than redrawing them. When the code's structure
changes (a part is added, renamed or removed), change these diagrams and that page in the same change.

Pages that should have one: the architecture page (the boundary and the layers), the design principles, the request
lifecycle, streaming, retries, the shared test suite, the way a change travels, and the provider kinds.

## Two kinds of guide page

Writing the same call in five languages on every page makes the docs long and hides the difference that matters. So:

- **A concept page** (`docs/guide/<topic>.md`) is language-neutral. One paragraph on what the feature does; one
  complete example in **Python** (its names are the specification's, and most readers can read it); how it behaves
  (rules, limits, and every closed value as a complete table); why, only when there is a reason worth stating; links.
  Under about 150 lines.
- **A language page** (`docs/guide/rust.md`, `typescript.md`, `python.md`, `java.md`, `go.md`) holds that language's
  idioms and its examples, one short section per concept page, each opening with a link to that concept. It explains
  nothing the concept page already says. It covers installation from source, building a provider, a call, streaming,
  errors, cancellation, closing and the observer in that language's own names.
- **`names.md`** is the one table that maps each concept to its name in each language. Add a row there before using a
  new name on any page; read the code for the spelling.

A reader who writes Go reads a concept page and the Go page. An assistant told to write Go does the same.

## A developer page

`docs/developer/` explains how the repository is built: the architecture first (with its SVG), then the specification
and how to read it, the shared test suite, how a wire adapter is written, how a change travels (spec, tests, Rust, then
the other four), CI and releases. Same rules: one home, short, with diagrams for structure and flow.

## Every statement is checked

The code is the source. A README, a comment, an older page or a memory is a lead.

- Find the statement in the code, a test or the shared test suite. Note the file while working; do not write it into
  the page.
- Every example was run. With no vendor key, run it against the loopback server in `tck/server` (the wire scenarios
  show how it is started), a `ReplayProvider` cassette, or a local Ollama, and show the result it gave. Never show
  output from a hosted vendor that was not run.
- A hosted vendor claim stays at what the shared tests prove: the wire request and response shapes. Do not write that a
  vendor was tested live unless that run happened and is recorded.
- Installation sections show the registry commands of the root `README.md` (the Getting started table), which name no
  version except where the tool needs one. Do not invent a version or a registry command, and do not promise that
  every package has the same latest version: a release publishes only the packages it changes.
- No case counts, test counts, dates of changes or version of llm-client in a page. Versions of languages and
  toolchains stay (Rust 2024, Node 24, Python 3.11, Java 25, Go 1.26).
- No private repository names, paths, internal URLs, people or secrets, and nothing about how the repository is worked
  on by tools or assistants. The pages describe the library only. The repository is public.
- What is unfinished is said where the reader meets it, in a paragraph starting `Not finished:`, and goes when the code
  is finished. A fault found in the library is reported to the owner, not written around.

## Voice

Direct, concise engineering English for developers and AI assistants. One idea per sentence (about 25 words max), at
most three sentences per paragraph. Headings are crisp, scannable noun phrases in sentence case (`Preflight
validation`, `Pluggable retry policies`, `Local diffusion servers`, `Custom providers`, `Stream aggregation`).

- **Use standard engineering terms, never awkward circumlocutions.** Write for engineers who know HTTP, JSON, SDKs,
  multimodal APIs and observability. Say `local servers` (not "a server of your own"), `image editing` (not "changes
  images you have"), `text-to-speech` (not "reads a text aloud"), `custom providers` (not "a provider you write
  yourself"), `pluggable` (not "you can replace"), `strict output validation` (not "you get what you asked for"),
  `paused turns` (not "a paused answer"), `timeouts and size limits` (not "time and size").
- **One term for one thing, on every page.** Describing a named concept in everyday words is the fault that comes back
  most often when a page gets a new paragraph. The terms:

  | Not | But |
  |---|---|
  | the provider gives out a chat | the provider exposes a `Chat` |
  | kind of call | operation |
  | an answer of a provider or a model | a response, model output (`answer` is a decision's `Answer`) |
  | answers with `400`, comes back as | returns HTTP `400`, maps to |
  | an answer that breaks off | a truncated response |
  | refused | rejected |
  | takes a value | accepts, supports |
  | a count the provider states | a count the provider reports |
  | sent in its place | sent at its original position |
  | goes out, goes back | is serialized, is replayed |
  | a certificate of its own | client certificate, mutual TLS (mTLS) |
  | joins the caller's trace | trace context propagation |
  | gives back its place at the limiter | releases its permit |
  | asks the policy | invokes the policy |
  | built by hand | constructed manually |

  Exact is not heavy: the established term in a short sentence, and a sentence that is already exact stays as it is.
- **Introduce library-specific words cleanly.** Standard engineering terminology needs no euphemism; library-specific
  terms (`profile`, `aggregator`, `preflight`, `TCK`, `cassette`) are explained once and linked to the glossary.
- **Be concrete and factual.** Say what a thing does, not what it is "designed to" do. No empty adjectives or marketing
  hype ("seamless", "powerful", "robust", "leverage", "enterprise-grade"), no generated-sounding devices (a colon that
  reveals the point, "not X but Y", asides between dashes, rhetorical questions), no filler adverbs ("simply", "just"),
  and no claims of speed or safety without the mechanism or a measurement. Use British English (`behaviour`, `honours`)
  consistently across the repository.
- **Formatting.** A list of unlike things is a table. A list of steps is numbered. Lines are at most 120 characters,
  except a table row.

## Examples

- A code block names its language. A session of commands is a `console` block with `$` before each command. JSON is
  pretty-printed with two spaces, in the order the code produced it.
- No real key. Keys come from an environment variable named in the example.
- Short enough to read, long enough to run. Keep the imports; remove setup that is not the point.
- One example shows one thing. A second example needs a reason (a different call shape, not a different language).

## Front matter and index

Every page starts with `title` (the sidebar name), `description` (one sentence; search engines and `llms.txt` use it),
`order`, optionally `section`, then its own `# Title`. Every page has a row in `docs/README.md` and in the root
`README.md`. Links to other pages are relative paths; a link to a section uses the heading's GitHub id.

## Order of work

1. **Map**: the pages that exist, the topic of each, the code each describes, and the diagram each needs.
2. **Verify**: read each statement against the code; run each example. List what is untrue, missing or repeated.
3. **Decide the home** of every repeated topic with all pages in view.
4. **Write or revise** with the fewest changes that make the page true, complete for its reader and short. What is true
   and clear stays. Draw the diagrams first.
5. **Cut**: read the page once more and delete everything the reader would not miss.
6. **Check**: `python3 -I .claude/skills/llm-client-docs/scripts/check-md.py docs` reports 0 problems (links, anchors,
   front matter, line length), `pnpm --dir site build` and `pnpm --dir site check-links` pass. Open the page on GitHub
   and on the site, light and dark, and look at every diagram in both.
7. **Report**: page by page, what was corrected, added and cut, and the code that decided it.

When the work is spread over several agents, give each one page. The map and the homes are decided first, and the
diffs are read before they are committed.

## A page is done when

- A developer who reads only this page and the page for their language can write the call and knows what happens when
  it fails.
- An assistant that copies the examples gets code that compiles and runs.
- Every statement was found in the code or run, and no statement says more than that.
- Nothing on it is said on another page, and nothing on it is there to be complete.
- Structure and flow are drawn, in SVG or Mermaid as above.
- The check script reports 0 problems and the site builds.
