---
name: llm-client-docs
description: >-
  How to write and revise the llm-client documentation in docs/ (docs/guide for developers who use the library,
  docs/developer for people who work on it) so that it is correct, complete and plain for two readers: a developer
  and an AI assistant that has to write working code from the page alone. Covers what a page contains, the voice (what
  llm-client does, why it does it, how, with no problem-and-solution framing), how every statement is checked against
  the code, how examples in Rust, TypeScript, Python, Java and Go are written and run, the cross-language name
  table, and the order of work. Use this whenever a task creates, rewrites, reviews, shortens or fact-checks any
  file under docs/, the READMEs' links into docs/, llms.txt content, a glossary entry, a code example shown to
  readers, or asks "document this", "write the docs for X", "is the documentation correct", "add a page about Y",
  even when the word documentation is not used.
---

# Writing the llm-client documentation

`docs/` is plain GitHub Markdown. The same files are read on GitHub and on the site (`llm-client-site` is the skill
for the site itself), so a page never depends on the site: links are relative paths, headings get GitHub's ids,
figures are Mermaid or SVG files beside the page.

## Who reads it

Two readers, and a page serves both:

- **A developer** who adds llm-client to a project, or who changes it. They know HTTP, JSON and their language. They
  do not know this library's words (`ProviderKind`, profile, aggregator, TCK, preflight) until a page explains them.
- **An AI assistant** that was pointed at a page to write code. It reads literally. It cannot ask what a sentence
  means, and it copies examples. So a page must be complete without the pages around it: exact identifiers, the
  fields a call takes, every error the call can return, and one example per language that runs.

What helps the assistant helps the developer: precise names, complete examples, a stated list instead of "and so on".

## What the documentation says

The three questions, in this order, on every page that has room for them: **what it does**, **why it is built that
way**, **how to use it**. The why is a fact about the design and the reason behind it ("a request that names a
capability the model lacks is refused before any network call, so a bad call costs nothing"), taken from the spec and
the invariants in `.claude/CLAUDE.md`. It is not a pitch.

Do not frame a page, a section or a heading as a problem and its solution ("The challenge", "Our approach", "Before and
after", "Pain points"). State what the library does and let the reason follow in the same breath. The reader is an
engineer deciding whether the behaviour fits; give them the behaviour, its limits and the reason.

## The two groups

- `docs/guide/` ("Using llm-client"): everything needed to call vendors from code. Concepts first (providers and
  profiles, credentials, requests, responses, streaming, errors, retries and timeouts, cancellation, model discovery
  and routing, cassettes, the observer, secrets), then one page per language with that language's idioms.
- `docs/developer/` ("Working on llm-client"): how the repository is built. The architecture and the boundary it
  owns, how to read `spec/v0.1.md`, the TCK (vectors, wire scenarios, the loopback server, the parity gate), how a
  wire adapter is written, how a change travels (spec, TCK, Rust, then the other four), the CI and release flow.
- The root: `README.md` (the index, one row per page), `glossary.md` (each term defined once), and later
  `whats-new.md` (the one page about releases).

Link, never repeat. A topic has one home: the page of the reader it belongs to. Every other page gives one sentence
and a link. Before writing, check the index and `grep` the docs for the topic; if a page already owns it, extend that
page.

## What is already written elsewhere

`spec/v0.1.md` is normative and `tck/` pins behaviour; the five language READMEs are package quickstarts. The docs do
not copy them. A guide page says what the behaviour is and shows it in use, then links to the spec section that
defines it (`../../spec/v0.1.md#...`). When a README and a page would say the same thing, the README keeps its short
quickstart and links to the page for the rest.

## A guide page

Use this order; drop a part only when it has nothing to say:

1. `# Title`, then one paragraph: what the feature does, in the reader's words.
2. **Use it**: the smallest complete example in each language, always in the same order: Rust, TypeScript, Python,
   Java, Go. Each is a whole program fragment with its imports and the result it produces.
3. **How it behaves**: the rules, the limits and every refusal or error with its kind. Name the closed values
   (the error kinds, the finish reasons, the chunk kinds) as a table, complete.
4. **Why**: the design reason, from the spec or an invariant, in two or three sentences.
5. **Language notes**: where the five differ (the table of names below, cancellation, closing, async model). Only
   differences that change what the reader writes.
6. **Related**: links, one line each.

A page is for one idea. A page that needs its own table of contents is two pages.

## Names across languages

The same concept has the idiom's name in each language (`dispatch_stream`, `dispatchStream`, `DispatchStream`). On a
page, give the concept's name from the spec in the prose and show each language's own spelling in its example and in a
name table when the page introduces more than two. `docs/guide/names.md` holds the master table (concept, Rust,
TypeScript, Python, Java, Go); add a row there before using a new name on a page, and read the code for the spelling.

## Every statement is checked

The code is the source. A sentence in a README, a comment, an older page or a memory is a lead.

- Find the statement in the code or a test, or in the TCK. Note the file while working; do not write it into the page.
- Every example was run. With no vendor key, run it against the loopback server in `tck/server` (the wire scenarios
  show how it is started), against a `ReplayProvider` cassette, or against a local Ollama. Show the result it gave.
  Never show output from a hosted vendor that was not run; say what the type is, not what a vendor answered.
- A hosted vendor claim stays at what the TCK proves: the wire request and response shapes. Do not write that a vendor
  was "tested" or "verified" live unless that run happened and is recorded.
- Nothing is published to a package registry yet. Installation sections say so, show the from-source form, and are
  rewritten in the release's follow-up change. Do not invent a version or a registry command.
- Do not write case counts, test counts or dates of changes. Do not name a version of llm-client in a page. Versions
  of languages and toolchains stay (Rust 2024, Node 24, Python 3.11, Java 25, Go 1.26).
- No private repository names, paths, internal URLs, people or secrets, and nothing about how the repository is
  worked on by tools or assistants. The pages describe the library only.
- What is unfinished is said where the reader meets it, in a paragraph that starts `Not finished:`, and goes when the
  code is finished.

## Voice

Plain, professional English. Subject, verb, object. One idea a sentence, about 25 words at most, three sentences a
paragraph in running text. Headings are sentences or plain nouns in sentence case that say what is below them.

- The reader's word first, the library's word when it is needed, explained the first time and linked to the glossary.
- Say what a thing does, not what it is "designed to" do. No adjective without a fact behind it. No claim of speed,
  scale or safety without the mechanism or a measurement.
- No devices that read as generated: a colon that reveals the point, "not X but Y", asides between dashes, stock
  phrases ("seamless", "powerful", "robust", "leverage"), rhetorical questions, "simply" and "just".
- Lists: a list of unlike things is a table. A list of steps is numbered. A list item is a short sentence.
- Lines are at most 120 characters, except a table row.

## Examples

- A code block names its language (`rust`, `ts`, `python`, `java`, `go`, `console`, `json`). A session of commands is
  a `console` block with `$` before each command. JSON is pretty-printed with two spaces, in the order the code
  produced it.
- An example never contains a real key. Keys come from an environment variable, named in the example.
- Keep examples short enough to read, long enough to run. Remove only what the reader can add themselves; keep the
  imports.
- A figure is Mermaid or SVG, with its own light and dark colours. A table is a Markdown table.

## Front matter and index

Every page starts with `title` (the sidebar name), `description` (one sentence, used by search engines and
`llms.txt`), `order`, and optionally `section` (a sidebar subgroup), then its own `# Title`. Every page has a row in
`docs/README.md`. Links to other pages are relative paths; links to a section use the heading's GitHub id; a renamed
heading renames its links.

## Order of work

1. **Map**: the pages that exist, the topic of each, and the code each describes. For a new page, the code and the
   spec section it will rest on.
2. **Verify**: read each statement against the code; run each example. List what is untrue, missing or repeated.
3. **Decide the home** of every repeated topic with all pages in view.
4. **Write or revise** with the fewest changes that make the page true, complete for its reader and plain. What is
   true and clear stays.
5. **Check**: from the repository root, run the link, anchor, front-matter and line-length check of the
   `krantho-docs-site` skill (`scripts/check-md.py docs`: 0 problems) and `pnpm --dir site build`. Open the page on
   GitHub and on the site, light and dark.
6. **Report**: page by page, what was corrected, added and cut, and the code that decided it. A fault found in the
   library, or behaviour that looks unintended, is reported, not written around in the page.

When the work is spread over several agents, give each one page. The map and the homes are decided first, and the
diffs are read before they are committed.

## A page is done when

- A developer who reads only this page can write the call in their language, and knows what happens when it fails.
- An assistant that copies the examples gets code that compiles and runs.
- Every statement was found in the code or run, and no statement says more than that.
- The page owns its topic, links to the others, and the index row exists.
- The check script reports 0 problems and the site builds.
