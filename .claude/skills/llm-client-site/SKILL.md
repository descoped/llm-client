---
name: llm-client-site
description: >-
  The standard and the way of working for the llm-client documentation site (site/, published on GitHub Pages at
  llmc.descoped.io) and above all its landing page: say what the library does, why it is built that way and how it is
  used, in direct engineering English with no problem-and-solution framing, for AI developers and coding assistants,
  one section at a time, measured at real widths before anyone sees it. Also covers the krantho static site's files,
  the sidebar groups, the Pages workflow, the section contract of the landing page, figures, and the checks. Use
  whenever a task touches site/, content/landing/home.md, app/page.tsx, app/globals.css, components/,
  .github/workflows/pages.yml, the sidebar or look of the documentation pages, llms.txt or the sitemap, or asks to
  build, finish, redesign, reword, review or publish the llm-client website or landing page, even when the word site
  is not used. The text of the documentation pages themselves is the llm-client-docs skill.
---

# The llm-client site

A krantho static site (Next.js, `output: 'export'`) in `site/`. Its documentation pages are the Markdown files of
`docs/`, read as they are; its home page is one Markdown document, `site/content/landing/home.md`, whose front matter
is the hero and whose `##` sections are the rows, in the order of the section contract in
`site/krantho.collections.ts`. Copy lives in content, layout in code. `site/README.md` says how to run and build it.

This skill is the llm-client layer over the `krantho-docs-site` skill (the method, the reference implementation and
its checking scripts) and the craft skills it names (`krantho:start`, `krantho:content-model`,
`krantho:site-design`, `krantho:seo`, and `artifact-design` for its copy and anti-generated-design rules). Load them
before designing or writing. Where they differ from this page, this page holds the owner's decisions for this
project and wins; the repository's `.claude/CLAUDE.md` wins over both.

The plan, the product inventory and the state of each section are the owner's working notes and are kept outside the
repository (`site-plan-*.md`, `product-inventory-*.md`). When you have them, read them first: they say which section is
being worked on and what was agreed. Without them, this page and `references/landing-sections.md` hold the decisions
and the briefs; rebuild the inventory from the code (one row per feature, with its file) and take the next section in
the order of the contract.

## The owner's decisions

1. **Where**: `https://llmc.descoped.io`, GitHub Pages with the Actions source, built by
   `.github/workflows/pages.yml`. The DNS record is made in another repository. Turning Pages on, setting the custom
   domain, enforcing HTTPS and setting `PAGES_PUBLISH` wait for the owner's word. Until then, build and check locally
   and in the pull request; merging site changes is safe because the workflow publishes nothing without the variable.
2. **Readers**: developers and AI assistants who use llm-client ("Using llm-client", `docs/guide/`) and people who work
   on it ("Working on llm-client", `docs/developer/`). The site is for engineers; nothing on it is addressed to a buyer.
3. **No problem-and-solution framing**, on the landing page or in any document: no "The challenge", "Our approach",
   "Before and after", no section that sets up a pain and then relieves it. The page says what llm-client does, why it
   does it that way and how it is used. The why is a design reason stated as a fact, from the spec and the invariants.
4. **Truth over polish**: nothing is published to a registry, and hosted vendors are proven by the shared tests, not by
   live runs. The pages say that where the reader needs it (the install section, a vendor claim). No version number of
   llm-client appears in documents or on the landing page; the SEO data carries the version and moves with a release.
5. **No visit counting and no analytics code** until the owner decides, and nothing about it in the repository.
6. **No closing call to action** beyond "Add it to your project", which is a real section. The hero keeps one primary
   action (Get started, filled) and one secondary (See how it works).
7. **The mark** is drawn as shapes (a rounded square with an arrow in and an arrow out, one accent colour), in
   `components/brand.tsx` and `app/icon.svg`. There is no raster logo.
8. **The topology comes early** (owner, 2026-12-15): how it all works is the second section of the landing page, the
   first page after the index in the docs (`docs/how-it-works.md`) and the first picture in the root `README.md`.
9. **AI assistants are readers**: every page has a one-sentence `description`, because `llms.txt` is built from them;
   headings are stable and say what is under them; the examples are complete.

## The landing page

The sections, each answering one question a developer arriving from a search has. The headings below are the
section contract; renaming one means renaming it in `krantho.collections.ts` too. What each section is about, what in
the code backs it and its row kind are in `references/landing-sections.md`.

1. One unified API across every vendor
2. Request lifecycle and architecture
3. Pre-flight validation and secret safety
4. Typed responses and verbatim multi-turn replay
5. Streaming with unary parity
6. Embeddings, transcription, speech and images
7. Provider-hosted tools and computer use
8. Pluggable retries, timeouts and limiters
9. Observability with hooks and OpenTelemetry
10. Native clients for six languages
11. Offline testing with cross-language cassettes
12. One specification, one conformance suite
13. Strict scope, zero framework lock-in
14. Documentation for developers and AI assistants
15. Add it to your project

The page is made of what the code does (the product inventory), not of sentences lifted from the documentation. Every
claim is found in the code or shown by running it, and every command shown was run. A consequence ("so a retry can
repeat a charge") is a claim too, and is run, not reasoned.

### The voice on the landing page

Direct, precise engineering English for AI developers: state what it does, why it is built that way, and how to use
it, backed only by what the code does.

- **Use standard engineering terminology.** Write for engineers who know HTTP, JSON, SDKs, retries, observability and
  LLM APIs. Use crisp, direct technical terms (`pre-flight validation`, `pluggable`, `observability`, `text-to-speech`,
  `image editing`, `local servers`, `conformance suite`, `custom providers`) instead of folksy circumlocutions
  (never "a server of your own", "changes images you have", "reads a text aloud", "a provider you write yourself", or
  "tools the vendor runs during a call").
- **Scannable noun-phrase headings in sentence case.** Headings should be short, concrete and immediately scannable
  (`Pre-flight validation and secret safety`, `Pluggable retries, timeouts and limiters`, `Observability with hooks
  and OpenTelemetry`). Avoid abstract or wordy relative-clause headings ("Retries, timeouts and limiters you can
  replace", "Checked before anything is sent").
- **Introduce library-specific terms cleanly.** Standard engineering terms need no paraphrase; library-specific terms
  (`profile`, `aggregator`, `preflight`, `TCK`, `cassette`) are explained once in context and linked to the glossary.
- **Short, concrete sentences.** One idea per sentence (about 25 words max), at most three sentences per paragraph.
- **Zero marketing hype or generated filler.** No stock buzzwords ("seamless", "powerful", "robust", "leverage",
  "enterprise-grade", "battle-tested"), no generated-sounding rhetorical devices (a colon that reveals the point,
  "not X but Y", asides between dashes, rhetorical questions), no unmeasured claims of speed or scale, and no counting
  library parts (the only count on the landing page is the six languages). Use British English (`behaviour`, `honours`)
  consistently with the rest of the repository.
- A list item is a bold lead on its own line, then its words; neither ends with a full stop.

### The layout

Every section is a row of one of three kinds, each balanced on its own centre line (`app/globals.css`, "The landing
page"): `row-wide` (text beside code or a figure, 40/60), `row-halves` (a pair, 50/50) and `row-thirds` (a heading and
text, then three options). One kind per section, never a one-off layout. No cards, no tinted grounds, no centred column
that leaves the left edge. One background; space parts the rows. Running text is about 65 to 75 characters a line;
code takes the whole column. Under 56rem every row is one column. Numbering only where the content is a sequence.

### Figures

A figure explains one idea and a reader who knows no library word understands it without the text beside it. Before
showing one, ask what a newcomer would say it shows. Labels are the same plain words as the text. Living figures are
SVG moved by CSS alone, with one still frame under reduced motion (`components/figures.tsx`). The topology (section 2) is the page's one
structural figure and the hero has none: the same picture twice would be duplication. Documentation figures follow the
`llm-client-docs` skill: architecture and design are hand-written SVG files in `docs/**/images/` (the site puts them
into the page and colours them in the reader's theme, through the `.diagram` classes in `app/globals.css`), flows and
sequences are Mermaid. Never ASCII.

## Work one section at a time

A change made on its own and left there is how landing pages go wrong. For each section, in order:

1. **Draft** its text and what its figure shows into the plan, not into the site.
2. **Agree**: the owner changes or approves it. A new section, a figure, a layout and the order are the owner's.
3. **Build** it into `content/landing/home.md` and the template, then run every check below.
4. **Sign off**: the owner looks at it on localhost; only then the plan marks it done and the next one starts.

A request that touches the whole page (a colour, the width, the font) changes the standard: change it here, apply it to
every section, and measure every section again. Commit locally while working; push when a task asks for the pull
request.

## The documentation pages on the site

The sidebar shows three groups: "Start here" (the index, the glossary), "Using llm-client" and "Working on
llm-client". Front matter drives it (`title`, `description`, `order`, optional `section`). The site adds what GitHub
does not draw (Shiki colour, Mermaid, the page's contents, copy buttons) and never changes a document. A link from a
page to a file outside `docs/` (the spec, a README, source) goes to that file on GitHub. Heading ids are GitHub's
(`github-slugger`), so a link to a section leads to the same place on both.

## Publishing and keeping it current

`pages.yml` builds on pushes to `main` that touch `docs/**`, `site/**` or the workflow, and on demand. A pull request
that touches them builds the site and checks its links without publishing. Actions are pinned by full commit SHA with
the version in a comment. pnpm refuses a package younger than a day (`site/pnpm-workspace.yaml`); Renovate's three days
(`.github/renovate.json`) are stricter and apply to everything but `@krantho/*`, which both let through the day it is
released. Nothing is published until the repository variable `PAGES_PUBLISH` is `true`: until then every run only builds
the site and checks its links, so merging site changes publishes nothing. Do not turn it on while a page says
`Not finished` or a landing section holds `<!-- draft pending -->`. When the owner says to publish: set the Pages
source to Actions with `gh api`, set the custom domain, check `build_type` again (setting the domain can reset it),
`gh variable set PAGES_PUBLISH --body true`, run the workflow, wait for the certificate, enforce HTTPS, and check the
live page. After each release, a follow-up change updates the install
sections of the docs, `softwareVersion` in `krantho.config.ts`, and `docs/whats-new.md`. When the site is live, add its
address to the root `README.md`'s documentation table.

## Checks before the owner sees anything

1. `pnpm --dir site build` passes. After editing `docs/` or `content/`, restart `pnpm dev` (it caches content).
2. `python3 -I .claude/skills/llm-client-docs/scripts/check-md.py docs` reports 0 problems, and
   `pnpm --dir site check-links` passes.
3. Measure the landing page in the browser with `scripts/measure.js` of this skill (paste it into the page with the
   browser's JavaScript tool) at 1657, 1280 and 820 px and a phone width: `over` is 0, each row's columns start on their grid lines, every code block fits on desktop widths, parts
   side by side end level. Also check the widths and orientations in "Icons and screens" of the owner's Pages note
   (the `krantho-docs-site` skill names it).
4. Look at every changed page in light and dark (`document.documentElement.dataset.theme = 'light'`), at desktop and
   phone width, and as GitHub draws the Markdown.
5. Read it as a newcomer: every heading and first sentence make sense alone; no library word unexplained.

Report what was measured, with the numbers, and anything that does not hold yet.

## Mistakes already made elsewhere

- Awkward circumlocutions that avoid standard engineering terms ("a server of your own" instead of "local servers",
  "changes images you have" instead of "image editing", "reads a text aloud" instead of "text-to-speech", "retries you
  can replace" instead of "pluggable retries") or abstract sentence-headings where a crisp noun phrase scans faster.
- Cute headings ("More than chat") or counting library parts ("seven factories", "four layers"); the only count on
  the landing page is the six languages.
- A colour, a width or cards changed on their own and nothing else revisited: the page never reached one finished state.
- Copy picked from the docs instead of built from the product: true sentences, no story.
- Clipped headings, mannered devices and the project's internal words on a page for newcomers.
- A figure labelled with internal parts a newcomer cannot read.
- Mermaid 12 changed layout engine and look; the site pins `layout: 'dagre'`, `look: 'classic'` and a wrapping width.
- `@name` in documents is read as krantho's field notation unless `content.atNotation` is false.
- A Renovate update younger than pnpm's release age breaks `--frozen-lockfile` on the Pages build.
- Setting the custom domain while Pages still deploys from a branch commits a `CNAME` file and starts a Jekyll build.
