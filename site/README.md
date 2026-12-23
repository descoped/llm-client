# llm-client documentation site

The static site that GitHub Pages serves at <https://llmc.descoped.io/>: a landing page, and the documentation in
`../docs` as pages. It is built with [krantho](https://krantho.com) and Next.js, and has no server-side runtime.

```sh
cd site
pnpm install
pnpm dev       # development server on http://localhost:3000, reloads when a file changes
pnpm build     # static export to out/, plus the Pagefind search index
pnpm check-links   # verifies that every page link, heading anchor and repository file link in out/ resolves
```

The build reads the Markdown files from the working tree. `.github/workflows/pages.yml` builds the site and publishes it
when `docs/`, `site/` or the workflow changes on `main`. On a pull request that changes them, it builds the site and
checks its links without publishing.

## Page sources

| URL path | Source |
|---|---|
| `/` | `content/landing/home.md`: the front matter is the hero, and each `##` section of the body is a row of the page, in the order of the collection's section contract. The `###` headings of a section are its columns. An unwritten section is marked `<!-- draft pending -->` |
| `/docs/` | `../docs/README.md` |
| `/docs/<name>/` | `../docs/<name>.md` |
| `/docs/guide/<name>/` | `../docs/guide/<name>.md` |
| `/docs/developer/<name>/` | `../docs/developer/<name>.md` |
| `/llms.txt`, `/sitemap.xml`, `/robots.txt` | generated at build time from the published pages |

Each folder of `docs/` is a separate collection (`krantho.collections.ts`), because a collection reads one folder.
Every page in `docs/` starts with front matter: `title` (the name in the sidebar and the browser tab), `description`
(the page description for search engines, `llms.txt` and the sitemap), `order` (the position in the sidebar group) and
`section` (the sidebar subgroup). The `# Title` of the file is the page heading.

## Markdown processing

- **Links within `docs/`:** krantho rewrites a link to another file of `docs/` (`guide/providers.md#credentials`) to the
  URL of that page, including the site's base path.
- **Links outside `docs/`:** a link to another repository file (source code, `CHANGELOG.md`, a POM) resolves to the file
  on GitHub (`lib/html.ts`).
- **Tables:** inline code in the first column wraps only between words (`lib/html.ts`, `wholeNames`), so an identifier
  is never broken across lines. On a phone the other columns keep a readable width, and a wider table scrolls
  horizontally.
- **Heading ids:** every heading gets the id that GitHub generates (`lib/html.ts`, with `github-slugger`), so a section
  link has the same target on the site and on GitHub. The `##` and `###` headings form the page's table of contents.
- **Mermaid:** Mermaid renders a ` ```mermaid ` block in the browser, in the theme of the page
  (`components/mermaid.tsx`). Only pages with a diagram load the library.
- **Code blocks:** Shiki highlights every other code block at build time, in GitHub's light and dark themes
  (`lib/html.ts`), so highlighting needs no client-side script. A bar above the block shows the language ("Text" when
  the block names none) and a copy button (`components/code-copy.tsx`). On the landing page, a comment
  `<!-- label: ... -->` before a block replaces the language name.
- **Scroll position:** the URL fragment follows the heading in view, so the URL can be bookmarked or shared, and "On
  this page" highlights that heading (`components/section-hash.tsx`). The history entry is replaced, not pushed, so Back
  leaves the page.

## Theme and branding

The design tokens for colour, typography and spacing are in `app/globals.css`, with one set for light and one for dark.
The theme follows the system setting until the reader selects light or dark with the header button. The browser stores
the selection in `localStorage`, and a script applies it before the first paint. The header logo and the tab icon
(`app/icon.svg`) use Descoped's `|>o|` mark, drawn as SVG shapes in `components/brand.tsx`.
