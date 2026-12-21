import { defineKranthoConfig } from '@krantho/config'

const description =
  'One typed LLM client with the wire complexity hidden. Reach OpenAI, Anthropic, Gemini, OpenRouter, Azure OpenAI ' +
  'and local servers from Rust, TypeScript, Python, Java, Kotlin and Go with wiped secrets, pluggable resilience ' +
  'and one shared conformance suite.'

/**
 * The site of llm-client: a landing page and the documentation. The documentation pages are the markdown files
 * in ../docs, the same files GitHub shows in the repository. The Pages workflow sets KRANTHO_SITE_BASE_URL to the
 * address Pages serves the site at; its path is the path every page is served under.
 */
export default defineKranthoConfig({
  site: {
    domain: 'localhost',
    name: 'llm-client',
    description,
    language: 'en',
    baseUrl: 'http://localhost:3000',
  },
  // The folder whose git history dates each page
  paths: { contentDir: '../docs' },
  // The markdown files are the content: no database, every page written at build
  persistence: { provider: 'filesystem' },
  cache: { pages: 'none' },
  // The docs may hold @-names (a decorator, a package scope): no @field substitution
  content: { atNotation: false },
  // The structured data each page carries
  seo: {
    identity: 'SoftwareApplication',
    // What the site is about, with only what the repository says; on every page's graph
    site: {
      entities: [
        {
          '@type': 'SoftwareApplication',
          properties: {
            name: 'llm-client',
            description,
            applicationCategory: 'DeveloperApplication',
            programmingLanguage: ['Rust', 'TypeScript', 'Python', 'Java', 'Kotlin', 'Go'],
            license: 'https://github.com/descoped/llm-client/blob/main/LICENSE',
            author: { '@type': 'Organization', name: 'Descoped', url: 'https://descoped.io' },
          },
        },
      ],
    },
    collections: { docs: ['TechArticle'], guide: ['TechArticle'], developer: ['TechArticle'] },
  },
})
