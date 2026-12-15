// The logo and the GitHub link of the site's header. The mark is drawn as shapes so it does not depend on a font:
// a rounded square with an arrow going in and an arrow going out, the boundary the library owns. The square follows
// the text colour, the arrows the accent colour, so both follow the light and dark theme.

/** The mark: one boundary, a request in and a response out */
export function Mark({ className }: { className?: string }): React.ReactElement {
  return (
    <svg className={className} viewBox="0 0 64 64" aria-hidden="true">
      <rect x="14" y="6" width="36" height="52" rx="9" fill="none" stroke="currentColor" strokeWidth="5" />
      <path
        d="M2 24h26M20 16l8 8-8 8M36 42h26M54 34l8 8-8 8"
        fill="none"
        stroke="var(--color-accent)"
        strokeWidth="5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

/** The mark and the product's name side by side */
export function Logo(): React.ReactElement {
  return (
    <span className="logo">
      <Mark className="logo-mark" />
      <span className="logo-name">llm-client</span>
    </span>
  )
}

/** The repository on GitHub, by GitHub's mark (Octicons mark-github, MIT) */
export function GitHubLink(): React.ReactElement {
  return (
    <a
      className="github"
      href="https://github.com/descoped/llm-client"
      aria-label="llm-client on GitHub"
      title="llm-client on GitHub"
    >
      <svg viewBox="0 0 16 16" width="24" height="24" fill="currentColor" aria-hidden="true">
        <path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z" />
      </svg>
    </a>
  )
}
