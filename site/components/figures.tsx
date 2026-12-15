// Living figures of the landing page: server-rendered SVG moved by CSS alone (globals.css, "Figures").
// Each figure cycles through four stops (s0 to s3); under prefers-reduced-motion, s3 stays visible as one still frame.

/**
 * S2: How a call travels from your code to the vendor.
 * Uses the exact plain vocabulary of docs/images/topology.svg: Your code, Provider, Adapter, Egress, Typed response,
 * Cassettes, Vendors, and Your observer.
 */
export function TopologyFigure(): React.ReactElement {
  const stages = [
    { y: 48, title: 'Provider', sub: 'refuses a bad request before any network call', at: [0, 3] },
    { y: 120, title: 'Adapter for the provider kind', sub: "builds the vendor's request and reads its answer", at: [1, 2] },
    { y: 192, title: 'Egress', sub: 'timeouts, 429 retries, SSE parsing, cancellation', at: [1, 2] },
    { y: 264, title: 'Typed response', sub: "a stream's chunks fold into the same LlmResponse", at: [2, 3] },
  ]
  const caption = [
    '1. Your code calls dispatch; Provider runs preflight checks first.',
    '2. Adapter builds the vendor payload; Egress sends it over HTTP.',
    '3. Vendor answers; Egress and Adapter build the typed response.',
    '4. Your code gets LlmResponse; your observer gets the call event.',
  ]
  return (
    <svg className="fig fig-topology" viewBox="0 0 680 398" role="img" aria-labelledby="fig-topo-title fig-topo-desc">
      <title id="fig-topo-title">How a call travels through llm-client</title>
      <desc id="fig-topo-desc">
        Your code sends a request into llm-client. It passes through the provider for preflight checks, an adapter for
        the provider kind, and egress over HTTP to the vendor. The answer returns as a typed response while cassettes
        can wrap the provider and your observer receives attempt and call events.
      </desc>
      <rect className="fig-card" x={12} y={48} width={132} height={84} rx={8} />
      <rect className="fig-bar-on s0" x={12} y={48} width={132} height={84} rx={8} />
      <rect className="fig-bar-on s3" x={12} y={48} width={132} height={84} rx={8} />
      <text className="fig-title" x={24} y={72}>
        Your code
      </text>
      <text className="fig-small" x={24} y={92}>
        dispatch or
      </text>
      <text className="fig-small" x={24} y={108}>
        dispatch_stream
      </text>

      <rect className="fig-frame-accent" x={172} y={14} width={356} height={340} rx={12} />
      <text className="fig-title" x={188} y={36}>
        llm-client
      </text>

      <path className="fig-edge" d="M144 74 H186" />
      <path className="fig-edge fig-flow-on s0" d="M144 74 H186" />
      <path className="fig-edge" d="M188 292 H78 V134" />
      <path className="fig-edge fig-flow-on s3" d="M188 292 H78 V134" />

      {stages.map((stage) => (
        <g key={stage.title}>
          <rect className="fig-bar" x={188} y={stage.y} width={324} height={54} rx={6} />
          {stage.at.map((stop) => (
            <rect
              key={stop}
              className={`fig-bar-on s${stop}`}
              x={188}
              y={stage.y}
              width={324}
              height={54}
              rx={6}
            />
          ))}
          <text className="fig-title" x={202} y={stage.y + 22}>
            {stage.title}
          </text>
          <text className="fig-small" x={202} y={stage.y + 40}>
            {stage.sub}
          </text>
        </g>
      ))}

      <line className="fig-edge" x1={276} y1={102} x2={276} y2={120} />
      <line className="fig-edge" x1={420} y1={120} x2={420} y2={102} />
      <line className="fig-edge" x1={276} y1={174} x2={276} y2={192} />
      <line className="fig-edge" x1={420} y1={192} x2={420} y2={174} />
      <line className="fig-edge" x1={276} y1={246} x2={276} y2={264} />
      <line className="fig-edge" x1={420} y1={264} x2={420} y2={246} />

      <rect className="fig-embedded" x={188} y={326} width={324} height={22} rx={5} />
      <text className="fig-small" x={200} y={341}>
        Cassettes wrap any provider: record and replay offline
      </text>

      <path className="fig-edge" d="M512 212 H554" />
      <path className="fig-edge fig-flow-on s1" d="M512 212 H554" />
      <path className="fig-edge" d="M554 228 H512" />
      <path className="fig-edge fig-flow-on s2" d="M554 228 H512" />
      <text className="fig-small" x={518} y={204}>
        HTTP
      </text>

      <rect className="fig-card" x={556} y={96} width={112} height={176} rx={8} />
      <rect className="fig-bar-on s1" x={556} y={96} width={112} height={176} rx={8} />
      <rect className="fig-bar-on s2" x={556} y={96} width={112} height={176} rx={8} />
      <text className="fig-title" x={568} y={120}>
        Vendors
      </text>
      <text className="fig-small" x={568} y={146}>
        OpenAI
      </text>
      <text className="fig-small" x={568} y={168}>
        Anthropic
      </text>
      <text className="fig-small" x={568} y={190}>
        Gemini
      </text>
      <text className="fig-small" x={568} y={212}>
        OpenRouter
      </text>
      <text className="fig-small" x={568} y={234}>
        compatible
      </text>
      <text className="fig-small" x={568} y={250}>
        servers
      </text>

      <path className="fig-edge fig-dash" d="M172 330 H144" />
      <rect className="fig-card" x={12} y={302} width={132} height={52} rx={8} />
      <rect className="fig-bar-on s3" x={12} y={302} width={132} height={52} rx={8} />
      <text className="fig-title" x={24} y={324}>
        Your observer
      </text>
      <text className="fig-small" x={24} y={342}>
        attempt &amp; call
      </text>

      {caption.map((line, i) => (
        <text key={line} className={`fig-told s${i}`} x={12} y={384}>
          {line}
        </text>
      ))}
    </svg>
  )
}

/**
 * S5: Streaming ends in the same response as a plain call.
 * Chunks arrive on a line, fold through StreamAggregator, and land in the exact same LlmResponse box as dispatch.
 */
export function StreamingFigure(): React.ReactElement {
  const chunks = [
    { x: 14, w: 78, label: 'model_id', stop: 0 },
    { x: 100, w: 58, label: '"Hel"', stop: 1 },
    { x: 166, w: 54, label: '"lo"', stop: 2 },
    { x: 228, w: 84, label: 'end_turn', stop: 3 },
  ]
  const state = [
    'model: "gpt-6-luna"',
    'text: "Hel"',
    'text: "Hello"',
    'text: "Hello", finish: end_turn',
  ]
  return (
    <svg className="fig fig-stream" viewBox="0 0 680 236" role="img" aria-labelledby="fig-stream-title fig-stream-desc">
      <title id="fig-stream-title">Streaming folds into the same LlmResponse as a plain call</title>
      <desc id="fig-stream-desc">
        Top path: dispatch returns one LlmResponse directly. Bottom path: dispatch_stream emits typed chunks
        (model_id, text deltas, and message_delta) that fold through StreamAggregator into the exact same LlmResponse.
      </desc>
      <text className="fig-small" x={14} y={24}>
        Plain call (dispatch)
      </text>
      <rect className="fig-bar" x={14} y={34} width={220} height={36} rx={6} />
      <text x={28} y={57}>
        one HTTP response
      </text>
      <path className="fig-edge" d="M234 52 H458" />
      <path className="fig-arrow" d="M452 47 l7 5 -7 5" />

      <text className="fig-small" x={14} y={108}>
        Streaming call (dispatch_stream)
      </text>
      <line className="fig-link" x1={14} y1={142} x2={332} y2={142} />
      {chunks.map((c) => (
        <g key={c.label}>
          <rect className="fig-bar" x={c.x} y={124} width={c.w} height={34} rx={6} />
          <rect className={`fig-bar-on s${c.stop}`} x={c.x} y={124} width={c.w} height={34} rx={6} />
          <text x={c.x + c.w / 2} y={145} textAnchor="middle">
            {c.label}
          </text>
        </g>
      ))}

      <rect className="fig-frame-accent" x={332} y={114} width={110} height={54} rx={8} />
      <text className="fig-title" x={387} y={138} textAnchor="middle">
        Aggregator
      </text>
      <text className="fig-small" x={387} y={156} textAnchor="middle">
        push + finalize
      </text>
      <path className="fig-edge" d="M442 142 H460 V112" />

      <rect className="fig-card" x={464} y={34} width={202} height={134} rx={10} />
      <rect className="fig-bar-on s3" x={464} y={34} width={202} height={134} rx={10} />
      <text className="fig-title" x={480} y={60}>
        LlmResponse
      </text>
      <text className="fig-small" x={480} y={82}>
        identical from both paths
      </text>
      <text className="fig-answer" x={480} y={108}>
        text: &quot;Hello&quot;
      </text>
      <text className="fig-answer" x={480} y={130}>
        finish: end_turn
      </text>
      <text className="fig-small" x={480} y={152}>
        usage: in 10, out 2
      </text>

      {state.map((line, i) => (
        <text key={line} className={`fig-told s${i}`} x={14} y={208}>
          Aggregator state: {line}
        </text>
      ))}
    </svg>
  )
}

/**
 * S8: Watch every attempt with one hook.
 * One call, two attempts, three observer events: attempt 1 (429), Retry-After wait, attempt 2 (200), call end (ok).
 */
export function ObserverFigure(): React.ReactElement {
  return (
    <svg className="fig fig-observer" viewBox="0 0 680 232" role="img" aria-labelledby="fig-obs-title fig-obs-desc">
      <title id="fig-obs-title">One call, two attempts, three events</title>
      <desc id="fig-obs-desc">
        Your code makes one call. Attempt 1 receives 429 and fires an attempt event, then waits 1 second from
        Retry-After. Attempt 2 receives 200 and fires a second attempt event. The call finishes ok and fires the call
        event. Observer events hold numbers and short names only, with no body, URL or key.
      </desc>
      <text className="fig-title" x={18} y={26}>
        Your observer
      </text>
      <text className="fig-small" x={136} y={26}>
        numbers and names only: no body, no URL, no key
      </text>
      <line className="fig-axis-line" x1={18} y1={52} x2={662} y2={52} />

      {/* Three observer markers */}
      <g>
        <line className="fig-edge fig-dash" x1={276} y1={58} x2={276} y2={114} />
        <circle className="fig-marker" cx={276} cy={52} r={7} />
        <circle className="fig-marker-on s0" cx={276} cy={52} r={7} />
        <circle className="fig-marker-on s3" cx={276} cy={52} r={7} />
        <text className="fig-small" x={276} y={40} textAnchor="middle">
          attempt event
        </text>
      </g>
      <g>
        <line className="fig-edge fig-dash" x1={536} y1={58} x2={536} y2={114} />
        <circle className="fig-marker" cx={536} cy={52} r={7} />
        <circle className="fig-marker-on s2" cx={536} cy={52} r={7} />
        <circle className="fig-marker-on s3" cx={536} cy={52} r={7} />
        <text className="fig-small" x={536} y={40} textAnchor="middle">
          attempt event
        </text>
      </g>
      <g>
        <line className="fig-edge fig-dash" x1={626} y1={58} x2={626} y2={114} />
        <circle className="fig-marker-fill" cx={626} cy={52} r={8} />
        <circle className="fig-marker-on s3" cx={626} cy={52} r={8} />
        <text className="fig-small" x={626} y={40} textAnchor="middle">
          call event
        </text>
      </g>

      {/* Main call timeline */}
      <rect className="fig-card" x={18} y={114} width={114} height={44} rx={8} />
      <text className="fig-title" x={75} y={134} textAnchor="middle">
        Your code
      </text>
      <text className="fig-small" x={75} y={150} textAnchor="middle">
        one call
      </text>
      <line className="fig-edge" x1={132} y1={136} x2={156} y2={136} />

      {/* Attempt 1 */}
      <rect className="fig-bar" x={156} y={118} width={120} height={36} rx={6} />
      <rect className="fig-bar-warn s0" x={156} y={118} width={120} height={36} rx={6} />
      <rect className="fig-bar-warn s3" x={156} y={118} width={120} height={36} rx={6} />
      <text x={216} y={140} textAnchor="middle">
        attempt 1 · 429
      </text>

      {/* Retry-After gap */}
      <line className="fig-link" x1={276} y1={136} x2={416} y2={136} />
      <rect className="fig-embedded" x={290} y={120} width={112} height={32} rx={6} />
      <rect className="fig-bar-on s1" x={290} y={120} width={112} height={32} rx={6} />
      <text className="fig-small" x={346} y={140} textAnchor="middle">
        waits Retry-After
      </text>

      {/* Attempt 2 */}
      <rect className="fig-bar" x={416} y={118} width={120} height={36} rx={6} />
      <rect className="fig-bar-on s2" x={416} y={118} width={120} height={36} rx={6} />
      <rect className="fig-bar-on s3" x={416} y={118} width={120} height={36} rx={6} />
      <text x={476} y={140} textAnchor="middle">
        attempt 2 · 200
      </text>

      {/* Call end */}
      <line className="fig-edge" x1={536} y1={136} x2={560} y2={136} />
      <rect className="fig-card" x={560} y={118} width={104} height={36} rx={6} />
      <rect className="fig-bar-on s3" x={560} y={118} width={104} height={36} rx={6} />
      <text className="fig-answer" x={612} y={140} textAnchor="middle">
        ok · 2 tries
      </text>

      <text className="fig-small" x={18} y={194}>
        The last event of every call is always the call event.
      </text>
      <text className="fig-told" x={18} y={216}>
        Response returned, identical to calling without an observer.
      </text>
    </svg>
  )
}

/**
 * S10: One specification and one test suite for five implementations.
 * Mirrors docs/images/repository.svg with a 4-stop CSS highlight sweep.
 */
export function ParityFigure(): React.ReactElement {
  const langs = [
    { y: 18, name: 'Rust', sub: 'Rust 2024, reference', at: [2, 3] },
    { y: 74, name: 'TypeScript', sub: 'Node 24+, zero deps', at: [3] },
    { y: 130, name: 'Python', sub: 'Python 3.11+, httpx', at: [3] },
    { y: 186, name: 'Java', sub: 'Java 25, JPMS', at: [3] },
    { y: 242, name: 'Go', sub: 'Go 1.26, stdlib only', at: [3] },
  ]
  return (
    <svg className="fig fig-parity" viewBox="0 0 680 304" role="img" aria-labelledby="fig-par-title fig-par-desc">
      <title id="fig-par-title">One specification and one test suite for five implementations</title>
      <desc id="fig-par-desc">
        One specification feeds one shared conformance test suite containing vectors, wire scenarios on a loopback
        server, and a parity gate. Five independent implementations in Rust, TypeScript, Python, Java and Go each pass
        every case in the manifest.
      </desc>
      <rect className="fig-card" x={12} y={102} width={144} height={96} rx={8} />
      <rect className="fig-bar-on s0" x={12} y={102} width={144} height={96} rx={8} />
      <text className="fig-title" x={26} y={132}>
        Specification
      </text>
      <text className="fig-small" x={26} y={154}>
        spec/v0.1.md and
      </text>
      <text className="fig-small" x={26} y={170}>
        JSON schemas
      </text>

      <line className="fig-link" x1={156} y1={150} x2={192} y2={150} />

      <rect className="fig-frame-accent" x={192} y={38} width={236} height={224} rx={12} />
      <text className="fig-title" x={208} y={64}>
        Shared tests (tck/)
      </text>
      {[
        { y: 80, title: 'Vectors', sub: 'pure rule checks' },
        { y: 138, title: 'Wire scenarios', sub: 'HTTP & SSE loopback server' },
        { y: 196, title: 'Parity gate', sub: 'every language passes all' },
      ].map((part) => (
        <g key={part.title}>
          <rect className="fig-bar" x={208} y={part.y} width={204} height={46} rx={6} />
          <rect className="fig-bar-on s1" x={208} y={part.y} width={204} height={46} rx={6} />
          <text className="fig-title" x={220} y={part.y + 20}>
            {part.title}
          </text>
          <text className="fig-small" x={220} y={part.y + 37}>
            {part.sub}
          </text>
        </g>
      ))}

      <line className="fig-edge" x1={428} y1={150} x2={456} y2={150} />
      <line className="fig-edge" x1={456} y1={40} x2={456} y2={264} />

      {langs.map((lang) => (
        <g key={lang.name}>
          <line className="fig-edge" x1={456} y1={lang.y + 22} x2={486} y2={lang.y + 22} />
          <rect className="fig-card" x={486} y={lang.y} width={182} height={44} rx={8} />
          {lang.at.map((stop) => (
            <rect key={stop} className={`fig-bar-on s${stop}`} x={486} y={lang.y} width={182} height={44} rx={8} />
          ))}
          <text className="fig-title" x={500} y={lang.y + 19}>
            {lang.name}
          </text>
          <text className="fig-small" x={500} y={lang.y + 35}>
            {lang.sub}
          </text>
        </g>
      ))}
    </svg>
  )
}
