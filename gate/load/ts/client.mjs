// The load check's client in TypeScript. README.md says what every client does.
import { readFileSync } from 'node:fs'
import { LlmClientError, NoRetry, collectStream, createRequest, openaiCompatible } from '../../../ts/dist/index.js'

const [url, authority, ...plan] = process.argv.slice(2)
const request = createRequest({
  model: 'm',
  max_tokens: 16,
  messages: [{ role: 'user', content: [{ kind: 'text', text: 'a' }] }],
})

async function call(chat, scenario) {
  if (['unary', 'sequential', 'refused'].includes(scenario)) {
    await chat.dispatch(request)
    return 'ok'
  }
  const controller = new AbortController()
  const stream = await chat.dispatchStream(request, controller.signal)
  if (scenario === 'stream') {
    await collectStream(stream)
    return 'ok'
  }
  for await (const chunk of stream) {
    if (chunk.kind !== 'text_delta') continue
    if (scenario === 'close') return 'closed' // leaving the loop closes the stream
    if (scenario === 'cancel') controller.abort()
  }
  return 'ok'
}

const outcome = (chat, scenario) =>
  call(chat, scenario).catch((error) => (error instanceof LlmClientError ? error.error.kind : String(error)))

const providers = []
for (const item of plan) {
  const [scenario, calls] = item.split(':')
  const provider = openaiCompatible(`${url}/ts/${scenario}`, undefined, {
    trustAnchorsPem: readFileSync(authority, 'utf8'),
    retryPolicy: new NoRetry(),
  })
  providers.push(provider)
  const results = [await outcome(provider.chat, scenario)]
  if (scenario === 'sequential') {
    for (let i = 1; i < Number(calls); i++) results.push(await outcome(provider.chat, scenario))
  } else {
    const rest = Array.from({ length: Number(calls) - 1 }, () => outcome(provider.chat, scenario))
    results.push(...(await Promise.all(rest)))
  }
  const outcomes = {}
  for (const result of results) outcomes[result] = (outcomes[result] ?? 0) + 1
  console.log(JSON.stringify({ scenario, outcomes }))
}
console.log('done')
process.stdin.on('end', () => providers.forEach((provider) => provider.close())).resume()
