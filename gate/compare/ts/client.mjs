// The comparison's client in TypeScript. README.md says what every client does.
import { createReadStream } from 'node:fs'
import { createInterface } from 'node:readline'
import * as llm from '../../../ts/dist/index.js'

const [url, cases] = process.argv.slice(2)

async function call(provider, operation, request, seen) {
  switch (operation) {
    case 'unary':
      return llm.responseToJson(await provider.chat.dispatch(llm.parseLlmRequest(request)))
    case 'stream': {
      const stream = await provider.chat.dispatchStream(llm.parseLlmRequest(request))
      const keep = (chunk) => seen.chunks.push(llm.streamingChunkToJson(chunk))
      return llm.responseToJson(await llm.collectStream(stream, keep))
    }
    case 'embed':
      return llm.embeddingResponseToJson(await provider.embedder.embed(llm.parseEmbeddingRequest(request)))
    case 'decide':
      return llm.decisionResponseToJson(await provider.decider.decide(llm.parseDecisionRequest(request)))
    case 'transcribe':
      return llm.transcriptionResponseToJson(
        await provider.transcriber.transcribe(llm.parseTranscriptionRequest(request)),
      )
    case 'generate_image':
      return llm.imageResponseToJson(await provider.imageGenerator.generateImage(llm.parseImageRequest(request)))
    case 'generate_speech':
      return llm.speechResponseToJson(await provider.speechGenerator.generateSpeech(llm.parseSpeechRequest(request)))
    case 'generate_speech_stream': {
      const stream = await provider.speechGenerator.generateSpeechStream(llm.parseSpeechRequest(request))
      for await (const chunk of stream) seen.chunks.push(llm.speechChunkToJson(chunk))
      return null
    }
    case 'list_models':
      return (await provider.listModels()).map(llm.modelInfoToJson)
    default:
      throw new Error(`unknown operation ${operation}`)
  }
}

async function run(item) {
  const seen = { chunks: [], events: [] }
  const { base_url_suffix: suffix = '', ...profile } = item.profile
  try {
    const provider = llm.createProvider(
      llm.ProviderProfile.create({ ...profile, base_url: `${url}/${item.id}${suffix}` }),
      item.key ? llm.ProviderCredential.apiKey(item.key) : null,
      {
        retryPolicy: new llm.NoRetry(),
        observer: {
          onAttemptEnd: (event) => seen.events.push(event),
          onCallEnd: (event) => seen.events.push(event),
        },
      },
    )
    try {
      return { result: await call(provider, item.operation, item.request, seen), ...seen }
    } finally {
      provider.close()
    }
  } catch (error) {
    if (error instanceof llm.LlmClientError) return { error: error.error, ...seen }
    return { crash: String(error?.stack ?? error), ...seen }
  }
}

for await (const line of createInterface({ input: createReadStream(cases) })) {
  const item = JSON.parse(line)
  console.log(JSON.stringify({ id: item.id, ...(await run(item)) }))
}
