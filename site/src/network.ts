export type Checkpoint = {
  step: number
  epoch: number
  correct: number
  loss: number
  seconds: number
  file: string
  sha256: string
}
export type Sample = {
  index: number
  label: number
  kind: string
  pixels: string
  scores: number[]
}
export type Training = {
  history: Checkpoint[]
  samples: Sample[]
  testSize: number
  parameters: number
}

export async function json<T>(name: string): Promise<T> {
  const response = await fetch('./run/' + name + '.json')
  if (!response.ok) throw new Error('Could not load ' + name)
  return response.json()
}

const checkpoints = new Map<string, Promise<Float32Array>>()
export function loadWeights(record: Checkpoint, parameters: number) {
  let task = checkpoints.get(record.file)
  if (!task) {
    task = fetch('./run/' + record.file)
      .then(async (response) => {
        if (!response.ok) throw new Error('Missing checkpoint')
        const data = await response.arrayBuffer()
        if (data.byteLength !== 4 * parameters) throw new Error('Unexpected weight count')
        if (globalThis.crypto?.subtle) {
          const digest = await crypto.subtle.digest('SHA-256', data)
          const hex = Array.from(new Uint8Array(digest), (x) =>
            x.toString(16).padStart(2, '0'),
          ).join('')
          if (hex !== record.sha256) throw new Error('Corrupt checkpoint')
        }
        return new Float32Array(data)
      })
      .catch((error) => {
        checkpoints.delete(record.file)
        throw error
      })
    checkpoints.set(record.file, task)
  }
  return task
}

export function decode(sample: Sample) {
  return Uint8Array.from(atob(sample.pixels), (char) => char.charCodeAt(0))
}

export function predict(pixels: Uint8Array, w: Float32Array) {
  const b1 = 784 * 128,
    w2 = b1 + 128,
    b2 = w2 + 128 * 10
  const hidden = new Float64Array(128)
  const scores = new Float64Array(10)
  // Each display row covers eight adjacent neurons. Lines carry the
  // magnitude of their net contribution, including inhibitory weights.
  const incoming = new Float64Array(28 * 16)
  const outgoing = new Float64Array(16 * 10)
  for (let p = 0; p < 784; p++) {
    if (!pixels[p]) continue
    const x = pixels[p] / 255
    const row = Math.floor(p / 28)
    for (let h = 0; h < 128; h++) {
      const value = x * w[p * 128 + h]
      hidden[h] += value
      incoming[row * 16 + (h >> 3)] += value
    }
  }
  for (let h = 0; h < 128; h++) {
    hidden[h] = Math.max(0, hidden[h] + w[b1 + h])
    for (let d = 0; d < 10; d++) {
      const value = hidden[h] * w[w2 + h * 10 + d]
      scores[d] += value
      outgoing[(h >> 3) * 10 + d] += value
    }
  }
  for (let d = 0; d < 10; d++) scores[d] += w[b2 + d]
  const high = Math.max(...scores)
  const winner = scores.indexOf(high)
  const exps = scores.map((x) => Math.exp(x - high))
  const total = exps.reduce((s, x) => s + x, 0)
  return { hidden, incoming, outgoing, winner, probabilities: exps.map((x) => x / total) }
}
export type Result = ReturnType<typeof predict>
