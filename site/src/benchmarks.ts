import { json } from './network'

const series = {
  cpu: ['PyTorch CPU', '#b3b9c7'],
  naive: ['CUDA baseline', '#f4b26f'],
  tiled: ['CUDA tiled', '#77edc3'],
  torch: ['PyTorch GPU', '#97b5ff'],
} as const
type Engine = keyof typeof series
type Measurement = {
  batch: number
  impl: Engine
  timesMs: number[]
  medianMs: number
  gpuBytes: number | null
}
type Experiment = {
  batches: number[]
  samples: number
  results: Measurement[]
  gpu: string
  cpu: string
  pytorch: string
  driver: string
  repeats: number
}
type Kernel = {
  operation: string
  ns: number
  occupancyPct: number
  registers: number
  sharedBytes: number
  kernel: string
}
type Checks = {
  cases: { predictions: number; maxAbsoluteError: Record<string, number> }[]
  updates: number
}
const metrics = ['Training time', 'Throughput', 'GPU memory']
const units = ['ms', 'images/s', 'MiB']
const format = (n: number, precision = 2) =>
  n.toLocaleString('en-US', { minimumFractionDigits: precision, maximumFractionDigits: precision })

function plot(data: Experiment, engines: Engine[], batch: number, mode: number, width: number) {
  const height = 250,
    right = width - 19,
    top = 18,
    bottom = height - 33
  const get = (impl: Engine, n: number) =>
    data.results.find((d) => d.impl === impl && d.batch === n)!
  const read = (row: Measurement) =>
    [row.medianMs, (data.samples * 1000) / row.medianMs, (row.gpuBytes ?? 0) / 1048576][mode]
  const max = Math.max(...data.results.map(read))
  const factor = [100, 200000, 1][mode]
  const limit = Math.ceil(max / (factor * 4)) * factor * 4
  const x = (i: number) => 41 + (i * (right - 41)) / (data.batches.length - 1)
  const y = (v: number) => bottom - ((bottom - top) * v) / limit
  const grid = Array.from({ length: 5 }, (_, i) => {
    const value = (limit * i) / 4
    const label = mode === 1 ? value / 1e6 + 'M' : value
    return `<text x="33" y="${y(value) + 4}" text-anchor="end">${label}</text>
      <path d="M41 ${y(value)} H${right}" stroke="#34393f" stroke-dasharray="3 4"/>`
  }).join('')
  const values = engines
    .map((impl) => {
      const points = data.batches.map((n, i) => [x(i), y(read(get(impl, n)))])
      const color = series[impl][1]
      const line = points.map((p) => p.join(' ')).join(' L')
      const dots = points
        .map(
          ([cx, cy], i) =>
            `<circle cx="${cx}" cy="${cy}" r="${batch === data.batches[i] ? 5 : 3}" fill="${color}" stroke="#171b1f" stroke-width="1.3"/>`,
        )
        .join('')
      return `<path d="M${line}" stroke="${color}" stroke-width="2.3" fill="none"/>${dots}`
    })
    .join('')
  const labels = data.batches
    .map(
      (n, i) =>
        `<text text-anchor="middle" x="${x(i)}" y="${bottom + 23}" fill="${batch === n ? '#eef4f3' : '#a1abb5'}">${n}</text>`,
    )
    .join('')
  const cursor = `<path d="M${x(data.batches.indexOf(batch))} ${top} V${bottom}" stroke="#7b868c"/>`
  return {
    svg: `<svg aria-hidden="true" viewBox="0 0 ${width} ${height}">${grid}${cursor}${values}${labels}</svg>`,
    x,
    read,
    get,
  }
}
export async function benchmarks(root: HTMLElement) {
  const [data, profile, validation] = await Promise.all([
    json<Experiment>('benchmark'),
    json<{ batch: number; launches: Kernel[] }>('profile'),
    json<Checks>('validation'),
  ])
  const launches = profile.launches
  const checks = validation.cases
  const maxError = Math.max(...checks.map((c) => c.maxAbsoluteError.gradients))
  const predictions = checks.reduce((n, c) => n + c.predictions, 0)
  const first = launches.slice(0, launches.length / 2)
  const second = launches.slice(first.length)
  root.innerHTML = `
 <div class="intro"><div><h1 id="benchTitle">Training benchmarks</h1>
 <p>One epoch of 60,000 images on an RTX 4070 Laptop GPU and a Ryzen 9 8945HS.</p></div>
 <a class="outline" href="./run/benchmark.json" download="digitlab-benchmark.json">Download results</a></div>
 <section class="experiment">
 <div class="graphHeader"><h2>Batch size comparison</h2>
 <div class="group">${metrics.map((name) => '<button>' + name + '</button>').join('')}</div></div>
 <div class="chartBody">
 <div class="figure">
 <span id="axes"></span><div id="plot"></div><span class="caption">Select a batch size</span>
 </div>
 <div class="breakout" aria-live="polite"><h3 id="selectedBatch"></h3><div id="measurements"></div><p id="observation"></p></div>
 </div>
 </section>
 <details class="method"><summary>How the benchmark was measured</summary>
 <p>Each timing is the median of ${data.repeats} timed epochs. Each run starts from the same weights and uses the same shuffled examples, FP32, and momentum SGD. Runs include host-to-device batch copies, forward and backward passes, and parameter updates. Timing uses synchronized wall time. Data loading, augmentation and evaluation are excluded.</p>
 <p>The CPU reference uses one thread. The GPU reference uses eager PyTorch. The custom engine preallocates its entire device workspace. Memory compares requested CUDA buffer bytes against peak incremental PyTorch tensor allocations. It excludes the CUDA context and allocator reserves. CPU runs have no GPU allocation.</p>
 <p>${data.gpu} · ${data.cpu} · Driver ${data.driver} · PyTorch ${data.pytorch}</p></details>
 <section class="profile"><h2>Inside the kernels</h2><p>Nsight Compute recorded one training step per CUDA implementation with a fixed synthetic batch of ${profile.batch}. These timings isolate individual launches.</p>
 <table><caption>First layer matrix multiplication</caption><thead><tr><th scope="col">Operation</th><th scope="col">Baseline</th><th scope="col">Tiled</th><th scope="col">Speedup</th></tr></thead><tbody>
 ${[0, 8].map((i) => `<tr><th scope="row">${i === 0 ? 'Forward pass' : 'Weight gradient'}</th><td>${format(first[i].ns / 1000)} µs</td><td>${format(second[i].ns / 1000)} µs</td><td>${format(first[i].ns / second[i].ns)}×</td></tr>`).join('')}
 </tbody></table>
 <p>Each block computes 32 × 32 outputs, reusing inputs in shared memory. The forward kernel’s achieved occupancy fell from ${first[0].occupancyPct}% to ${second[0].occupancyPct}% while its execution time improved.</p>
 <a href="./run/profile.json" download="digitlab-profile.json">Download all ${launches.length} launches</a>
 </section>
 <section class="validation"><h2>Correctness checks</h2>
 <p>Both CUDA versions matched all ${format(predictions, 0)} class predictions in ${checks.length} comparisons against PyTorch in double precision. The largest absolute gradient difference was ${maxError.toExponential(2)}. These checks use repeated batches over two optimizer steps, separate from the test set accuracy.</p>
 <a href="./run/validation.json" download="digitlab-validation.json">Download validation results</a></section>`
  const byId = (id: string) => root.querySelector<HTMLElement>('#' + id)!
  const chart = byId('plot')
  const controls = root.querySelectorAll<HTMLButtonElement>('.group button')
  let batch = 256,
    mode = 0
  const selectors = data.batches.map((n) => {
    const btn = document.createElement('button')
    btn.setAttribute('aria-label', 'Batch size ' + n)
    btn.onclick = () => {
      batch = n
      draw()
    }
    chart.append(btn)
    return btn
  })
  const drawing = document.createElement('div')
  chart.append(drawing)
  function draw() {
    if (!chart.clientWidth) return
    controls.forEach((btn, i) => btn.setAttribute('aria-pressed', String(i === mode)))
    byId('axes').textContent = [
      'Median time per epoch (ms)',
      'Images per second (millions)',
      'Device allocation (MiB)',
    ][mode]
    const engines = (Object.keys(series) as Engine[]).filter((id) => mode !== 2 || id !== 'cpu')
    const { svg, x, get, read } = plot(data, engines, batch, mode, chart.clientWidth)
    drawing.innerHTML = svg
    selectors.forEach((btn, i) => {
      btn.style.left = x(i) + 'px'
      btn.style.width =
        (i === 0 || i === selectors.length - 1 ? Math.min(38, x(1) - x(0)) : x(1) - x(0)) + 'px'
      btn.setAttribute('aria-pressed', String(data.batches[i] === batch))
    })
    byId('selectedBatch').textContent = 'Batch size ' + batch
    byId('measurements').innerHTML = engines
      .map(
        (impl) =>
          `<div><span style="--key:${series[impl][1]}">${series[impl][0]}</span><strong>${format(read(get(impl, batch)), mode === 1 ? 0 : 2)} ${units[mode]}</strong></div>`,
      )
      .join('')
    const ratio = get('tiled', batch).medianMs / get('naive', batch).medianMs
    byId('observation').textContent =
      mode === 2
        ? 'Both custom kernels use the same preallocated buffers.'
        : 'The ' +
          (ratio > 1 ? 'baseline' : 'tiled') +
          ' kernel finished the epoch ' +
          format(100 * (1 - Math.min(ratio, 1 / ratio)), 1) +
          '% sooner at this batch size.'
  }
  controls.forEach((btn, i) => {
    btn.onclick = () => {
      mode = i
      draw()
    }
  })
  // SVG insertion changes the chart height. Schedule a redraw only when
  // the available width changes, outside the observer's delivery cycle.
  let previousWidth = 0
  new ResizeObserver(([entry]) => {
    const width = entry.contentRect.width
    if (width === previousWidth) return
    previousWidth = width
    if (width) requestAnimationFrame(draw)
  }).observe(chart)
  draw()
}
