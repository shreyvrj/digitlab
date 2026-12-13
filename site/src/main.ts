import {
  ArrowUpRight,
  BookOpen,
  ChevronDown,
  createElement,
  createIcons,
  Eraser,
  Info,
  LayoutGrid,
  Pause,
  Pencil,
  Play,
  Undo2,
  X,
} from 'lucide'
import { brush, flow, paint } from './canvas'
import {
  decode,
  json,
  loadWeights,
  predict,
  type Result,
  type Sample,
  type Training,
} from './network'
import './style.css'

const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T
const button = (id: string) => el<HTMLButtonElement>(id)
const ink = el<HTMLCanvasElement>('ink'),
  links = el<HTMLCanvasElement>('flow')
const slider = el<HTMLInputElement>('progress')
const samples = el<HTMLDialogElement>('samples')
const guide = el<HTMLDialogElement>('guide')
const fmt = (n: number) => n.toLocaleString('en-US')
const percent = (p: number) => (100 * p).toFixed(2) + '%'
createIcons({
  icons: { ArrowUpRight, BookOpen, ChevronDown, Eraser, Info, LayoutGrid, Pencil, Play, Undo2, X },
})

let pixels: Uint8Array = new Uint8Array(784)
let training: Training
let weights: Float32Array | undefined
let current = -1
let focus = -1
let playing = false
let timeout = 0
let revision = 0
let result: Result | null = null
let erasing = false
let ready = false
let benchReady = false
let original: Sample | undefined
const undoStack: { pixels: Uint8Array; original?: Sample }[] = []
const scores = Array.from({ length: 10 }, (_, digit) => {
  const btn = document.createElement('button')
  btn.innerHTML =
    '<span>' + digit + '</span><span class="meter"><span></span></span><span class="pct"></span>'
  btn.addEventListener('click', () => {
    focus = focus === digit ? -1 : digit
    renderScores()
  })
  el('scores').append(btn)
  return btn
})

function renderScores() {
  scores.forEach((btn, d) => {
    const p = result?.probabilities[d] ?? 0
    const text = !result ? '—' : p > 0 && p < 0.00005 ? '<0.01%' : percent(p)
    btn.querySelector('.pct')!.textContent = text
    btn.querySelector<HTMLElement>('.meter span')!.style.width = p * 100 + '%'
    btn.classList.toggle('winner', result?.winner === d)
    btn.setAttribute('aria-pressed', String(d === focus))
    btn.title = 'Trace the connections to digit ' + d
    btn.disabled = !result
  })
  flow(links, result, focus)
}

function render() {
  paint(ink, pixels)
  const blank = !pixels.some(Boolean)
  el('emptyTip').hidden = !blank
  button('clear').disabled = blank
  button('undo').disabled = !undoStack.length
  el('origin').textContent = original ? 'Label ' + original.label + ' · ' : ''
  ink.setAttribute(
    'aria-label',
    (original
      ? 'MNIST test image ' + original.index + ', labeled ' + original.label + '. '
      : 'Editable input. ') + 'Use Try a sample for keyboard input.',
  )
  result = weights && !blank ? predict(pixels, weights) : null
  el('prediction').textContent = String(result?.winner ?? '–')
  el('probability').textContent = result ? percent(result.probabilities[result.winner]) : '—'
  const count = result?.hidden.filter((v) => v > 0).length ?? 0
  el('count').textContent = count + ' active'
  links.setAttribute('aria-label', count + ' of 128 hidden neurons active')
  renderScores()
}

function stop() {
  playing = false
  clearTimeout(timeout)
  const play = button('play')
  play.title = 'Play training'
  play.setAttribute('aria-label', play.title)
  play.replaceChildren(createElement(Play))
}

async function seek(index: number) {
  const token = ++revision
  const record = training.history[index]
  slider.value = String(index)
  slider.setAttribute('aria-busy', 'true')
  try {
    const next = await loadWeights(record, training.parameters)
    if (token !== revision) return
    weights = next
    current = index
    el('failure').hidden = true
    const epoch = record.epoch === 0 ? '0' : record.epoch < 1 ? '<1' : String(record.epoch)
    el('epoch').textContent = epoch + ' / 12'
    el('accuracy').textContent = percent(record.correct / training.testSize)
    el('loss').textContent = record.loss.toFixed(3)
    el('step').textContent = 'Step ' + fmt(record.step)
    slider.setAttribute(
      'aria-valuetext',
      'Step ' + record.step + ', epoch ' + epoch + ', accuracy ' + el('accuracy').textContent,
    )
    slider.parentElement!.style.setProperty(
      '--played',
      (index * 100) / (training.history.length - 1) + '%',
    )
    slider.parentElement!.style.setProperty('--frac', String(index / (training.history.length - 1)))
    for (const [i, mark] of [...el('marks').children].entries())
      mark.classList.toggle('past', i <= index)
    render()
    if (playing) {
      if (index === training.history.length - 1) stop()
      else timeout = window.setTimeout(() => seek(index + 1), 550)
    }
  } catch (error) {
    if (token !== revision) return
    stop()
    if (current < 0) throw error
    slider.value = String(current)
    fail(() => void seek(index))
  } finally {
    if (token === revision) slider.removeAttribute('aria-busy')
  }
}

button('play').onclick = () => {
  if (playing) {
    stop()
    return
  }
  playing = true
  const play = button('play')
  play.title = 'Pause training'
  play.setAttribute('aria-label', play.title)
  play.replaceChildren(createElement(Pause))
  void seek(current === training.history.length - 1 ? 0 : current + 1)
}
slider.oninput = () => {
  stop()
  void seek(Number(slider.value))
}

function save() {
  undoStack.push({ pixels: pixels.slice(), original })
  if (undoStack.length > 50) undoStack.shift()
  original = undefined
  focus = -1
}

function tool(erase: boolean) {
  erasing = erase
  button('pen').setAttribute('aria-pressed', String(!erase))
  button('erase').setAttribute('aria-pressed', String(erase))
  ink.classList.toggle('erasing', erase)
}
button('pen').onclick = () => tool(false)
button('erase').onclick = () => tool(true)
button('clear').onclick = () => {
  save()
  pixels.fill(0)
  tool(false)
  render()
}
button('undo').onclick = () => {
  const last = undoStack.pop()
  if (last) {
    pixels = last.pixels
    original = last.original
    focus = -1
    render()
  }
}

let lastPoint: number[] | undefined
let pointer: number | undefined
function stroke(e: PointerEvent) {
  const box = ink.getBoundingClientRect()
  const pos = [((e.clientX - box.left) * 28) / box.width, ((e.clientY - box.top) * 28) / box.height]
  brush(pixels, lastPoint ?? pos, pos, erasing)
  lastPoint = pos
  render()
}
ink.onpointerdown = (e) => {
  if (pointer !== undefined || e.button !== 0) return
  pointer = e.pointerId
  ink.setPointerCapture(pointer)
  save()
  stroke(e)
}
ink.onpointermove = (e) => {
  if (e.pointerId === pointer) stroke(e)
}
ink.onlostpointercapture = () => {
  pointer = undefined
  lastPoint = undefined
}
new ResizeObserver(() => flow(links, result, focus)).observe(links)

function choices(list: Sample[]) {
  el('choices').replaceChildren()
  for (const [kind, title] of [
    ['clear', 'Clear examples'],
    ['close', 'Close calls'],
    ['miss', 'Missed digits'],
  ]) {
    const heading = document.createElement('h3')
    heading.textContent = title
    const group = document.createElement('div')
    group.className = 'examples'
    for (const example of list.filter((s) => s.kind === kind)) {
      const btn = document.createElement('button')
      const canvas = document.createElement('canvas')
      canvas.width = canvas.height = 84
      paint(canvas, decode(example), false)
      btn.title = 'MNIST test image ' + example.index + ' · Label ' + example.label
      btn.setAttribute('aria-label', title + ', digit ' + example.label)
      btn.append(canvas, String(example.label))
      btn.onclick = () => {
        save()
        tool(false)
        original = example
        pixels = decode(example)
        samples.close()
        render()
      }
      group.append(btn)
    }
    el('choices').append(heading, group)
  }
}

button('examples').onclick = () => {
  stop()
  samples.showModal()
}
for (const modal of [guide, samples]) {
  modal.querySelector<HTMLButtonElement>('.close')!.onclick = () => modal.close()
  modal.onclick = (e) => {
    const r = modal.getBoundingClientRect()
    if (
      e.target === modal &&
      (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
    )
      modal.close()
  }
}
button('networkInfo').onclick = button('guideButton').onclick = () => {
  stop()
  guide.showModal()
}

function fail(retry: () => void) {
  el('failure').hidden = false
  button('retry').onclick = () => {
    el('failure').hidden = true
    retry()
  }
}
let navigation = 0
async function navigate() {
  const id = ++navigation
  stop()
  const bench = location.hash === '#benchmarks'
  const show = bench ? 'bench' : 'lab'
  const target = el(show)
  el('lab').hidden = el('bench').hidden = true
  el('failure').hidden = true
  el('loading').hidden = false
  el('loading').textContent = bench ? 'Loading benchmark results…' : 'Loading the trained network…'
  document.title = bench ? 'DigitLab · Benchmarks' : 'DigitLab · Handwriting recognition'
  el(bench ? 'labLink' : 'benchLink').removeAttribute('aria-current')
  el(bench ? 'benchLink' : 'labLink').setAttribute('aria-current', 'page')
  try {
    if (bench && !benchReady) {
      const { benchmarks } = await import('./benchmarks')
      await benchmarks(target)
      benchReady = true
    } else if (!bench && !ready) {
      training = await json<Training>('training')
      if (id !== navigation) return
      const sample = training.samples.find((s) => s.label === 8 && s.kind === 'close')!
      original = sample
      pixels = decode(sample)
      choices(training.samples)
      slider.max = String(training.history.length - 1)
      el('params').textContent = fmt(training.parameters)
      el('marks').replaceChildren(...training.history.map(() => document.createElement('span')))
      await seek(training.history.length - 1)
      ready = true
    }
    if (id !== navigation) return
    target.hidden = false
    if (!bench) render()
  } catch {
    if (id === navigation) fail(navigate)
  } finally {
    if (id === navigation) el('loading').hidden = true
  }
}
window.addEventListener('hashchange', () => {
  window.scrollTo(0, 0)
  void navigate()
})
void navigate()
