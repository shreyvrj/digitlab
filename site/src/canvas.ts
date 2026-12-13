import type { Result } from './network'

export function paint(canvas: HTMLCanvasElement, pixels: Uint8Array, grid = true) {
  const ctx = canvas.getContext('2d')!
  const unit = canvas.width / 28
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  for (let i = 0; i < 784; i++) {
    const tone = pixels[i] / 255
    if (!tone && !grid) continue
    ctx.fillStyle = tone ? 'rgba(244,247,246,' + Math.max(0.09, tone) + ')' : '#181c20'
    const inset = grid ? 0.75 : 0
    ctx.fillRect(
      (i % 28) * unit + inset,
      Math.floor(i / 28) * unit + inset,
      unit - 2 * inset,
      unit - 2 * inset,
    )
  }
}

// A stroke interpolates between events to keep fast diagonals connected.
// The brush edge is soft enough to produce MNIST-like grayscale pixels.
export function brush(pixels: Uint8Array, from: number[], to: number[], erase: boolean) {
  const dx = to[0] - from[0],
    dy = to[1] - from[1]
  const steps = Math.max(1, Math.ceil(Math.hypot(dx, dy) * 3))
  const radius = erase ? 2.35 : 1.34
  for (let step = 1; step <= steps; step++) {
    const x = from[0] + (dx * step) / steps,
      y = from[1] + (dy * step) / steps
    for (let row = Math.max(0, Math.floor(y - 3)); row <= Math.min(27, y + 3); row++) {
      for (let col = Math.max(0, Math.floor(x - 3)); col <= Math.min(27, x + 3); col++) {
        const distance = Math.hypot(col + 0.5 - x, row + 0.5 - y)
        const ink = Math.round(255 * Math.min(1, Math.max(0, radius + 0.5 - distance)))
        const i = row * 28 + col
        pixels[i] = erase ? Math.min(pixels[i], 255 - ink) : Math.max(pixels[i], ink)
      }
    }
  }
}

export function flow(canvas: HTMLCanvasElement, result: Result | null, focus: number) {
  const width = canvas.clientWidth,
    fullHeight = canvas.clientHeight
  const wide = window.matchMedia('(min-width:901px)').matches
  const height = wide ? fullHeight - 55 : fullHeight
  if (!width || !height) return
  const ratio = Math.min(devicePixelRatio, 3)
  canvas.width = Math.round(width * ratio)
  canvas.height = Math.round(fullHeight * ratio)
  const ctx = canvas.getContext('2d')!
  ctx.scale(ratio, ratio)
  const pitch = Math.min(height / 16, width / 19)
  const x0 = width / 2 - 3.5 * pitch
  const ys = (i: number, n: number) => ((i + 0.5) * height) / n
  const mint = '#77edc3'
  const gray = '#839497'
  function wire(x: number, y: number, endX: number, endY: number, power: number, active: boolean) {
    const t = (endX - x) * 0.46
    ctx.strokeStyle = active ? mint : gray
    ctx.globalAlpha = active ? 0.15 + 0.77 * power : 0.033 + 0.33 * power
    ctx.lineWidth = active ? 0.75 + power * 1.25 : 0.6 + power * 0.7
    ctx.beginPath()
    ctx.moveTo(x, y)
    ctx.bezierCurveTo(x + t, y, endX - t, endY, endX, endY)
    ctx.stroke()
  }
  const peakIn = Math.max(0.001, ...(result?.incoming.map(Math.abs) ?? []))
  const peakOut = Math.max(0.001, ...(result?.outgoing.map(Math.abs) ?? []))
  const peakUnit = Math.max(0.001, ...(result?.hidden ?? []))
  const target = focus >= 0 ? focus : result?.winner
  const buttons = document.querySelectorAll<HTMLButtonElement>('#scores button')
  const top = canvas.getBoundingClientRect().top
  const centers = Array.from(buttons, (button) => {
    const r = button.getBoundingClientRect()
    return r.y + r.height / 2 - top
  })
  const rightY = (i: number) => (wide ? centers[i] : ys(i, 10))
  for (let row = 0; row < 28; row++) {
    const y = ys(row, 28)
    let strength = 0
    for (let group = 0; group < 16; group++) {
      const power = Math.abs(result?.incoming[row * 16 + group] ?? 0) / peakIn
      strength = Math.max(strength, power)
      if (power > 0.035) wire(6, y, x0 - 9, ys(group, 16), power, power > 0.63)
    }
    ctx.globalAlpha = 1
    ctx.fillStyle = strength > 0.45 ? mint : strength > 0.1 ? '#698a83' : '#3a4247'
    ctx.fillRect(2, y - 1.35, 4, 2.7)
  }
  for (const active of [false, true]) {
    for (let d = 0; d < 10; d++) {
      if ((d === target) !== active) continue
      for (let group = 0; group < 16; group++) {
        const power = Math.abs(result?.outgoing[group * 10 + d] ?? 0) / peakOut
        if (power > 0.025) wire(width - x0 + 9, ys(group, 16), width - 7, rightY(d), power, active)
      }
      ctx.globalAlpha = 1
      ctx.fillStyle = active ? mint : '#485158'
      ctx.beginPath()
      ctx.arc(width - 5, rightY(d), active ? 4 : 3, 0, 2 * Math.PI)
      ctx.fill()
    }
  }
  ctx.globalAlpha = 1
  for (let h = 0; h < 128; h++) {
    const v = Math.sqrt((result?.hidden[h] ?? 0) / peakUnit)
    ctx.beginPath()
    ctx.arc(x0 + (h % 8) * pitch, ys(h >> 3, 16), pitch * (0.234 + 0.075 * v), 0, Math.PI * 2)
    ctx.fillStyle =
      v === 0
        ? '#32383d'
        : 'rgb(' +
          Math.round(43 + 82 * v) +
          ',' +
          Math.round(88 + 158 * v) +
          ',' +
          Math.round(82 + 121 * v) +
          ')'
    ctx.fill()
  }
}
