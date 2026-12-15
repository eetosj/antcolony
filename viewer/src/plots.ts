import { type Data, el, floorIndex, gap } from './data'

/** Aggregate min/max per display pixel so a narrow pulse remains visible in long clips. */
export function plot(d: Data, id: string, palette: string[], seek: (i: number) => void) {
  const c = el<HTMLCanvasElement>(id)
  const g = c.getContext('2d')!,
    bg = document.createElement('canvas')
  const ctx = bg.getContext('2d')!
  const { ticks, value } = d
  if (!d.liveTravel)
    c.onclick = (e) =>
      seek(floorIndex(ticks, ticks[0] + ((ticks.at(-1)! - ticks[0]) * e.offsetX) / c.clientWidth))
  let cache = '',
    lo = 0,
    hi = 0
  return (i: number, w: number, cols: (string | number)[]) => {
    if (!c.clientWidth || !c.clientHeight) return
    const start = ticks[0],
      span = ticks.at(-1)! - start || 1
    const width = c.clientWidth,
      height = c.clientHeight,
      ratio = Math.min(3, window.devicePixelRatio || 1)
    const X = (j: number) => 5 + ((width - 10) * (ticks[j] - start)) / span
    const Y = (v: number) => height - 8 - ((height - 16) * (v - lo)) / (hi - lo)
    const key = [w, width, height, ratio, start, span, ...cols].join('-')
    if (cache !== key) {
      if (c.width !== Math.round(width * ratio) || c.height !== Math.round(height * ratio)) {
        c.width = bg.width = Math.round(width * ratio)
        c.height = bg.height = Math.round(height * ratio)
      }
      ctx.resetTransform()
      ctx.clearRect(0, 0, bg.width, bg.height)
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
      ctx.lineWidth = 1
      ctx.strokeStyle = '#e1e5de'
      for (let j = 0; j <= 2; j++) {
        const y = 8 + ((height - 16) * j) / 2
        ctx.beginPath()
        ctx.moveTo(5, y)
        ctx.lineTo(width - 5, y)
        ctx.stroke()
      }
      lo = hi = 0
      for (const col of cols)
        for (let j = 0; j < ticks.length; ++j) {
          const v = value(j, w, col)
          lo = Math.min(lo, v)
          hi = Math.max(hi, v)
        }
      if (hi === lo) hi = lo + 1
      cols.forEach((col, k) => {
        ctx.lineWidth = 1.6
        ctx.strokeStyle = palette[k]
        ctx.lineJoin = 'round'
        ctx.lineCap = 'round'
        ctx.beginPath()
        for (let j = 0; j < ticks.length; ) {
          const x = X(j),
            y = Y(value(j, w, col))
          if (gap(d.m, j)) ctx.moveTo(x, y)
          else ctx.lineTo(x, y)
          let a = y,
            b = y
          ++j
          while (j < ticks.length && X(j) - x < 0.8 && !gap(d.m, j)) {
            const v = Y(value(j, w, col))
            a = Math.min(a, v)
            b = Math.max(b, v)
            ++j
          }
          if (a !== b) {
            ctx.lineTo(x, a)
            ctx.lineTo(x, b)
          }
        }
        ctx.stroke()
      })
      cache = key
    }
    g.setTransform(1, 0, 0, 1, 0, 0)
    g.clearRect(0, 0, c.width, c.height)
    g.drawImage(bg, 0, 0)
    g.setTransform(ratio, 0, 0, ratio, 0, 0)
    g.lineWidth = 1.1
    g.strokeStyle = '#53665a'
    g.beginPath()
    g.moveTo(X(i), 1)
    g.lineTo(X(i), height - 1)
    g.stroke()
    cols.forEach((col, k) => {
      g.fillStyle = palette[k]
      g.strokeStyle = 'white'
      g.lineWidth = 1.4
      g.beginPath()
      g.arc(X(i), Y(value(i, w, col)), 3.6, 0, Math.PI * 2)
      g.fill()
      g.stroke()
    })
  }
}
