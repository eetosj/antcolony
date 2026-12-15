import { type Data, el, floorIndex, gap, input, text } from './data'
import { ants, type Body } from './ants'

const tau = Math.PI * 2
const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi)
function canvas(id: string) {
  return el<HTMLCanvasElement>(id)
}
export function arena(d: Data, choose: (i: number) => void, redraw: () => void) {
  const { m, ids, value, n, ticks } = d
  const { physics: p, feeders, nest, walls } = m.world
  const base = canvas('ground'),
    top = canvas('ants'),
    g = base.getContext('2d')!,
    sprites = ants(top)
  const surface = document.createElement('canvas')
  const [rows, cols] = m.shape
  surface.width = cols
  surface.height = rows
  const plane = surface.getContext('2d')!,
    colour = plane.createImageData(cols, rows)
  const traffic = document.createElement('canvas'),
    traces = traffic.getContext('2d')!
  const density = Math.min(8, 1600 / Math.max(p.width, p.height))
  traffic.width = Math.ceil(p.width * density)
  traffic.height = Math.ceil(p.height * density)
  traces.setTransform(density, 0, 0, -density, 0, traffic.height)
  let center: [number, number] | null = null
  let camera = { x: 0, y: 0, scale: 1 }
  function follow() {
    center = null
    el('follow').setAttribute('aria-pressed', 'true')
  }
  function pan(x: number, y: number) {
    center = [x, y]
    el('follow').setAttribute('aria-pressed', 'false')
  }
  let width = 1,
    height = 1,
    ratio = 1,
    previous = -1,
    until = ticks[0]
  let bodies: Body[] = []
  let layer = 'field',
    zoom = 1
  const travel = new Float32Array(ticks.length * n)
  for (let i = 1; i < ticks.length; ++i) {
    for (let w = 0; w < n; ++w) {
      const dx = value(i, w, 'x') - value(i - 1, w, 'x'),
        dy = value(i, w, 'y') - value(i - 1, w, 'y')
      travel[i * n + w] = travel[(i - 1) * n + w] + Math.hypot(dx, dy)
    }
  }
  function resize() {
    width = base.clientWidth
    height = base.clientHeight
    ratio = Math.min(3, window.devicePixelRatio || 1)
    for (const c of [base, top]) {
      c.width = Math.round(width * ratio)
      c.height = Math.round(height * ratio)
    }
    g.setTransform(ratio, 0, 0, ratio, 0, 0)
  }
  function layerMode(name: string) {
    layer = name
    for (const k of ['none', 'field', 'traffic'])
      el(k).setAttribute('aria-pressed', String(k === layer))
    el('layerLegend').hidden = layer === 'none'
    el('layerLegend').querySelector('i')!.className =
      layer === 'field' ? 'dot field' : 'dot traffic'
    text('layerText', layer === 'field' ? 'Concentration' : 'Past traffic')
  }
  function zoomBy(factor: number) {
    zoom = factor === 0 ? 1 : clamp(zoom * factor, 1, 8)
    if (zoom === 1) follow()
    top.classList.toggle('zoomed', zoom > 1)
    el<HTMLButtonElement>('follow').disabled = zoom === 1
    text('fit', zoom + '×')
    el<HTMLButtonElement>('out').disabled = zoom === 1
    el<HTMLButtonElement>('in').disabled = zoom >= 8
  }
  function trail(i: number) {
    if (ticks[i] < until) {
      traces.clearRect(0, 0, p.width + 1, p.height + 1)
      until = ticks[0]
    }
    traces.lineWidth = 0.85
    traces.lineCap = 'round'
    traces.strokeStyle = 'rgba(129,56,145,.13)'
    let index = Math.max(0, floorIndex(ticks, until))
    while (index < i) {
      if (gap(m, index + 1)) {
        until = ticks[++index]
        continue
      }
      for (let w = 0; w < n; w++) {
        traces.beginPath()
        traces.moveTo(value(index, w, 'x'), value(index, w, 'y'))
        traces.lineTo(value(index + 1, w, 'x'), value(index + 1, w, 'y'))
        traces.stroke()
      }
      until = ticks[++index]
    }
  }
  function raster(k: number) {
    if (m.fieldTicks[k] === previous) return
    const grid = d.grid(k)
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        const c = grid[y * cols + x]
        const off = ((rows - 1 - y) * cols + x) * 4
        colour.data[off] = 45
        colour.data[off + 1] = 181 - 0.19 * c
        colour.data[off + 2] = 215 - 0.1 * c
        colour.data[off + 3] = Math.round(0.88 * c)
      }
    }
    plane.putImageData(colour, 0, 0)
    previous = m.fieldTicks[k]
  }
  function dot(x: number, y: number, r: number, fill: string, border?: string, weight = 1) {
    g.beginPath()
    g.arc(x, y, r, 0, tau)
    g.fillStyle = fill
    g.fill()
    if (border) {
      g.lineWidth = weight
      g.strokeStyle = border
      g.stroke()
    }
  }
  function tag(x: number, y: number, label: string, ink: string, bg: string) {
    g.font = '600 11px system-ui'
    const size = g.measureText(label).width + 14
    x = clamp(x, size / 2 + 4, width - size / 2 - 4)
    y = clamp(y, 13, height - 13)
    g.fillStyle = bg
    g.beginPath()
    g.roundRect(x - size / 2, y - 10, size, 20, 6)
    g.fill()
    g.fillStyle = ink
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    g.fillText(label, x, y)
  }
  function draw(i: number, alpha: number, worker: number) {
    // A hidden or newly mounted document may report an empty layout.
    if (width < 32 || height < 80) return
    const small = width < 570
    const margin = small ? 12 : 24
    const scale =
      zoom * Math.min((width - 2 * margin) / p.width, (height - (small ? 76 : 60)) / p.height)
    const w = p.width * scale,
      h = p.height * scale
    const next = Math.min(i + 1, ticks.length - 1)
    const lerp = (a: number, b: number) => a + (b - a) * alpha
    const at = (j: number, k: string) => lerp(value(i, j, k), value(next, j, k))
    const offset = (length: number, box: number, pos: number) =>
      length <= box
        ? (box - length) / 2
        : clamp(box / 2 - pos * scale, box - length - margin, margin)
    const x0 = offset(w, width, center?.[0] ?? at(worker, 'x')),
      y0 = offset(h, height, center?.[1] ?? p.height - at(worker, 'y'))
    camera = { x: (width / 2 - x0) / scale, y: (height / 2 - y0) / scale, scale }
    const X = (x: number) => x0 + x * scale,
      Y = (y: number) => y0 + h - y * scale
    g.clearRect(0, 0, width, height)
    g.lineWidth = 1
    g.strokeStyle = '#bcbfae'
    g.fillStyle = '#fbf8eb'
    g.fillRect(x0, y0, w, h)
    g.strokeRect(x0, y0, w, h)
    // Scale grid and compact origin marks remain outside the controller.
    g.fillStyle = '#8a93855e'
    const every = scale > 14 ? 2 : scale < 3 ? 10 : 5
    for (let x = every; x < p.width; x += every)
      for (let y = every; y < p.height; y += every) {
        g.fillRect(X(x) - 0.7, Y(y) - 0.7, 1.4, 1.4)
      }
    g.save()
    g.beginPath()
    g.rect(x0, y0, w, h)
    g.clip()
    const frame = floorIndex(m.fieldTicks, ticks[i])
    if (d.liveTravel || layer === 'traffic') trail(i)
    if (layer === 'field' && frame >= 0) {
      raster(frame)
      g.imageSmoothingEnabled = false
      g.drawImage(surface, x0, Y(rows * p.cell), cols * p.cell * scale, rows * p.cell * scale)
      g.imageSmoothingEnabled = true
    } else if (layer === 'traffic') {
      g.drawImage(traffic, x0, y0, w, h)
    }
    text(
      'fieldTime',
      layer === 'field' && frame >= 0
        ? 'Field at ' + (m.fieldTicks[frame] * m.dt).toFixed(2) + ' s'
        : '',
    )
    g.lineJoin = g.lineCap = 'round'
    for (const [x, y, a, b] of walls) {
      g.lineWidth = Math.max(2.5, scale * 0.65)
      g.strokeStyle = '#616b5e'
      g.beginPath()
      g.moveTo(X(x), Y(y))
      g.lineTo(X(a), Y(b))
      g.stroke()
    }
    if (nest.radius) {
      const x = X(nest.x),
        y = Y(nest.y),
        r = nest.radius * scale
      dot(x, y, r, '#c4e1cebb', '#2b805f', 1.3)
      g.setLineDash([3, 3])
      dot(x, y, r * 0.79, '#85c5a864', '#428467')
      g.setLineDash([])
    }
    const stocks = d.inventory[i]
    for (const [j, src] of feeders.entries()) {
      const x = X(src.x),
        y = Y(src.y),
        r = src.radius * scale
      const pct = stocks[2 * (j + 1)] / Math.max(1e-12, d.maxima[j + 1])
      dot(x, y, r, '#f8eace', '#b66824', 1.5)
      dot(x, y, 0.79 * r * Math.sqrt(pct), '#e89943')
      if (r > 13 && pct > 0.4) dot(x - 0.26 * r, y - 0.26 * r, 0.12 * r, '#fffffb9c')
    }
    const loaded = (a: number) => value(a, worker, 'volume') > 1e-7
    if (input('path').checked) {
      g.lineWidth = clamp(scale * 0.43, 1.7, 5)
      let full = loaded(0)
      function colour() {
        g.strokeStyle = full ? '#bc5b1dca' : '#147659bb'
        g.beginPath()
      }
      colour()
      g.moveTo(X(value(0, worker, 'x')), Y(value(0, worker, 'y')))
      for (let j = 1; j <= i; j++) {
        const x = X(value(j, worker, 'x')),
          y = Y(value(j, worker, 'y'))
        if (gap(m, j)) g.moveTo(x, y)
        else g.lineTo(x, y)
        if (loaded(j) !== full) {
          g.stroke()
          full = !full
          colour()
          g.moveTo(x, y)
        }
      }
      g.lineTo(X(at(worker, 'x')), Y(at(worker, 'y')))
      g.stroke()
    }
    g.restore()
    function location(x: number, y: number, r: number, label: string, home: boolean) {
      const x1 = X(x),
        y1 = Y(y)
      if (x1 < -10 || y1 < -10 || x1 > width + 10 || y1 > height + 10) return
      const dy = Math.max(25, r * scale + 16)
      const cy = y1 - dy < 12 ? y1 + dy : y1 - dy
      tag(x1, cy, label, home ? '#14523a' : '#834617', home ? '#d3eadc' : '#fae2bb')
    }
    if (nest.radius) location(nest.x, nest.y, nest.radius, 'Nest', true)
    feeders.forEach((s) => location(s.x, s.y, s.radius, (small ? 'F' : 'Feeder ') + s.id, false))
    bodies = ids.map((_, j) => {
      const a = value(i, j, 'angle'),
        b = value(next, j, 'angle')
      const rotation = a + alpha * Math.atan2(Math.sin(b - a), Math.cos(b - a))
      const step = (k: number) => (d.liveTravel ? d.liveTravel[k][j] : travel[k * n + j])
      const phase = Math.floor(lerp(step(i), step(next)) * 3.6) % 8
      const bodySize = clamp(scale * 5.1, n > 20 ? 11 : 16, 112)
      return {
        x: X(at(j, 'x')),
        y: Y(at(j, 'y')),
        angle: rotation,
        phase,
        loaded: value(i, j, 'volume') > 1e-7,
        size: bodySize,
      }
    })
    const b = bodies[worker]
    const halo = b.size * 0.54 + 3
    dot(b.x, b.y, halo, '#faf7de60', '#fffdfa', 4)
    dot(b.x, b.y, halo, 'transparent', '#00694f', 1.8)
    // Pin the selected ID on the side with room, away from site labels.
    const tx = b.x + (b.x + halo + 45 > width ? -1 : 1) * (halo + 20)
    if (b.x >= 0 && b.x <= width && b.y >= 0 && b.y <= height)
      tag(tx, b.y + halo * 0.7, '#' + ids[worker], 'white', '#00694f')
    if (x0 > 2 && y0 >= 24) {
      const bar = scale < 5 ? 20 : scale < 12 ? 10 : 5
      const x = x0,
        y = y0 - 11
      g.strokeStyle = '#617168'
      g.lineWidth = 1.2
      g.beginPath()
      g.moveTo(x, y - 3)
      g.lineTo(x, y)
      g.lineTo(x + bar * scale, y)
      g.lineTo(x + bar * scale, y - 3)
      g.stroke()
      g.fillStyle = '#617168'
      g.textAlign = 'left'
      g.textBaseline = 'middle'
      g.font = '10px monospace'
      g.fillText(bar + ' mm', x + bar * scale + 7, y - 1)
    }
    sprites.draw(bodies, ratio)
  }
  let drag: { id: number; x: number; y: number; cx: number; cy: number } | null = null
  let moved = false
  top.addEventListener('pointerdown', (ev) => {
    if (!ev.isPrimary || ev.button !== 0) return
    moved = false
    if (zoom === 1) return
    top.setPointerCapture(ev.pointerId)
    drag = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, cx: camera.x, cy: camera.y }
  })
  top.addEventListener('pointermove', (ev) => {
    if (!drag || drag.id !== ev.pointerId) return
    const dx = ev.clientX - drag.x,
      dy = ev.clientY - drag.y
    if (!moved && Math.hypot(dx, dy) < 4) return
    moved = true
    pan(drag.cx - dx / camera.scale, drag.cy - dy / camera.scale)
    redraw()
  })
  top.addEventListener('lostpointercapture', () => {
    drag = null
  })
  top.addEventListener(
    'wheel',
    (ev) => {
      if (ev.ctrlKey || ev.metaKey) return
      ev.preventDefault()
      const before = zoom
      zoomBy(ev.deltaY < 0 ? 2 : 0.5)
      if (zoom !== before && zoom > 1) {
        const delta = (1 - before / zoom) / camera.scale
        pan(
          camera.x + (ev.offsetX - width / 2) * delta,
          camera.y + (ev.offsetY - height / 2) * delta,
        )
      }
      redraw()
    },
    { passive: false },
  )
  top.addEventListener('click', (ev) => {
    if (moved) return
    const candidates = bodies
      .map((b, j) => ({ j, dist: Math.hypot(ev.offsetX - b.x, ev.offsetY - b.y), r: b.size }))
      .filter((c) => c.dist <= Math.max(15, c.r * 0.55))
      .sort((a, b) => a.dist - b.dist)
    if (candidates.length) choose(candidates[0].j)
  })
  resize()
  zoomBy(0)
  layerMode(m.fieldTicks.length ? 'field' : 'none')
  el<HTMLButtonElement>('field').disabled = !m.fieldTicks.length
  return { draw, resize, layerMode, zoomBy, follow, name: sprites.name }
}
