export const el = <T extends HTMLElement = HTMLElement>(id: string) =>
  document.getElementById(id) as T
export const text = (id: string, v: string) => {
  const a = el(id)
  if (a.textContent !== v) a.textContent = v
}
export const select = (id: string) => el<HTMLSelectElement>(id)
export const input = (id: string) => el<HTMLInputElement>(id)
export const fmt = (v: number) =>
  Math.abs(v) < 0.001 && v !== 0 ? v.toExponential(2) : v.toFixed(4)
export const clock = (sec: number) => {
  const t = Math.round(100 * sec)
  return [Math.floor(t / 6000), Math.floor(t / 100) % 60, t % 100]
    .map((v) => String(v).padStart(2, '0'))
    .join(':')
    .replace(/:(\d\d)$/, '.$1')
}
export function floorIndex(a: number[], n: number) {
  let l = 0,
    r = a.length
  while (l < r) {
    const i = (l + r) >>> 1
    if (a[i] <= n) l = i + 1
    else r = i
  }
  return l - 1
}
export type Site = {
  id: number
  x: number
  y: number
  radius: number
  volume: number
  slots: number
  concentration: number
}
type Cell = { channel: string; label: string; id: string; cell: string; side: string }
type Change = { tick: number; kind: string; label: string; channels?: string[]; enabled?: boolean }
export type Meta = {
  title: string
  description: string
  run: string
  dt: number
  start: number
  stop: number
  world: {
    physics: { width: number; height: number; radius: number; cell: number; seed: number }
    workers: { id: number; capacity: number }[]
    feeders: Site[]
    nest: { x: number; y: number; radius: number; capacity: number }
    walls: number[][]
  }
  controller: { kind: string; graph?: string }
  backend: string
  release: string
  graph: { neuron_slots: number; pairs: number }
  ports?: {
    inputs: Cell[]
    channels: string[]
    probes: Cell[]
    wedge_basis?: number[][]
    fc_basis?: number[][]
    receptor_count?: number
  }
  coefficients: number[][]
  interventions: Change[]
  ticks: number[]
  shape: number[]
  columns: string[]
  stride: number
  kinds: string[]
  initial: { stocks: number[][]; stored: number[] }
  actions: string[]
  delay: number
  columnsTiming: string
  fieldTicks: number[]
  interval?: number
}

async function unpack(name: string) {
  const part = el('data-' + name)
  if (!part) return new ArrayBuffer(0)
  const raw = atob(part.textContent!)
  part.remove()
  const bytes = new Uint8Array(raw.length)
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i)
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
  return await new Response(stream).arrayBuffer()
}

export function layout(m: Meta) {
  const ids = m.world.workers.map((w) => w.id),
    n = ids.length
  const ticks = m.ticks
  const column = Object.fromEntries(m.columns.map((k, i) => [k, i])) as Record<string, number>
  const receptor = m.columns.length
  const activity = receptor + (m.ports?.channels.length || 0)
  const raw = activity + (m.ports?.probes.length || 0)
  return { m, ids, n, ticks, column, receptor, activity, raw }
}

export type Data = ReturnType<typeof layout> & {
  value: (i: number, w: number, k: string | number) => number
  grid: (index: number) => Uint8Array
  inventory: Float64Array[]
  maxima: number[]
  history: number[][][]
  liveTravel?: Float64Array[]
}

// A suspended tab may skip seconds of activity. Don't invent a path across
// walls or draw an uninterrupted neural trace when samples are missing.
export function gap(m: Meta, i: number) {
  return (
    m.interval !== undefined &&
    i > 0 &&
    m.ticks[i] - m.ticks[i - 1] > Math.max(0.25 / m.dt, m.interval)
  )
}

export async function recording(m: Meta): Promise<Data> {
  const frames = new Float32Array(await unpack('frames'))
  const field = new Uint8Array(await unpack('field'))
  const flux = new Float64Array(await unpack('flux'))
  const base = layout(m)
  const { ids, n, ticks, column } = base
  const value = (i: number, w: number, k: string | number) => {
    const attr = typeof k === 'number' ? k : column[k]
    return frames[(i * n + w) * m.stride + attr]
  }
  if (
    frames.length !== ticks.length * n * m.stride ||
    field.length !== m.fieldTicks.length * m.shape[0] * m.shape[1]
  )
    throw new Error('Recording dimensions disagree')
  // Only past transactions count. The intervention at boundary t is first visible in t+1.
  const stock = m.initial.stocks.map((x) => x.slice())
  const bySource = new Map(m.world.feeders.map((s, i) => [s.id, i]))
  stock.unshift(m.initial.stored.slice())
  const history = ids.map(() => [] as number[][])
  const byWorker = new Map(ids.map((id, i) => [id, i]))
  const inventory = ticks.map((_, i) => new Float64Array(stock.length * 2))
  const maxima = stock.map((x) => x[0])
  function deal(worker: number, other: number, tick: number, kind: number, v: number, s: number) {
    const who = byWorker.get(worker)
    if (who === undefined) return
    history[who].push([tick, kind, other, v, s])
  }
  let q = 0
  ticks.forEach((tick, i) => {
    while (q < flux.length) {
      const t = flux[q],
        k = flux[q + 1],
        kind = m.kinds[k],
        w = flux[q + 2],
        other = flux[q + 3],
        v = flux[q + 4],
        s = flux[q + 5]
      const at = t + Number(['discard', 'replace', 'supply', 'consume'].includes(kind))
      if (at > tick) break
      q += 6
      if (kind === 'transfer') {
        deal(w, other, t, k, -v, -s)
        deal(other, w, t, k, v, s)
        continue
      }
      const home = kind === 'store' || kind === 'consume'
      const index = home ? 0 : bySource.get(other)! + 1
      const sign = ['discard', 'drink', 'consume'].includes(kind) ? -1 : 1
      stock[index][0] += v * sign
      stock[index][1] += s * sign
      if (w >= 0) deal(w, other, t, k, -v * sign, -s * sign)
      maxima[index] = Math.max(maxima[index], stock[index][0])
    }
    stock.forEach(([v, s], j) => {
      inventory[i][2 * j] = Math.max(0, v)
      inventory[i][2 * j + 1] = Math.max(0, s)
    })
  })
  maxima[0] = m.world.nest.capacity
  const size = m.shape[0] * m.shape[1]
  return {
    ...base,
    value,
    grid: (i) => field.subarray(i * size, (i + 1) * size),
    history,
    inventory,
    maxima,
  }
}
