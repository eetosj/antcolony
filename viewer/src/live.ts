import { type Data, type Meta, layout, el, text, select, gap } from './data'

// One outstanding sample per tab. Keep at most 20 simulated seconds, or less
// when large fields and probe arrays would exceed the display memory budget.
export class Live {
  readonly data: Data
  private samples: Float32Array[] = []
  private grids: Uint8Array[] = []
  private socket!: WebSocket
  private received = 0
  private lastTick = 0
  private lastTime = 0
  private status = 0
  private speed = 1
  changed = () => {}

  constructor(m: Meta) {
    const base = layout(m)
    const { column } = base
    this.data = {
      ...base,
      inventory: [],
      maxima: [m.world.nest.capacity, ...m.initial.stocks.map((s) => s[0])],
      history: [],
      liveTravel: [],
      value: (i, w, k) => this.samples[i][w * m.stride + (typeof k === 'number' ? k : column[k])],
      grid: (i) => this.grids[i],
    }
  }

  get running() {
    return this.status === 1
  }
  get rate() {
    return this.speed
  }

  private append(buffer: ArrayBuffer) {
    const { m, n, ticks, inventory, maxima, liveTravel, value } = this.data
    const header = new DataView(buffer)
    const t = header.getFloat64(0, true)
    const field = header.getFloat64(8, true)
    this.speed = header.getFloat64(16, true)
    this.status = header.getUint32(24, true)
    const seq = header.getUint32(28, true)
    const stockSize = 2 * maxima.length
    const count = n * m.stride
    const offset = 32 + 8 * stockSize
    const size = m.shape[0] * m.shape[1]
    if (
      buffer.byteLength !== offset + count * 4 + size ||
      field > t ||
      t > m.stop ||
      t < (ticks.at(-1) ?? 0)
    )
      throw new Error('Invalid live sample')
    if (seq === this.received) return // Pause or speed acknowledgement only.
    this.received = seq
    ticks.push(t)
    const stock = new Float64Array(buffer, 32, stockSize)
    inventory.push(stock)
    for (let j = 1; j < maxima.length; j++) maxima[j] = Math.max(maxima[j], stock[j * 2])
    this.samples.push(new Float32Array(buffer, offset, count))
    if (m.fieldTicks.at(-1) !== field) {
      m.fieldTicks.push(field)
      this.grids.push(new Uint8Array(buffer, offset + count * 4))
    }
    const i = ticks.length - 1
    const distance = new Float64Array(n)
    if (i > 0 && !gap(m, i)) {
      for (let w = 0; w < n; w++) {
        const dx = value(i, w, 'x') - value(i - 1, w, 'x')
        const dy = value(i, w, 'y') - value(i - 1, w, 'y')
        distance[w] = liveTravel![i - 1][w] + Math.hypot(dx, dy)
      }
    }
    liveTravel!.push(distance)
    const limit = Math.max(2, Math.min(500, Math.floor((48 * 1024 ** 2) / buffer.byteLength)))
    while (ticks.length > 2 && (ticks.length > limit || (t - ticks[0]) * m.dt > 20)) {
      ticks.shift()
      this.samples.shift()
      inventory.shift()
      liveTravel!.shift()
    }
    while (m.fieldTicks.length > 1 && m.fieldTicks[1] <= ticks[0]) {
      this.grids.shift()
      m.fieldTicks.shift()
    }
    const now = performance.now()
    if (this.lastTime && now - this.lastTime >= 650 && this.running) {
      text(
        'wallRate',
        (((t - this.lastTick) * m.dt * 1000) / (now - this.lastTime)).toFixed(2) + '×',
      )
      this.lastTime = 0
    }
    if (!this.lastTime || !this.running) {
      this.lastTime = now
      this.lastTick = t
    }
  }

  private controls(connected: boolean) {
    const terminal = this.status >= 2
    const state =
      connected || this.status === 3
        ? ['Paused', 'Running', 'Saving', 'Saved'][this.status]
        : 'Reconnecting'
    text('liveState', state)
    document.body.dataset.state = state
    for (const id of ['play', 'speed', 'next']) {
      el<HTMLButtonElement>(id).disabled = !connected || terminal
    }
    el<HTMLButtonElement>('next').disabled ||= this.running
    select('speed').value = this.speed ? String(this.speed) : 'max'
    el('replayLink').hidden = this.status !== 3 || !connected
    if (!this.running || !connected) {
      text('wallRate', '—')
      this.lastTime = 0
    }
  }

  send(message: string) {
    if (this.socket.readyState === WebSocket.OPEN && this.status < 2) this.socket.send(message)
  }

  async connect() {
    return new Promise<Data>((resolve, reject) => {
      const open = () => {
        const address = new URL('stream', location.href)
        address.protocol = 'ws:'
        const socket = (this.socket = new WebSocket(address))
        socket.binaryType = 'arraybuffer'
        socket.onmessage = ({ data }) => {
          try {
            this.append(data)
            this.controls(true)
            resolve(this.data)
            this.changed()
            // In a background tab rAF will stop. The server keeps only its newest sample.
            requestAnimationFrame(() => {
              if (socket.readyState === WebSocket.OPEN) socket.send('next')
            })
          } catch (e) {
            socket.onclose = null
            socket.close()
            reject(e)
            text('loading', 'Could not display simulation data.')
            el('loading').hidden = false
            console.error(e)
          }
        }
        socket.onclose = (event) => {
          this.controls(false)
          if (this.status === 3 || event.reason === 'saved' || event.reason === 'stopped') {
            const saved = this.status === 3 || event.reason === 'saved'
            text('liveState', saved ? 'Saved' : 'Stopped')
            document.body.dataset.state = saved ? 'Saved' : 'Stopped'
            text(
              'renderer',
              saved
                ? 'Server closed. Open the saved archive from the terminal.'
                : 'Run stopped before the archive was saved.',
            )
            return
          }
          if (!this.received) text('loading', 'Waiting for the local simulation…')
          window.setTimeout(open, 1200)
        }
      }
      open()
    })
  }
}

// Instantaneous counts are observations. A worker can belong to multiple groups.
export function census(d: Data, i: number) {
  let loaded = 0,
    drinking = 0,
    waiting = 0,
    moving = 0
  for (let w = 0; w < d.n; w++) {
    if (d.value(i, w, 'volume') > 1e-7) loaded++
    if (d.value(i, w, 'speed') >= 2) moving++
    if (d.value(i, w, 'intake') > 0) drinking++
    if (d.value(i, w, 'waiting')) waiting++
  }
  for (const [key, count] of Object.entries({ loaded, drinking, waiting, moving })) {
    text(key, String(count))
    el(key + 'Bar').style.width = (100 * count) / d.n + '%'
  }
}
