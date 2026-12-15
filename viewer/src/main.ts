import { Live, census } from './live'
import { type Meta, recording, el, text, clock, select, input, floorIndex, fmt, gap } from './data'
import { arena } from './arena'
import { plot } from './plots'
import { compass } from './compass'

const tabs = Array.from(document.querySelectorAll<HTMLButtonElement>('[data-tab]'))
function element<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  parent: HTMLElement,
  label = '',
  style = '',
) {
  const child = document.createElement(tag)
  child.textContent = label
  if (style) child.className = style
  parent.append(child)
  return child
}
function option(id: string, label: string, k: number) {
  select(id).add(new Option(label, String(k)))
}
function capitalize(s: string) {
  return s[0].toUpperCase() + s.slice(1)
}
function percentage(v: number) {
  return (100 * Math.min(Math.max(0, v), 1)).toFixed(2) + '%'
}

async function start() {
  const meta = JSON.parse(el('record').textContent!) as Meta
  const live = document.body.dataset.live ? new Live(meta) : null
  if (live) {
    text('title', meta.title)
    text('loading', 'Connecting to simulation…')
    text('mode', 'Live simulation')
    text('usage', 'Space to play or pause · Drag to pan · Scroll to zoom')
    text(
      'guide',
      'The controls set the pace of the running simulation for all tabs. Position is interpolated between samples. Sensor and neural values refer to the displayed tick. The full archive is saved when the run finishes.',
    )
    text(
      'surfaceGuide',
      'Drag to pan while zoomed. Follow locks the camera onto the selected worker. The blue layer shows concentration. The purple layer traces observed traffic since this tab connected. Worker paths and charts retain up to 20 seconds.',
    )
    el('ants').setAttribute('aria-label', 'Live positions. Select a worker or drag to pan.')
    el('speed').setAttribute('aria-label', 'Simulation speed')
    select('speed').add(new Option('Max', 'max'))
    el('next').title = 'Advance to the next sample'
    el('sensors').setAttribute('aria-label', 'Recent antenna readings')
    el('neuron').setAttribute('aria-label', 'Recent cell activity')
    el('traffic').title = 'Traffic observed in this tab'
  }
  const d = live ? await live.connect() : await recording(meta)
  const { m, n, ids, ticks, value } = d
  const { ports } = m
  const { physics: p, workers, nest, feeders } = m.world
  let i = 0,
    w = 0,
    playing = false,
    time = ticks[0],
    last = 0,
    panel = 'overview',
    dirty = true
  let end = ticks.length - 1
  const duration = (live ? m.stop : ticks[end]) * m.dt
  const field = arena(d, choose, draw)
  const sensor = plot(d, 'sensors', ['#2875ac', '#bf661e'], seek)
  const neuron = plot(d, 'neuron', ['#00735a'], seek)
  const direction = compass(d)
  document.title = m.title + (live ? ' · Live simulation' : ' · Colony replay')
  text('title', m.title)
  text(
    'policy',
    ports
      ? (m.controller.graph === 'male' ? 'MaleCNS' : 'FlyWire') + ' · Neural'
      : 'Analytical comparison',
  )
  text('population', n + ' worker' + (n === 1 ? '' : 's'))
  text('rate', (1 / m.dt).toLocaleString() + ' Hz')
  text('runId', 'RUN ' + m.run.slice(0, 8).toUpperCase())
  text('extent', p.width + ' × ' + p.height + ' mm')
  text(
    'renderer',
    live
      ? field.name + ' · ' + m.backend + ' · Recording to disk'
      : 'Recorded playback · ' + field.name + ' · ' + ticks.length.toLocaleString() + ' samples',
  )
  text('description', m.description)
  text(
    'details',
    [
      m.release || 'Local analytical comparison',
      ...(ports
        ? [
            m.graph.neuron_slots.toLocaleString() + ' neuron slots per worker',
            m.graph.pairs.toLocaleString() + ' directed pairs',
          ]
        : []),
      m.backend + ' · seed ' + p.seed + ' · ' + p.radius + ' mm body radius',
      'Run ' + m.run,
      'Ticks ' +
        (live ? m.start : ticks[0]) +
        '–' +
        (live ? m.stop : ticks[end]) +
        ' · ' +
        m.dt +
        ' s per update',
    ].join('\n'),
  )
  text(
    'notice',
    m.columnsTiming +
      ' ' +
      (ports
        ? 'Measured fly connectivity with a fitted motor readout. Individual behavior has not been validated as ant navigation.'
        : 'This analytical comparison uses local equations and contains no neural activity.'),
  )
  el('about').onclick = () => el<HTMLDialogElement>('info').showModal()
  el('close').onclick = () => el<HTMLDialogElement>('info').close()
  el('nestLegend').hidden = nest.radius === 0
  el('foodLegend').hidden = !feeders.length
  el('neuronPanel').hidden = !ports
  if (direction) {
    text('policy', 'MaleCNS · Neural compass')
    text('driveLabel', 'Receptors and internal drives')
  }
  tabs[1].hidden = !ports
  tabs[2].hidden = !!live
  text('length', clock(duration))
  input('seek').max = String(end)
  ids.forEach((id, j) => option('worker', 'Worker #' + id, j))
  ports?.probes.forEach((cell, j) => option('probe', cell.label, j))
  if (ports) {
    select('probe').value = String(
      Math.max(
        0,
        ports.probes.findIndex((c) => c.label === 'DNa02_L'),
      ),
    )
    const groups = ports.channels.map((k) => {
      const cells = ports.inputs.filter((c) => c.channel === k)
      return k + ' · ' + cells[0].cell + '\n' + cells.map((c) => c.id).join(', ')
    })
    text('cells', groups.join('\n\n'))
  }
  const commands = m.actions.map((k, j) => {
    option('action', capitalize(k), j)
    const row = element('div', el('actions'), '', 'meter ' + k)
    element('span', row, capitalize(k))
    const b = element('b', element('div', row, '', 'track'))
    return { b, out: element('output', row) }
  })
  select('action').value = String(m.actions.indexOf('turn'))
  const stocks = ['Nest', ...feeders.map((s) => 'Feeder ' + s.id)].map((s, j) => {
    const row = element('div', el('resources'), '', 'stock')
    if (j === 0 && !nest.radius) row.hidden = true
    element('span', row, s)
    const out = element('output', row)
    const b = element('b', element('div', row, '', 'track'))
    if (j) b.style.background = '#d78a3b'
    return { out, b }
  })
  if (!nest.radius && !feeders.length) text('resources', 'No sinks or sources')
  const changes = [] as { tick: number; button: HTMLButtonElement }[]
  const seen = new Set<string>()
  for (const e of live ? [] : m.interventions) {
    const key = e.tick + ' ' + e.label
    if (seen.has(key) || e.tick < m.start || e.tick >= ticks[end]) continue
    seen.add(key)
    const button = element('button', el('changes'), '', 'event')
    element('time', button, clock(e.tick * m.dt))
    element('span', button, e.label)
    button.disabled = e.tick < ticks[0] - Math.max(1, (ticks[1] ?? ticks[0]) - ticks[0])
    button.onclick = () => seek(floorIndex(ticks, e.tick) + 1)
    changes.push({ tick: e.tick, button })
    if (e.tick > ticks[0])
      element('i', el('markers')).style.left = percentage(
        (e.tick - ticks[0]) / (ticks[end] - ticks[0]),
      )
  }
  if (!live && direction && n === 1) {
    // Sampled physical events provide shortcuts for long recordings.
    // They never feed back into the worker or alter stored observations.
    text('scheduleTitle', 'Trip timeline')
    const drink = ticks.findIndex((_, j) => value(j, 0, 'intake') > 0)
    const store = ticks.findIndex((_, j) => value(j, 0, 'exchange') < 0 && value(j, 0, 'nest') > 0)
    let turn = -1
    for (let j = Math.max(0, drink); j < (store < 0 ? ticks.length : store); j++) {
      if (value(j, 0, 'intake') <= 0) continue
      if (turn < 0 || Math.abs(value(j, 0, 'turn')) > Math.abs(value(turn, 0, 'turn'))) turn = j
    }
    for (const [label, j] of [
      ['First drink', drink],
      ['Peak turn while drinking', turn],
      ['First unload', store],
    ] as const) {
      if (j < 0) continue
      const button = element('button', el('changes'), '', 'event')
      element('time', button, clock(ticks[j] * m.dt))
      element('span', button, label)
      button.onclick = () => seek(j)
      changes.push({ tick: ticks[j] - 1, button })
      if (end > 0)
        element('i', el('markers')).style.left = percentage(
          (ticks[j] - ticks[0]) / (ticks[end] - ticks[0]),
        )
    }
    changes.sort((a, b) => a.tick - b.tick)
    for (const change of changes) el('changes').append(change.button)
  }
  if (!changes.length) text('changes', 'No scheduled changes')

  function readout() {
    if (!ports) return
    const a = Number(select('action').value)
    const k = m.actions[a],
      tick = ticks[i],
      from = tick - 1 - m.delay
    text(
      'decode',
      capitalize(k) +
        ' · ' +
        fmt(value(i, w, d.raw + a)) +
        ' → ' +
        fmt(value(i, w, k)) +
        ' bounded',
    )
    text(
      'timing',
      (from < 0 ? 'Delay queue empty' : 'Receptors driven from boundary ' + from) +
        (direction ? '. Internal drives use local motion and private activity' : '') +
        '. Contributions below equal activity × gain, after any motor cuts.',
    )
    const active = new Map<string, boolean>()
    for (const e of m.interventions) {
      if (e.tick >= tick) break
      if (e.kind === 'motor')
        for (const name of e.channels ?? ports.probes.map((c) => c.label))
          active.set(name, e.enabled!)
    }
    const items = m.coefficients
      .map((weights, j) => {
        const cell = ports.probes[j],
          rate = value(i, w, d.activity + j)
        const muted = active.get(cell.label) === false
        return { cell, rate, gain: weights[a], muted, term: muted ? 0 : rate * weights[a] }
      })
      .sort((a, b) => Math.abs(b.term) - Math.abs(a.term))
    const terms = el('terms')
    terms.replaceChildren()
    for (const v of items) {
      const row = element('div', terms)
      const name = element('span', row, v.cell.label)
      element('br', name)
      element('small', name, v.cell.id)
      const right = element('span', row, v.muted ? 'Muted' : fmt(v.term))
      right.style.textAlign = 'right'
      element('br', right)
      element('small', right, v.rate.toExponential(2) + ' × ' + v.gain.toPrecision(3))
    }
    const drives = el('drives')
    drives.replaceChildren()
    ports.channels.forEach((name, j) => {
      const row = element('div', drives)
      element('span', row, name)
      element('small', row, ports.inputs.find((c) => c.channel === name)!.cell)
      element('span', row, fmt(value(i, w, d.receptor + j)))
    })
  }
  function transfers() {
    const log = el('history')
    const entries = d.history[w]
    let j = entries.length - 1
    while (j >= 0 && entries[j][0] > ticks[i]) j--
    log.replaceChildren()
    if (j < 0) {
      element('p', log, 'No transfers yet.', 'muted')
      return
    }
    let shown = 0
    // Collapse consecutive samples of the same exchange into one bout.
    while (j >= 0 && shown < 100) {
      const [stop, k, other, amount, sugar] = entries[j--]
      let t = stop,
        v = amount,
        s = sugar
      while (j >= 0) {
        const r = entries[j]
        if (r[0] !== t - 1 || r[1] !== k || r[2] !== other || Math.sign(r[3]) !== Math.sign(v))
          break
        t = r[0]
        v += r[3]
        s += r[4]
        j--
      }
      const kind = m.kinds[k]
      const label =
        kind === 'store'
          ? 'To nest'
          : kind === 'transfer'
            ? (v < 0 ? 'To #' : 'From #') + other
            : 'Feeder ' + other
      const button = element('button', log, '', 'event')
      element('time', button, clock(t * m.dt))
      element('span', button, label)
      const value = element('span', button, (v > 0 ? '+' : '') + fmt(v) + ' µL', 'volume')
      element('br', value)
      element('small', value, fmt(s) + ' µmol')
      button.title = 'Ticks ' + t + ' to ' + stop
      button.disabled = t < ticks[0] - (ticks[1] !== undefined ? ticks[1] - ticks[0] : 1)
      button.onclick = () => seek(floorIndex(ticks, t - 1) + 1)
      shown++
    }
    if (j >= 0)
      element('p', log, 'Showing 100 latest bouts. Scrub back for earlier transfers.', 'tip')
  }
  function update() {
    const sample = (k: string | number) => value(i, w, k)
    const v = sample('speed'),
      load = sample('volume'),
      turn = sample('turn')
    text('frameLabel', 'Tick ' + ticks[i].toLocaleString())
    text('clock', clock(ticks[i] * m.dt))
    if (live) {
      census(d, i)
      el<HTMLProgressElement>('progress').value = ticks[i] / m.stop
    } else input('seek').value = String(i)
    text(
      'badge',
      sample('intake') > 0
        ? 'Drinking'
        : sample('exchange') !== 0
          ? 'Transferring'
          : sample('waiting')
            ? 'Waiting'
            : v < 2
              ? 'Stationary'
              : load > 1e-7
                ? 'Carrying'
                : 'Moving',
    )
    text('velocity', v.toFixed(1))
    text('cropVal', load.toFixed(4))
    el('crop').querySelector('b')!.style.width = percentage(load / workers[w].capacity)
    text('l', 'L ' + sample('trail_l').toFixed(3))
    text('r', 'R ' + sample('trail_r').toFixed(3))
    text(
      'contact',
      sample('nest')
        ? 'At nest'
        : sample('food')
          ? 'Food contact'
          : sample('wall')
            ? 'At wall'
            : sample('collision')
              ? 'Collision'
              : '',
    )
    text(
      'turnDirection',
      Math.abs(turn) < 0.001 ? 'Straight' : turn > 0 ? 'Turning left' : 'Turning right',
    )
    commands.forEach(({ b, out }, j) => {
      const k = m.actions[j],
        x = sample(k)
      out.value = x.toFixed(3)
      b.style.width = percentage(k === 'turn' ? Math.abs(x) / 2 : x)
      if (k === 'turn') b.style.marginLeft = percentage(0.5 + Math.min(0, x) / 2)
    })
    if (panel === 'overview') {
      direction?.(i, w)
      sensor(i, w, ['trail_l', 'trail_r'])
      if (ports) {
        const index = Number(select('probe').value)
        neuron(i, w, [d.activity + index])
        text('probeId', 'ID ' + ports.probes[index].id)
        text('level', sample(d.activity + index).toExponential(3))
      }
    } else if (panel === 'readout') {
      readout()
    } else {
      transfers()
    }
    stocks.forEach(({ b, out }, j) => {
      const v = d.inventory[i][j * 2],
        s = d.inventory[i][j * 2 + 1]
      out.value = v.toFixed(3) + ' µL · ' + s.toFixed(3) + ' µmol'
      out.style.whiteSpace = 'nowrap'
      b.style.width = percentage(v / Math.max(1e-12, d.maxima[j]))
    })
    const latest = changes.findLast((e) => e.tick < ticks[i])?.tick
    for (const e of changes) e.button.classList.toggle('active', e.tick === latest)
    dirty = false
  }
  function draw() {
    const next = Math.min(i + 1, end)
    field.draw(i, (time - ticks[i]) / (ticks[next] - ticks[i] || 1), w)
    if (dirty) update()
  }
  function choose(j: number) {
    w = j
    field.follow()
    select('worker').value = String(j)
    dirty = true
    el('terms').scrollTop = el('history').scrollTop = 0
    draw()
  }
  function seek(j: number) {
    if (live) return
    play(false)
    i = Math.max(0, Math.min(end, j))
    time = ticks[i]
    dirty = true
    draw()
  }
  function animate(now: number) {
    if (!playing) return
    if (last > 0)
      time = Math.min(
        ticks[end],
        time + ((now - last) * Number(select('speed').value)) / (1000 * m.dt),
      )
    last = now
    const j = floorIndex(ticks, time)
    dirty = dirty || j !== i
    i = j
    draw()
    if (i === end) play(false)
    else frame = requestAnimationFrame(animate)
  }
  let frame = 0
  function indicate(go: boolean) {
    playing = go
    el('play').setAttribute('aria-label', go ? 'Pause' : 'Play')
    el('play')
      .querySelector('path')!
      .setAttribute('d', go ? 'M6 4H9V20H6ZM15 4H18V20H15Z' : 'M6 4L20 12L6 20Z')
  }
  function play(go: boolean) {
    if (live) {
      live.send(go ? 'play' : 'pause')
      return
    }
    cancelAnimationFrame(frame)
    indicate(go)
    if (go) {
      if (i === end) {
        i = 0
        time = ticks[0]
        dirty = true
      }
      last = 0
      frame = requestAnimationFrame(animate)
    }
  }
  if (live) {
    // Animate between two actual poses. A tab that falls behind rejoins
    // the latest interval. It never advances the simulator or extrapolates.
    let arrived = 0,
      span = 0,
      sequence = 0
    function interpolate(now: number) {
      const alpha = span ? Math.max(0, Math.min(1, (now - arrived) / span)) : 1
      if (alpha >= 1) {
        i = end
        time = ticks[i]
        dirty = true
      } else {
        time = ticks[i] + (ticks[end] - ticks[i]) * alpha
        frame = requestAnimationFrame(interpolate)
      }
      draw()
    }
    live.changed = () => {
      cancelAnimationFrame(frame)
      indicate(live.running)
      end = ticks.length - 1
      const now = performance.now()
      const delta = ticks[end] - sequence
      span =
        end && live.running && delta > 0 && !gap(m, end)
          ? Math.min(160, live.rate ? (delta * m.dt * 1000) / live.rate : now - arrived)
          : 0
      sequence = ticks[end]
      arrived = now
      i = span ? end - 1 : end
      time = ticks[i]
      dirty = true
      interpolate(now)
      if (document.body.dataset.state === 'Saved')
        text('renderer', field.name + ' · ' + m.backend + ' · Recording saved')
    }
    select('speed').onchange = () => live.send('speed ' + select('speed').value)
    live.changed()
  }
  for (const tab of tabs) {
    tab.onclick = () => {
      panel = tab.dataset.tab!
      for (const button of tabs) {
        button.setAttribute('aria-pressed', String(tab === button))
        el(button.dataset.tab!).hidden = button !== tab
      }
      dirty = true
      draw()
    }
  }
  for (const mode of ['none', 'field', 'traffic'])
    el(mode).onclick = () => {
      field.layerMode(mode)
      draw()
    }
  for (const [id, factor] of Object.entries({ out: 0.5, fit: 0, in: 2 }))
    el(id).onclick = () => {
      field.zoomBy(factor)
      draw()
    }
  el('follow').onclick = () => {
    field.follow()
    draw()
  }
  input('path').onchange = () => {
    el('loadedLegend').hidden = !input('path').checked
    draw()
  }
  select('worker').onchange = () => choose(Number(select('worker').value))
  for (const k of ['probe', 'action'])
    select(k).onchange = () => {
      dirty = true
      draw()
    }
  input('seek').oninput = () => seek(Number(input('seek').value))
  el('play').onclick = () => play(!playing)
  el('prev').onclick = () => seek(i - 1)
  el('next').onclick = () => (live ? live.send('step') : seek(i + 1))
  document.addEventListener('keydown', (ev) => {
    if (el<HTMLDialogElement>('info').open || ev.ctrlKey || ev.altKey || ev.metaKey) return
    const t = (ev.target as HTMLElement).tagName
    if (['INPUT', 'SELECT', 'SUMMARY'].includes(t)) return
    if (ev.code === 'Space' && t !== 'BUTTON') {
      ev.preventDefault()
      play(!playing)
    }
    if (ev.code === 'ArrowRight' || ev.code === 'ArrowLeft') {
      ev.preventDefault()
      if (live) {
        if (ev.code === 'ArrowRight' && !playing) live.send('step')
      } else seek(i + (ev.code === 'ArrowRight' ? 1 : -1))
    }
  })
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && !live) play(false)
  })
  new ResizeObserver(() => {
    field.resize()
    dirty = true
    draw()
  }).observe(el('view'))
  choose(0)
  el('loading').hidden = true
  document.body.dataset.ready = 'true'
}
start().catch((e) => {
  console.error(e)
  text('loading', 'Could not read the replay. ' + e.message)
})
