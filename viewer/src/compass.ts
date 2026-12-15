import { el, text, type Data } from './data'

// Read the archived neural sample only. The arena heading and goal coordinates
// are deliberately absent. Duplicated cells share a sector's weight.
export function compass(d: Data) {
  const ports = d.m.ports
  if (!ports?.wedge_basis || !ports.fc_basis) return
  const p = ports
  function sectors(names: string[], basis: number[][], drive: boolean) {
    const groups = new Map<number, number[]>()
    let k = 0
    p.probes.forEach((cell, j) => {
      if (!names.includes(cell.cell)) return
      const [x, y] = basis[k++]
      const theta = Math.atan2(y, x)
      const phase = Math.round(((theta + 2 * Math.PI) * 32) / (2 * Math.PI)) % 32
      const col = drive ? d.receptor + p.channels.indexOf('mod_' + cell.id) : d.activity + j
      if (!groups.has(phase)) groups.set(phase, [])
      groups.get(phase)!.push(col)
    })
    return Array.from(groups, ([phase, cells]) => ({ a: (phase * Math.PI) / 16, cells }))
  }
  const heading = sectors(['EPG'], ports.wedge_basis, false)
  const goal = sectors(['FC2A', 'FC2B'], ports.fc_basis, true)
  const canvas = el<HTMLCanvasElement>('direction')
  const ctx = canvas.getContext('2d')!
  ctx.setTransform(2, 0, 0, 2, 100, 100)
  el('compass').hidden = false
  return (i: number, w: number) => {
    ctx.clearRect(-50, -50, 100, 100)
    for (const cells of [heading, goal]) {
      const isHeading = cells === heading
      let x = 0,
        y = 0
      for (const { a, cells: cols } of cells) {
        const rate = cols.reduce((sum, j) => sum + d.value(i, w, j), 0) / cols.length
        x += rate * Math.cos(a)
        y += rate * Math.sin(a)
        if (!isHeading) continue
        ctx.strokeStyle = 'rgba(0,105,79,' + Math.max(0.09, 0.43 + rate * 0.57) + ')'
        ctx.lineWidth = 9
        ctx.beginPath()
        ctx.arc(0, 0, 42, -a - 0.174, -a + 0.174)
        ctx.stroke()
      }
      const theta = Math.atan2(y, x)
      const active = (2 * Math.hypot(x, y)) / cells.length > 0.05
      const degrees = Math.round((theta * 180) / Math.PI)
      text(isHeading ? 'compassPhase' : 'goalPhase', active ? degrees + '°' : 'Inactive')
      if (!active) continue
      ctx.save()
      ctx.rotate(-theta)
      ctx.fillStyle = isHeading ? '#00694f' : '#b85b1b'
      ctx.beginPath()
      const length = isHeading ? 33 : 25
      ctx.moveTo(length, 0)
      ctx.lineTo(length - 10, -5)
      ctx.lineTo(length - 10, -1.6)
      ctx.lineTo(0, -1.6)
      ctx.lineTo(0, 1.6)
      ctx.lineTo(length - 10, 1.6)
      ctx.lineTo(length - 10, 5)
      ctx.fill()
      ctx.restore()
    }
    ctx.fillStyle = '#172e28'
    ctx.beginPath()
    ctx.arc(0, 0, 3.5, 0, 2 * Math.PI)
    ctx.fill()
  }
}
