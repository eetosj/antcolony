/** Draw original gait sprites at high resolution, then instance them per worker.
 * These are visual poses. Mechanics always use the arena's configured disc radius.
 */
const size = 160,
  phases = 8

function makeAtlas() {
  const page = document.createElement('canvas')
  page.width = phases * size
  page.height = 2 * size
  const g = page.getContext('2d')!
  for (let loaded = 0; loaded < 2; ++loaded) {
    for (let i = 0; i < phases; i++) {
      const t = Math.sin((i / phases) * Math.PI * 2)
      g.setTransform(1, 0, 0, 1, (i + 0.5) * size, (loaded + 0.5) * size)
      g.lineJoin = g.lineCap = 'round'
      const stroke = (w: number, colour: string, ...points: number[]) => {
        g.strokeStyle = colour
        g.lineWidth = w
        g.beginPath()
        g.moveTo(points[0], points[1])
        for (let j = 2; j < points.length; j += 2) g.lineTo(points[j], points[j + 1])
        g.stroke()
      }
      const oval = (x: number, y: number, w: number, h: number, colour: string) => {
        g.beginPath()
        g.ellipse(x, y, w, h, 0, 0, Math.PI * 2)
        g.fillStyle = colour
        g.fill()
      }
      const ink = '#18221c'
      for (const side of [-1, 1]) {
        // Alternate tripod gait. Fore and hind legs move against the middle leg.
        const s = t * side
        for (const j of [-1, 0, 1]) {
          const a = 5 * s * (j === 0 ? -1 : 1)
          const joint = 18 * j + a
          const foot = 36 * j + 2 * a
          stroke(5.4, ink, j * 9, side * 4, joint, side * (j === 0 ? 26 : 20), foot, side * 38)
          stroke(3.6, '#32382b', foot, side * 38, foot - 6, side * 45)
        }
        stroke(3.8, ink, 34, side * 8, 49, side * (15 + 2 * s), 61, side * (29 + 2 * s))
        oval(61, side * (29 + 2 * s), 2.6, 2.6, ink)
        stroke(4, ink, 38, side * 6, 45, side * 4)
      }
      oval(-32, 0, 24, 17, ink)
      oval(-34, 0, 17, 12, loaded ? '#dc7b26' : '#30372a')
      for (const x of [-43, -32, -21]) stroke(2.4, '#1c261dec', x, -12, x + 2, 0, x, 12)
      oval(-36, -9, 10, 2.4, loaded ? '#ffd59f' : '#53594c')
      oval(-11, 0, 7, 7, ink)
      oval(5, 0, 14, 10.5, ink)
      oval(5, -4, 8, 2.3, '#454e3d')
      oval(29, 0, 14, 13, ink)
      oval(29, -5, 8, 2.8, '#465041')
      for (const side of [-1, 1]) oval(32, side * 9, 2, 2, '#0c0e0a')
    }
  }
  return page
}

export type Body = {
  x: number
  y: number
  angle: number
  size: number
  phase: number
  loaded: boolean
}

function fallback(canvas: HTMLCanvasElement, atlas: HTMLCanvasElement) {
  const c = canvas.getContext('2d')!
  return (bodies: Body[], ratio: number) => {
    c.setTransform(1, 0, 0, 1, 0, 0)
    c.clearRect(0, 0, canvas.width, canvas.height)
    for (const b of bodies) {
      c.setTransform(ratio, 0, 0, ratio, b.x * ratio, b.y * ratio)
      c.rotate(-b.angle)
      c.drawImage(
        atlas,
        b.phase * size,
        Number(b.loaded) * size,
        size,
        size,
        -b.size / 2,
        -b.size / 2,
        b.size,
        b.size,
      )
    }
  }
}

export function ants(canvas: HTMLCanvasElement) {
  const atlas = makeAtlas()
  const gl = canvas.getContext('webgl2', {
    alpha: true,
    antialias: false,
    premultipliedAlpha: true,
  })
  if (!gl) return { name: 'Canvas 2D', draw: fallback(canvas, atlas) }

  const program = gl.createProgram()!
  function attach(type: number, code: string) {
    const shader = gl!.createShader(type)!
    gl!.shaderSource(shader, code)
    gl!.compileShader(shader)
    if (!gl!.getShaderParameter(shader, gl!.COMPILE_STATUS))
      throw Error(gl!.getShaderInfoLog(shader)!)
    gl!.attachShader(program, shader)
    gl!.deleteShader(shader)
  }
  attach(
    gl.VERTEX_SHADER,
    `#version 300 es
    precision highp float;
    layout(location=0) in vec4 pose;
    layout(location=1) in vec2 tile;
    uniform vec2 screen;
    out vec2 uv;
    void main() {
      vec2 q=vec2(gl_VertexID & 1, gl_VertexID >> 1);
      float c=cos(pose.z), s=sin(pose.z);
      vec2 p=pose.xy + mat2(c,-s,s,c)*(q-0.5)*pose.w;
      gl_Position=vec4((2.0*p/screen-1.0)*vec2(1,-1),0,1);
      uv=(tile+q)/vec2(8,2);
    }`,
  )
  attach(
    gl.FRAGMENT_SHADER,
    `#version 300 es
    precision mediump float;
    uniform sampler2D sprites;
    in vec2 uv;
    out vec4 paint;
    void main(){paint=texture(sprites,uv);}`,
  )
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program)!)
  gl.useProgram(program)
  const screen = gl.getUniformLocation(program, 'screen')
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture())
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true)
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, atlas)
  gl.generateMipmap(gl.TEXTURE_2D)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  for (let i = 0; i < 2; i++) {
    gl.enableVertexAttribArray(i)
    gl.vertexAttribPointer(i, i ? 2 : 4, gl.FLOAT, false, 24, i * 16)
    gl.vertexAttribDivisor(i, 1)
  }
  gl.enable(gl.BLEND)
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
  let buffer = new Float32Array(0)
  return {
    name: 'WebGL 2',
    draw: (bodies: Body[], ratio: number) => {
      if (buffer.length !== bodies.length * 6) buffer = new Float32Array(bodies.length * 6)
      bodies.forEach((b, i) => {
        const j = 6 * i
        buffer[j] = b.x
        buffer[j + 1] = b.y
        buffer[j + 2] = b.angle
        buffer[j + 3] = b.size
        buffer[j + 4] = b.phase
        buffer[j + 5] = Number(b.loaded)
      })
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.clear(gl.COLOR_BUFFER_BIT)
      gl.uniform2f(screen, canvas.width / ratio, canvas.height / ratio)
      gl.bufferData(gl.ARRAY_BUFFER, buffer, gl.DYNAMIC_DRAW)
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, bodies.length)
    },
  }
}
