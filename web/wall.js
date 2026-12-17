// The studio wall: oil pigments marbling slowly in linseed oil, drawn by a small WebGL shader.
// Domain-warped noise gives the folded, viscous look of paint being stirred; the palette is the painter's
// own (Prussian blue, alizarin, yellow ochre, burnt umber), kept dark so the work on the easel stays the
// brightest thing on screen. Half resolution and 30 fps: it costs almost nothing. Reduced motion: one still frame.

const canvas = document.getElementById("wall");
const gl = canvas.getContext("webgl", { antialias: false, alpha: false, premultipliedAlpha: false, powerPreference: "low-power" });
if (!gl) {
  document.documentElement.classList.add("no-webgl");
} else {
  const vs = `attribute vec2 p; void main(){ gl_Position = vec4(p, 0.0, 1.0); }`;
  const fs = `
    precision highp float;
    uniform vec2 uRes; uniform float uTime; uniform vec2 uPointer;
    // value noise + fbm (cheap, smooth enough at half resolution)
    float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
    float noise(vec2 p){
      vec2 i = floor(p), f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
      return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
    }
    float fbm(vec2 p){ float s = 0.0, a = 0.5; mat2 r = mat2(0.8, -0.6, 0.6, 0.8);
      for (int i = 0; i < 5; i++){ s += a * noise(p); p = r * p * 2.03 + 11.7; a *= 0.5; } return s; }
    void main(){
      vec2 uv = gl_FragCoord.xy / uRes.y;
      float t = uTime * 0.018;
      vec2 q = uv * 1.35 + (uPointer - 0.5) * 0.06;
      // two rounds of domain warping: the paint folds over itself like a stirred palette
      vec2 w1 = vec2(fbm(q + vec2(0.0, t)), fbm(q + vec2(5.2, 1.3) - t * 0.7));
      vec2 w2 = vec2(fbm(q + 3.2 * w1 + vec2(1.7, 9.2) + t * 0.5), fbm(q + 3.2 * w1 + vec2(8.3, 2.8) - t * 0.4));
      float n = fbm(q + 3.6 * w2);

      vec3 umber    = vec3(0.095, 0.066, 0.052);
      vec3 prussian = vec3(0.070, 0.150, 0.270);
      vec3 alizarin = vec3(0.380, 0.080, 0.110);
      vec3 ochre    = vec3(0.560, 0.360, 0.150);
      vec3 col = umber;
      col = mix(col, prussian, smoothstep(0.30, 0.80, w2.x) * 0.85);
      col = mix(col, alizarin, smoothstep(0.45, 0.95, w2.y * n * 1.6) * 0.55);
      // thin ochre veins where the folds are tightest, like a streak of paint dragged through
      float vein = smoothstep(0.035, 0.0, abs(n - 0.52)) * smoothstep(0.35, 0.75, w1.y);
      col = mix(col, ochre, vein * 0.6);
      // a soft sheen across the wet surface
      col += vec3(0.05, 0.04, 0.03) * pow(smoothstep(0.55, 0.95, n), 3.0);
      col *= 0.9 + 0.2 * n;
      col += (hash(gl_FragCoord.xy + t) - 0.5) / 255.0;   // dither: no banding in the darks
      gl_FragColor = vec4(col, 1.0);
    }`;
  const compile = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  gl.useProgram(prog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const uRes = gl.getUniformLocation(prog, "uRes"), uTime = gl.getUniformLocation(prog, "uTime"), uPointer = gl.getUniformLocation(prog, "uPointer");

  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const pointer = [0.5, 0.5], eased = [0.5, 0.5];
  addEventListener("pointermove", (e) => { pointer[0] = e.clientX / innerWidth; pointer[1] = 1 - e.clientY / innerHeight; }, { passive: true });

  const resize = () => {
    const scale = 0.5 * Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(innerWidth * scale));
    canvas.height = Math.max(1, Math.round(innerHeight * scale));
    gl.viewport(0, 0, canvas.width, canvas.height);
  };
  addEventListener("resize", resize);
  resize();

  const start = performance.now() - 40000; // start mid-swirl, not from a flat first frame
  let last = 0;
  const draw = (now) => {
    eased[0] += (pointer[0] - eased[0]) * 0.03; eased[1] += (pointer[1] - eased[1]) * 0.03;
    gl.uniform2f(uRes, canvas.width, canvas.height);
    gl.uniform1f(uTime, (now - start) / 1000);
    gl.uniform2f(uPointer, eased[0], eased[1]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  const loop = (now) => {
    const gap = document.documentElement.classList.contains("busy") ? 85 : 33;
    if (!reduce.matches && !document.hidden && now - last > gap) { draw(now); last = now; }
    requestAnimationFrame(loop);
  };
  draw(performance.now());
  requestAnimationFrame(loop);
  canvas.classList.add("on");
}
