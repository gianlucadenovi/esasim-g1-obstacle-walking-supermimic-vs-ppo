// ── EsaSim block ──────────────────────────────────────────────────────
// G1 course · Dashboard (ws-g1-course-dashboard) · version 11 · view, JavaScript: function render(ctx)
// Two G1s race side by side over the obstacle course in 3D, and take balls thrown at them, with sound; learning curves, scores per obstacle, stress tests and the verdict
// Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
// Saved: 2026-12-24
//
// Inputs   ctx.input("id") gives { files, stream }; ctx.rows("id"), ctx.json("id"), ctx.text("id")
//   live        Stream                    Live · several · optional
//   results     Files (json)              Results · several · optional
// Settings ctx.params.key
//   (none)
// EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
// ── end of EsaSim block header ────────────────────────────────────────

function render(ctx) {
  var THREE = ctx.THREE, AD = THREE.addons || {}, dark = ctx.theme !== 'light';
  var M = {
    ppo: { name: 'PPO', kind: 'learns by trial and error in the simulator', c: dark ? '#f5a524' : '#b86e00', hex: 0xf5a524, y: -1.75 },
    supermimic: { name: 'SuperMimic', kind: 'learns a world model, then trains inside it', c: dark ? '#4cc2ff' : '#0077b6', hex: 0x4cc2ff, y: 1.75 }
  }, IDS = ['supermimic', 'ppo'];
  var st = Object.assign({ x: 'minutes', cam: 'follow', speed: 1, mode: null, sound: false }, ctx.state || {});
  var D = { course: null, live: { ppo: [], supermimic: [] }, clips: {}, res: null, resKey: '' };
  var FIN = 25;

  // ── page ────────────────────────────────────────────────────────────────────────────────────────────────────────
  var css = '\
.gr{--bg:' + (dark ? '#0d1117' : '#f5f7fa') + ';--card:' + (dark ? '#151b24' : '#ffffff') + ';--line:' + (dark ? '#263041' : '#dde3ea') + ';--ink:' + (dark ? '#eaf0f7' : '#17202b') + ';--mut:' + (dark ? '#93a1b5' : '#5a6778') + ';--ppo:' + M.ppo.c + ';--sm:' + M.supermimic.c + ';\
position:relative;box-sizing:border-box;min-height:100%;padding:18px 20px 28px;background:var(--bg);color:var(--ink);font:14px/1.45 Inter,system-ui,-apple-system,"Segoe UI",sans-serif;container-type:inline-size}\
.gr *{box-sizing:border-box}.gr button{font:inherit;color:inherit;cursor:pointer}\
.gr h1{font-size:21px;line-height:1.2;margin:0;font-weight:650;letter-spacing:-.01em}.gr h2{font-size:15px;margin:0;font-weight:620}\
.gr .mut{color:var(--mut)}.gr .top{display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:14px}\
.gr .steps{display:flex;gap:6px;flex-wrap:wrap}.gr .stp{display:flex;align-items:center;gap:7px;padding:6px 11px;border:1px solid var(--line);border-radius:8px;background:var(--card);font-size:13px;color:var(--mut)}\
.gr .stp i{width:9px;height:9px;border-radius:50%;background:var(--line)}.gr .stp.on{color:var(--ink);border-color:var(--mc)}.gr .stp.on i{background:var(--mc);animation:grp 1.4s infinite}.gr .stp.ok{color:var(--ink)}.gr .stp.ok i{background:var(--mc)}\
@keyframes grp{50%{opacity:.35}}@media (prefers-reduced-motion:reduce){.gr .stp.on i{animation:none}}\
.gr .hero{position:relative;border:1px solid var(--line);border-radius:14px;overflow:hidden;background:#0b1018}\
.gr .cv{display:block;width:100%;height:clamp(300px,46cqw,560px);touch-action:none;cursor:grab}\
.gr .tag{position:absolute;top:12px;padding:9px 13px;border-radius:10px;background:rgba(9,13,20,.78);color:#eef4fb;border-left:4px solid var(--mc);min-width:150px;pointer-events:none}\
.gr .tag b{display:block;font-size:14px}.gr .tag .big{font-size:24px;font-weight:650;font-variant-numeric:tabular-nums;line-height:1.15}.gr .tag small{color:#a9b7c9}\
.gr .tl{left:12px}.gr .tr{right:12px}\
.gr .msg{position:absolute;left:50%;top:62px;transform:translateX(-50%);background:rgba(9,13,20,.82);color:#eef4fb;border-radius:9px;padding:8px 14px;font-size:13px;max-width:80%;text-align:center}\
.gr .bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:10px 12px;border-top:1px solid var(--line);background:var(--card)}\
.gr .seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}.gr .seg button{border:0;background:transparent;padding:6px 11px;font-size:13px;color:var(--mut)}.gr .seg button+button{border-left:1px solid var(--line)}\
.gr .seg button[aria-pressed=true]{background:var(--ink);color:var(--card)}.gr button:focus-visible{outline:2px solid var(--sm);outline-offset:1px}\
.gr .play{border:0;border-radius:8px;background:var(--ink);color:var(--card);padding:7px 0;width:76px;font-weight:600;font-size:13px}\
.gr .snd{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);border-radius:8px;background:transparent;padding:6px 11px;font-size:13px;color:var(--mut)}.gr .snd svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}.gr .snd[aria-pressed=true]{background:var(--ink);color:var(--card);border-color:var(--ink)}\
.gr input[type=range]{flex:1;min-width:120px;accent-color:var(--sm)}.gr .tm{font-variant-numeric:tabular-nums;color:var(--mut);font-size:13px;min-width:92px;text-align:right}\
.gr .map{display:block;width:100%;height:104px;background:var(--card);border-top:1px solid var(--line)}.gr .map text{font-size:11px;fill:var(--mut)}.gr .map .hit{cursor:pointer;fill:transparent}.gr .map .hit:hover{fill:var(--mut);fill-opacity:.12}\
.gr .verdict{margin:18px 2px 12px;font-size:18px;line-height:1.4;max-width:75ch;font-weight:520;text-wrap:pretty}\
.gr .kp{display:grid;grid-template-columns:repeat(auto-fit,minmax(176px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:12px;overflow:hidden}\
.gr .k{background:var(--card);padding:13px 14px}.gr .k>span{font-size:13px;color:var(--mut)}.gr .k div{display:flex;justify-content:space-between;align-items:baseline;gap:6px;flex-wrap:wrap;margin-top:5px}.gr .k em{font-style:normal;font-size:13px;color:var(--mc)}\
.gr .k strong{white-space:nowrap;font-size:18px;font-weight:640;font-variant-numeric:tabular-nums}.gr .k .win strong::after{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--mc);margin-left:7px;vertical-align:middle}\
.gr .two{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:14px;margin-top:14px}@container (max-width:860px){.gr .two{grid-template-columns:minmax(0,1fr)}.gr .tag{min-width:0;padding:7px 10px}.gr .tag .big{font-size:18px}}\
.gr .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;min-width:0}.gr .ch{display:flex;justify-content:space-between;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px}\
.gr .plot{position:relative}.gr .plot svg{display:block;width:100%;overflow:visible}.gr .plot text{font-size:11px;fill:var(--mut)}.gr .tip{position:absolute;pointer-events:none;background:var(--ink);color:var(--card);padding:6px 9px;border-radius:7px;font-size:12px;white-space:nowrap;display:none;z-index:3}\
.gr .key{display:flex;gap:14px;font-size:13px}.gr .key span::before{content:"";display:inline-block;width:14px;height:3px;border-radius:2px;background:var(--mc);margin-right:6px;vertical-align:middle}\
.gr .ob{display:grid;grid-template-columns:minmax(110px,1.1fr) 2fr;gap:9px 12px;align-items:center;font-size:13px}.gr .ob .b{display:grid;grid-template-columns:1fr 44px;gap:3px 8px;align-items:center}.gr .ob .t{height:8px;border-radius:4px;background:var(--line);overflow:hidden}.gr .ob .t u{display:block;height:100%;background:var(--mc);border-radius:4px}.gr .ob .n{font-size:12px;font-variant-numeric:tabular-nums;text-align:right}\
.gr .sh{font-size:19px;margin:26px 2px 2px}.gr .sp{margin:0 2px 12px;max-width:80ch}.gr .sm{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:16px 20px}.gr .sm h3{font-size:13px;font-weight:600;margin:0}.gr .sm small{color:var(--mut);font-size:12px}.gr .sm svg{display:block;width:100%;height:auto;margin-top:4px}.gr .sm text,.gr .polar text{font-size:11px;fill:var(--mut)}.gr .polar{display:block;width:100%;max-height:320px}\
.gr .cx2{border-collapse:collapse;width:100%;font-size:13px}.gr .cx2 th{font-weight:500;color:var(--mut);text-align:left;padding:7px 10px 7px 0}.gr .cx2 td{padding:7px 10px 7px 0;font-size:18px;font-weight:640;font-variant-numeric:tabular-nums;border-top:1px solid var(--line)}.gr .cx2 td small{display:block;font-weight:400;font-size:12px;color:var(--mut)}.gr .cx2 tr>th:first-child{border-top:1px solid var(--line);color:var(--ink)}.gr .cx2 tr:first-child>th{border-top:0}\
.gr .how{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:14px;margin-top:14px}.gr .how p{margin:6px 0 0;color:var(--mut);max-width:62ch}.gr .how .card{border-top:3px solid var(--mc)}\
.gr .foot{margin:14px 2px 0;color:var(--mut);font-size:13px;max-width:95ch}';
  ctx.el.innerHTML = '<style>' + css + '</style><div class="gr">' +
    '<div class="top"><div><h1>G1 obstacle course: SuperMimic vs PPO</h1><div class="mut sub">Same robot, same course, same training time on the same GPU. Two ways of learning.</div></div><div class="steps"></div></div>' +
    '<div class="hero"><canvas class="cv"></canvas><div class="tag tl" style="--mc:' + '#4cc2ff' + '"></div><div class="tag tr" style="--mc:#f5a524"></div><div class="msg" hidden></div>' +
    '<div class="bar"><button class="play">Pause</button><span class="seg spd"><button data-v="0.5">0.5×</button><button data-v="1">1×</button><button data-v="2">2×</button><button data-v="4">4×</button></span>' +
    '<input type="range" min="0" max="1000" value="0" aria-label="Time in the race"><span class="tm"></span>' +
    '<span class="seg mode"><button data-v="race">Final race</button><button data-v="fire">Under fire</button><button data-v="trap">Learning trap</button><button data-v="live">While learning</button></span>' +
    '<button class="snd" aria-pressed="false"></button><span class="seg cam"><button data-v="follow">Follow</button><button data-v="side">Side</button><button data-v="front">Front</button><button data-v="over">Course</button></span></div>' +
    '<svg class="map" preserveAspectRatio="none" role="img" aria-label="The course from the side, with both robots"></svg></div>' +
    '<p class="verdict"></p><div class="kp"></div>' +
    '<div class="two"><div class="card"><div class="ch"><h2>How far the test robots get</h2><span class="seg xax"><button data-v="minutes">by training time</button><button data-v="env_steps_m">by simulated steps</button></span></div><div class="key"><span style="--mc:var(--sm)">SuperMimic</span><span style="--mc:var(--ppo)">PPO</span></div><div class="plot p1"><div class="tip"></div></div></div>' +
    '<div class="card"><div class="ch"><h2>Obstacles cleared in the final exam</h2></div><div class="ob"></div></div></div>' +
    '<div class="two"><div class="card"><div class="ch"><h2>Keeping the speed asked, while learning</h2></div><div class="plot p2"><div class="tip"></div></div></div><div class="card"><div class="ch"><h2>How well the world model predicts</h2></div><div class="plot p3"><div class="tip"></div></div></div></div>' +
    '<section class="stress" hidden><h2 class="sh">Beyond what they were trained for</h2><p class="mut sp"></p><div class="kp sk"></div>' +
    '<div class="two"><div class="card"><div class="ch"><h2>Surviving one thrown ball, by how hard it hits</h2></div><div class="key"><span style="--mc:var(--sm)">SuperMimic</span><span style="--mc:var(--ppo)">PPO</span></div><div class="plot s1"><div class="tip"></div></div></div><div class="card"><div class="ch"><h2>Hit that topples half of them, by direction</h2></div><svg class="polar" viewBox="0 0 320 290"></svg></div></div>' +
    '<div class="card" style="margin-top:14px"><div class="ch"><h2>How far they get as one thing goes wrong</h2><span class="mut" style="font-size:13px">share of the course walked; the leftmost point is the trained condition</span></div><div class="sm"></div></div>' +
    '<div class="two"><div class="card"><div class="ch"><h2>The trap that learns</h2></div><p class="mut" style="margin:0 0 10px;max-width:62ch">It throws volleys of balls, keeps what worked, and searches for the smallest hit that topples each robot. Then it fires at both. The number is the hit half of the robots survive, in N·s.</p><table class="cx2"></table></div><div class="card"><div class="ch"><h2>A course they have never seen</h2></div><div class="ob nc"></div></div></div></section>' +
    '<div class="how"><div class="card" style="--mc:var(--sm)"><h2>SuperMimic</h2><p>Every step in MuJoCo is stored. A network learns from them how the G1’s joints, body and feet respond to an action on the ground beneath it. The policy then practises 24 steps ahead inside that network, and the error flows back through the predicted physics to say how each action should change.</p></div>' +
    '<div class="card" style="--mc:var(--ppo)"><h2>PPO</h2><p>Thousands of G1s try actions with random variation in MuJoCo. Actions that turned out better than expected become more likely, a small step at a time. It never knows why an action worked, so it needs many more tries, but it has no model that can be wrong.</p></div></div>' +
    '<p class="foot"></p></div>';
  var $ = function (q) { return ctx.el.querySelector(q); }, $$ = function (q) { return Array.prototype.slice.call(ctx.el.querySelectorAll(q)); };
  var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); };
  function save() { try { ctx.saveState && ctx.saveState({ x: st.x, cam: st.cam, speed: st.speed, mode: st.mode, sound: st.sound }); } catch (e) { } }

  // ── 3D ──────────────────────────────────────────────────────────────────────────────────────────────────────────
  var cv = $('.cv'), R3 = null, G = {}, PL = { t: 0, on: true, dur: 0, last: 0 }, bot = {}, orb = { az: 0, el: 0, k: 1 };
  var OBJ = [['speed-bump', 1.8], ['rough-tiles-patch', 3.6], ['ramp-bridge-up-flat-down', 7.3], ['hurdle-10-cm', 10.5], ['stairs-bridge-up-over-down', 13.2], ['kerb-15-cm', 16.6], ['stepping-stones-6', 19], ['stairs-pyramid-up-down', 23]];
  function find(rx) { return ctx.assets.list().filter(function (a) { return rx.test(a.name); })[0]; }
  function start3d() {
    var r = R3 = new THREE.WebGLRenderer({ canvas: cv, antialias: (window.devicePixelRatio || 1) < 1.5, powerPreference: 'low-power' });
    r.setPixelRatio(Math.min(1.5, window.devicePixelRatio || 1)); r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap;
    r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.05;
    var s = G.s = new THREE.Scene(); s.background = new THREE.Color(0x0b1018); s.fog = new THREE.Fog(0x0b1018, 14, 42);
    try { if (AD.RoomEnvironment) { var pm = new THREE.PMREMGenerator(r); s.environment = pm.fromScene(new AD.RoomEnvironment(), 0.04).texture; if ('environmentIntensity' in s) s.environmentIntensity = 0.45; } } catch (e) { }
    s.add(new THREE.HemisphereLight(0xcfe0ff, 0x1a2230, s.environment ? 0.5 : 1.4));
    var sun = G.sun = new THREE.DirectionalLight(0xfff2df, 2.6); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024); sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.02;
    var c = sun.shadow.camera; c.left = -7; c.right = 7; c.top = 7; c.bottom = -7; c.near = 1; c.far = 30; s.add(sun); s.add(sun.target);
    G.cam = new THREE.PerspectiveCamera(38, 2, 0.05, 120); G.cam.up.set(0, 0, 1); G.at = new THREE.Vector3(1, 0, 0.7); G.eye = new THREE.Vector3(-4, -5, 3);
    var fl = new THREE.Mesh(new THREE.PlaneGeometry(90, 60), new THREE.MeshStandardMaterial({ color: 0x161d29, roughness: 0.92 })); fl.position.set(12, 0, -0.012); fl.receiveShadow = true; s.add(fl);
    IDS.forEach(function (id) {
      var m = M[id], w = 2.9;
      var ln = new THREE.Mesh(new THREE.PlaneGeometry(38.5, w), new THREE.MeshStandardMaterial({ color: 0x263143, roughness: 0.85 })); ln.position.set(9.75, m.y, -0.006); ln.receiveShadow = true; s.add(ln);
      [-1, 1].forEach(function (k) { var e = new THREE.Mesh(new THREE.BoxGeometry(38.5, 0.035, 0.012), new THREE.MeshBasicMaterial({ color: m.hex })); e.position.set(9.75, m.y + k * w / 2, 0); s.add(e); });
      for (var x = 0; x <= FIN; x += 5) { var tk = new THREE.Mesh(new THREE.PlaneGeometry(x === 0 || x === FIN ? 0.09 : 0.025, w), new THREE.MeshBasicMaterial({ color: x === 0 || x === FIN ? 0xffffff : 0x5a6a82 })); tk.position.set(x, m.y, -0.002); s.add(tk); }
      [-1, 1].forEach(function (k) { var p = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 2.1, 16), new THREE.MeshStandardMaterial({ color: 0xdfe6ef, metalness: 0.6, roughness: 0.35 })); p.rotation.x = Math.PI / 2; p.position.set(FIN, m.y + k * w / 2, 1.05); p.castShadow = true; s.add(p); });
      var bn = new THREE.Mesh(new THREE.BoxGeometry(0.06, w + 0.07, 0.46), new THREE.MeshStandardMaterial({ color: m.hex, emissive: m.hex, emissiveIntensity: 0.35, roughness: 0.6 })); bn.position.set(FIN, m.y, 2.1); s.add(bn);
      var tc = document.createElement('canvas'); tc.width = 1024; tc.height = 160; var tx = tc.getContext('2d');
      tx.fillStyle = id === 'ppo' ? '#f5a524' : '#4cc2ff'; tx.fillRect(0, 0, 1024, 160); tx.fillStyle = '#0b1018'; tx.textAlign = 'center'; tx.textBaseline = 'middle'; tx.font = '800 118px Inter, system-ui, "Segoe UI", sans-serif'; tx.fillText(m.name, 512, 86);
      var tt = new THREE.CanvasTexture(tc); if (THREE.SRGBColorSpace) tt.colorSpace = THREE.SRGBColorSpace; tt.anisotropy = r.capabilities.getMaxAnisotropy();
      [-1, 1].forEach(function (k) { var f = new THREE.Mesh(new THREE.PlaneGeometry(w + 0.07, 0.46), new THREE.MeshBasicMaterial({ map: tt, toneMapped: false, fog: false })); f.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3(0, k, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(k, 0, 0))); f.position.set(FIN + k * 0.033, m.y, 2.1); s.add(f); });
      var g = bot[id] = { root: new THREE.Group(), j: [], body: new THREE.Group() }; g.root.visible = false; s.add(g.root); g.root.add(g.body);
      g.ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.35, 56), new THREE.MeshBasicMaterial({ color: m.hex, transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthWrite: false })); g.ring.visible = false; s.add(g.ring);
      g.shots = [0, 1, 2].map(function (k) {
        var q = k < 2 ? new THREE.Mesh(new THREE.SphereGeometry(0.11, 28, 20), new THREE.MeshStandardMaterial({ color: 0xff4d4d, roughness: 0.45, emissive: 0x7a0d0d, emissiveIntensity: 0.5 })) : new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.3, 0.3), new THREE.MeshStandardMaterial({ color: 0xc89b66, roughness: 0.9 }));
        q.castShadow = true; q.visible = false; s.add(q); return q;
      });
      OBJ.forEach(function (o) {
        var a = find(new RegExp('(^|/)' + o[0] + '_\\d+\\.glb$')); if (!a || !AD.GLTFLoader) return boxes(o, m.y);
        ctx.assets.buffer(a).then(function (b) { new AD.GLTFLoader().parse(b, '', function (gl) { var h = new THREE.Group(); h.position.set(o[1], m.y, 0); gl.scene.rotation.x = Math.PI / 2; gl.scene.traverse(function (q) { if (q.isMesh) { q.castShadow = q.receiveShadow = true; } }); h.add(gl.scene); s.add(h); }, function () { boxes(o, m.y); }); }, function () { boxes(o, m.y); });
      });
    });
    loadRobot(); orbit();
  }
  function boxes(o, y) {
    var a = find(new RegExp('(^|/)' + o[0] + '_\\d+\\.prop\\.json$')); if (!a) return;
    ctx.assets.json(a).then(function (p) { (p.geoms || []).forEach(function (g) { var q = new THREE.Mesh(g.type === 'box' ? new THREE.BoxGeometry(2 * g.half_size[0], 2 * g.half_size[1], 2 * g.half_size[2]) : new THREE.CylinderGeometry(g.radius, g.radius, 2 * g.half_height, 32).rotateX(Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x8b95a5, roughness: 0.85 })); q.position.set(o[1] + g.pos[0], y + g.pos[1], g.pos[2]); if (g.euler) q.rotation.set(g.euler[0], g.euler[1], g.euler[2], 'ZYX'); q.castShadow = q.receiveShadow = true; G.s.add(q); }); });
  }
  function unzip(b) {
    var u = new Uint8Array(b);
    if (u[0] !== 0x1f) return Promise.resolve(new TextDecoder().decode(u));
    return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
  }
  function loadRobot() {
    var a = find(/unitree_g1_\d+\.robot\.json(\.gz)?$/); if (!a) { say('The G1’s 3D model is not in the project’s assets.'); return; }
    ctx.assets.buffer(a).then(unzip).then(function (t) {
      var rb = JSON.parse(t), geo = {};
      function mesh(l, i, hex) {
        var g = new THREE.Group();
        (l.parts || (l.v ? [l] : [])).forEach(function (p, k) {
          var key = i + '/' + k, b = geo[key];
          if (!b) { b = geo[key] = new THREE.BufferGeometry(); b.setAttribute('position', new THREE.Float32BufferAttribute(p.v, 3)); b.setIndex(p.f); b.computeVertexNormals(); }
          var glow = p.emissive != null;
          var q = new THREE.Mesh(b, new THREE.MeshStandardMaterial({ color: glow ? hex : p.color, metalness: p.metalness == null ? 0.3 : p.metalness * 0.75, roughness: p.roughness == null ? 0.5 : Math.max(0.3, p.roughness), emissive: glow ? hex : 0, emissiveIntensity: glow ? 1.6 : 0 }));
          q.castShadow = q.receiveShadow = true; g.add(q);
        }); return g;
      }
      IDS.forEach(function (id) {
        var B = bot[id], by = { base: B.body }; B.body.add(mesh(rb.links[0], 0, M[id].hex));
        rb.joints.forEach(function (j, i) {
          var o = new THREE.Group(), q = new THREE.Group(); o.position.fromArray(j.xyz); o.rotation.set(j.rpy[0], j.rpy[1], j.rpy[2], 'ZYX');
          o.add(q); q.add(mesh(rb.links[i + 1], i + 1, M[id].hex)); (by[j.parent] || by.base).add(o); by[j.name] = q;
          if (j.type !== 'fixed') B.j.push({ g: q, ax: new THREE.Vector3().fromArray(j.axis) });
        });
      });
      G.ready = true; pick();
    }).catch(function (e) { say('The G1’s 3D model could not be read: ' + e.message); });
  }
  function clipOf(id) {
    var q = D.stress && D.stress.methods[id];
    if (st.mode === 'fire') return q && q.fire_film; if (st.mode === 'trap') return q && q.trap && q.trap.film;
    return raceClip(id);
  }
  function raceClip(id) { return st.mode === 'live' ? D.clips[id] : D.res && D.res.methods[id] && D.res.methods[id].replay; }
  var qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
  function pose(id, t) {
    var B = bot[id], c = clipOf(id), F = c && c.frames; if (!B) return null;
    var show = !!(F && F.length && G.ready); B.root.visible = B.ring.visible = show; if (!show) B.shots.forEach(function (q) { q.visible = false; }); if (!F || !F.length) return null;
    var u = Math.max(0, Math.min(F.length - 1, t * c.fps)), i = Math.floor(u), k = u - i, a = F[i], b = F[Math.min(F.length - 1, i + 1)];
    var L = function (n) { return a[n] + (b[n] - a[n]) * k; };
    var p = [L(0), L(1), L(2)];
    B.shots.forEach(function (q, k) { var o = 36 + 3 * k; q.visible = show && a.length > o && Math.abs(a[o + 1]) < 3 && Math.abs(a[o] - p[0]) < 7; if (q.visible) { var far = Math.hypot(b[o] - a[o], b[o + 1] - a[o + 1]) > 2, w = far ? 0 : k2(k, u, i); q.position.set(a[o] + (b[o] - a[o]) * w, a[o + 1] + (b[o + 1] - a[o + 1]) * w + M[id].y, a[o + 2] + (b[o + 2] - a[o + 2]) * w + (k === 2 ? 0.15 : 0)); } });
    if (show) {
      B.root.position.set(p[0], p[1] + M[id].y, p[2]);
      qa.set(a[4], a[5], a[6], a[3]); qb.set(b[4], b[5], b[6], b[3]); B.root.quaternion.copy(qa.slerp(qb, k));
      B.j.forEach(function (j, n) { j.g.quaternion.setFromAxisAngle(j.ax, L(7 + n)); });
      B.ring.position.set(p[0], p[1] + M[id].y, ground(p[0]) + 0.015);
    }
    return { x: p[0], end: u >= F.length - 1, c: c };
  }
  function k2(k, u, i) { return u - i; }
  function ground(x) { var h = 0; prof().forEach(function (q, i, A) { if (i && x >= A[i - 1][0] && x <= q[0]) { var w = q[0] - A[i - 1][0]; h = w ? A[i - 1][1] + (q[1] - A[i - 1][1]) * (x - A[i - 1][0]) / w : q[1]; } }); return h; }
  function pick() {
    var has = D.res && IDS.some(function (i) { return D.res.methods[i] && D.res.methods[i].replay; }), lv = IDS.some(function (i) { return D.clips[i]; });
    if (!st.mode || (st.mode === 'race' && !has) || (st.mode === 'live' && !lv && has) || (/fire|trap/.test(st.mode) && !D.stress)) st.mode = has ? 'race' : D.stress ? 'fire' : 'live';
    $$('.mode button').forEach(function (b) { var v = b.dataset.v; b.hidden = v === 'race' ? !has : v === 'live' ? !lv && (has || !!D.stress) : !D.stress; });
    PL.dur = 0; IDS.forEach(function (i) { var c = clipOf(i); if (c) PL.dur = Math.max(PL.dur, c.frames.length / c.fps); });
    if (PL.t > PL.dur) PL.t = 0;
    say(PL.dur ? '' : (ctx.run && ctx.run.active ? 'The robots are getting ready. The first test walk shows here in a minute or two.' : 'Run this flow to train both robots and see them race.'));
    press();
  }
  function say(t) { var m = $('.msg'); m.hidden = !t; m.textContent = t || ''; }
  function frame(now) {
    if (!document.body.contains(cv)) return;
    requestAnimationFrame(frame);
    var dt = Math.min(0.1, (now - PL.last) / 1000); PL.last = now;
    if (PL.on && PL.dur) { var was = PL.t; PL.t += dt * st.speed; hear(was === 0 ? -1e-3 : was, PL.t); if (PL.t > PL.dur + 1.5) PL.t = 0; }
    var P = {}; IDS.forEach(function (i) { P[i] = pose(i, PL.t); });
    var xs = IDS.map(function (i) { return P[i] && P[i].x; }).filter(function (x) { return x != null; });
    var x = xs.length ? xs.reduce(function (a, b) { return a + b; }) / xs.length : 1.5, sp = xs.length > 1 ? Math.abs(xs[0] - xs[1]) : 0, lead = xs.length ? Math.max.apply(null, xs) : 1.5;
    if (sp > 5) { x = lead - 2; sp = 5; }
    if (R3 && vis && now - (frame.r || 0) > 31) {
      dt = Math.min(0.1, (now - (frame.r || now)) / 1000); frame.r = now; var w = cv.clientWidth, h = cv.clientHeight; if (cv._w !== w || cv._h !== h) { cv._w = w; cv._h = h; R3.setSize(w, h, false); G.cam.aspect = w / h; G.cam.updateProjectionMatrix(); }
      var nar = Math.max(1, 1.5 / G.cam.aspect), d = (5.6 + sp * 0.75) * orb.k * nar, V = { follow: [-0.72, 0.34], side: [-1.5, 0.2], front: [-2.55, 0.24], over: [-1.35, 0.42] }[st.cam] || [-0.72, 0.34];
      var at = new THREE.Vector3(x, 0, 0.75); if (st.cam === 'over') { at.set(12.5, 0, 0); d = 27 * orb.k * nar; }
      G.s.fog.near = st.cam === 'over' ? 40 : 14; G.s.fog.far = st.cam === 'over' ? 90 : 42;
      var az = V[0] + orb.az, el = Math.max(0.05, Math.min(1.5, V[1] + orb.el)), az2 = az - Math.PI / 2 + Math.PI / 2;
      var e = new THREE.Vector3(Math.cos(az2) * Math.cos(el) * -d, Math.sin(az2) * Math.cos(el) * d, Math.sin(el) * d);
      if (st.cam === 'front') e.x = Math.abs(e.x);
      var f = 1 - Math.exp(-dt * 5); if (!G.init) { f = 1; G.init = true; }
      G.at.lerp(at, f); G.eye.lerp(at.clone().add(e), f); G.cam.position.copy(G.eye); G.cam.lookAt(G.at);
      G.sun.target.position.copy(G.at); G.sun.position.set(G.at.x - 4, G.at.y - 5, 11);
      R3.render(G.s, G.cam);
    }
    if (!frame.n || now - frame.n > 90) { frame.n = now; hud(P); }
  }
  var vis = true; if (window.IntersectionObserver) new IntersectionObserver(function (e) { vis = e[e.length - 1].isIntersecting; }).observe(cv);
  function orbit() {
    var p = null; cv.onpointerdown = function (e) { p = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); cv.style.cursor = 'grabbing'; };
    cv.onpointermove = function (e) { if (!p) return; orb.az += (e.clientX - p[0]) * 0.006; orb.el += (e.clientY - p[1]) * 0.005; orb.el = Math.max(-0.4, Math.min(1.2, orb.el)); p = [e.clientX, e.clientY]; };
    cv.onpointerup = cv.onpointercancel = function () { p = null; cv.style.cursor = ''; };
    cv.addEventListener('wheel', function (e) { if (!e.ctrlKey && !e.shiftKey) return; e.preventDefault(); orb.k = Math.max(0.35, Math.min(2.5, orb.k * Math.exp(e.deltaY * 0.0015))); }, { passive: false });
  }
  function lost(c) { if (st.mode === 'live') return c.fell; if (c.finished != null) return !c.finished; var e = c.frames[c.frames.length - 1]; return e[2] - ground(e[0]) < 0.45 || (e[0] < FIN - 0.3 && st.mode !== 'trap'); }
  function hud(P) {
    [['supermimic', '.tl'], ['ppo', '.tr']].forEach(function (q) {
      var p = P[q[0]], h = '<b>' + M[q[0]].name + '</b>', c = p && p.c;
      if (p) { var fell = p.end && lost(c), x = Math.max(st.mode === 'trap' ? -9 : 0, Math.min(FIN, p.x)); h += '<div class="big">' + (st.mode === 'trap' ? D.stress.methods[q[0]].trap.J.toFixed(0) + ' N·s hit' : x.toFixed(1) + ' m') + '</div><small>' + (fell ? (Math.abs(c.frames[c.frames.length - 1][1]) > 0.95 && c.frames[c.frames.length - 1][2] - ground(p.x) > 0.45 ? 'left the lane here' : 'fell here') : p.end && st.mode === 'trap' ? 'took the hit and walked on' : p.end && !lost(c) && st.mode !== 'live' ? 'finished in ' + (c.frames.length / c.fps).toFixed(1) + ' s' : st.mode === 'live' ? 'after ' + (c.minutes || 0).toFixed(1) + ' min of learning' : st.mode === 'trap' ? 'aimed where it learned to' : st.mode === 'fire' ? D.stress.methods[q[0]].fire_film.J + ' N·s hit every 2.5 s' : 'of ' + FIN + ' m') + '</small>'; }
      else h += '<small>' + (st.mode === 'live' ? 'not learning yet' : 'no race yet') + '</small>';
      var e = $(q[1]); if (e._h !== h) { e._h = h; e.innerHTML = h; }
      var mk = $('.map .m-' + q[0]); if (mk) { mk.style.display = p ? '' : 'none'; if (p) { mk.setAttribute('transform', 'translate(' + X(p.x) + ',' + (72 - ground(p.x) * 45) + ')'), mk.lastChild.setAttribute('x', Math.max(0, 40 - X(p.x)) - Math.max(0, X(p.x) - mapW + 40)); } }
    });
    var sl = $('.gr input[type=range]'); if (document.activeElement !== sl || PL.on) sl.value = PL.dur ? 1000 * Math.min(1, PL.t / PL.dur) : 0;
    $('.tm').textContent = PL.dur ? Math.min(PL.t, PL.dur).toFixed(1) + ' / ' + PL.dur.toFixed(1) + ' s' : '';
  }

  // ── sound: footsteps where the feet really land in the replay, a crash where a robot falls ─────────────────────────
  var AU = null, PAN = { supermimic: -0.45, ppo: 0.45 };
  function audio() {
    if (AU) { if (AU.c.state === 'suspended') AU.c.resume(); return AU; }
    var K = window.AudioContext || window.webkitAudioContext; if (!K) return null;
    var c = new K(), out = c.createDynamicsCompressor(), g = c.createGain(), n = c.createBuffer(1, c.sampleRate, c.sampleRate), d = n.getChannelData(0);
    for (var i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    g.gain.value = 0.9; g.connect(out); out.connect(c.destination);
    return (AU = { c: c, out: g, noise: n });
  }
  function noise(A, to, at, len, type, f0, f1, q, vol) {
    var s = A.c.createBufferSource(), f = A.c.createBiquadFilter(), g = A.c.createGain(); s.buffer = A.noise; f.type = type; f.Q.value = q;
    f.frequency.setValueAtTime(f0, at); f.frequency.exponentialRampToValueAtTime(f1, at + len);
    g.gain.setValueAtTime(0.0001, at); g.gain.exponentialRampToValueAtTime(vol, at + 0.003); g.gain.exponentialRampToValueAtTime(0.0001, at + len);
    s.connect(f); f.connect(g); g.connect(to); s.start(at, Math.random() * 0.7, len + 0.02);
  }
  function tone(A, to, at, len, type, f0, f1, vol) {
    var o = A.c.createOscillator(), g = A.c.createGain(); o.type = type; o.frequency.setValueAtTime(f0, at); o.frequency.exponentialRampToValueAtTime(f1, at + len);
    g.gain.setValueAtTime(0.0001, at); g.gain.exponentialRampToValueAtTime(vol, at + 0.004); g.gain.exponentialRampToValueAtTime(0.0001, at + len);
    o.connect(g); g.connect(to); o.start(at); o.stop(at + len + 0.02);
  }
  function bus(A, id) { var g = A.c.createGain(); if (A.c.createStereoPanner) { var p = A.c.createStereoPanner(); p.pan.value = PAN[id]; g.connect(p); p.connect(A.out); } else g.connect(A.out); return g; }
  function stepSound(id, e) {
    var A = audio(); if (!A) return; var to = bus(A, id), t = A.c.currentTime + 0.005, v = e.v, r = 0.94 + Math.random() * 0.12, k = id === 'ppo' ? 0.92 : 1.08;
    if (e.on === 'wood') { tone(A, to, t, 0.16, 'sine', 170 * r * k, 92, 0.5 * v); noise(A, to, t, 0.07, 'bandpass', 700 * r, 320, 1.2, 0.6 * v); }
    else if (e.on === 'stone') { tone(A, to, t, 0.08, 'sine', 120 * r * k, 60, 0.45 * v); noise(A, to, t, 0.05, 'bandpass', 1900 * r, 900, 0.8, 0.5 * v); }
    else { tone(A, to, t, 0.1, 'sine', 105 * r * k, 48, 0.55 * v); noise(A, to, t, 0.06, 'lowpass', 1100 * r, 260, 0.7, 0.45 * v); }
    noise(A, to, t + 0.012, 0.025, 'highpass', 3800 * r * k, 3000, 0.7, 0.07 * v);          // the ankle's light rattle
  }
  function hitSound(id, e) {
    var A = audio(); if (!A) return; var to = bus(A, id), t = A.c.currentTime + 0.005;
    if (e.box) { noise(A, to, t, 0.12, 'bandpass', 520, 240, 1.4, 0.9); tone(A, to, t, 0.14, 'triangle', 190, 95, 0.5); }
    else { tone(A, to, t, 0.2, 'sine', 210, 62, 0.95); noise(A, to, t, 0.05, 'lowpass', 2600, 500, 0.7, 0.8); tone(A, to, t + 0.01, 0.16, 'triangle', 640, 380, 0.14); }
  }
  function fallSound(id) {
    var A = audio(); if (!A) return; var to = bus(A, id), t = A.c.currentTime + 0.01;
    tone(A, to, t, 0.42, 'sine', 95, 32, 1); noise(A, to, t, 0.3, 'lowpass', 1500, 120, 0.6, 0.95);
    [0.05, 0.13, 0.22, 0.34, 0.47].forEach(function (d, i) { var u = t + d + Math.random() * 0.025, a = 0.34 * Math.pow(0.68, i); noise(A, to, u, 0.07, 'bandpass', 2300 + Math.random() * 1500, 1400, 3, a); tone(A, to, u, 0.11, 'triangle', 420 + Math.random() * 380, 210, a * 0.45); });
    tone(A, to, t + 0.2, 0.2, 'sine', 75, 38, 0.5);
  }
  var pv = new THREE.Vector3();
  function events(id, c) {          // landings: a foot that was swinging comes to rest
    if (c.ev) return c.ev; if (!G.ready || !bot[id].j.length) return []; var E = [], F = [null, null], fs = c.fps;
    for (var i = 0; i < c.frames.length; i++) {
      pose(id, i / fs);
      for (var k = 0; k < 2; k++) {
        bot[id].j[k ? 11 : 5].g.getWorldPosition(pv); var f = F[k];
        if (!f) { F[k] = { x: pv.x, y: pv.y, z: pv.z, top: 0, dn: 0, down: true }; continue; }
        var v = Math.hypot(pv.x - f.x, pv.y - f.y, pv.z - f.z) * fs, vz = (pv.z - f.z) * fs;
        f.top = Math.max(f.top, v); f.dn = Math.max(f.dn * 0.8, -vz);
        if (v > 0.55) f.down = false;
        else if (!f.down && v < 0.3) { f.down = true; if (f.top > 0.7) E.push({ t: Math.max(0, (i - 1) / fs), v: Math.min(1, 0.4 + 0.35 * f.dn + 0.1 * f.top), on: under(pv.x) }); f.top = 0; }
        f.x = pv.x; f.y = pv.y; f.z = pv.z;
      }
    }
    if (c.frames[0].length > 36) for (k = 0; k < 3; k++) for (var o = 36 + 3 * k, on = false, i2 = 0; i2 < c.frames.length; i2++) { var q = c.frames[i2], dd = Math.hypot(q[o] - q[0], q[o + 1] - q[1], q[o + 2] - q[2] - 0.2); if (dd < 0.42 && !on) { on = true; E.push({ t: i2 / fs, hit: true, box: k === 2 }); } else if (dd > 0.9) on = false; }
    if (lost(c)) { var hit = c.frames.length - 1, zz = c.frames[hit]; if (Math.abs(zz[1]) > 0.95 && zz[2] - ground(zz[0]) > 0.45) return (c.ev = E); for (i = 0; i < c.frames.length; i++) if (c.frames[i][2] - ground(c.frames[i][0]) < 0.3) { hit = i; break; } E = E.filter(function (e) { return e.hit || e.t < hit / fs - 0.15; }); E.push({ t: hit / fs, fall: true }); }
    return (c.ev = E);
  }
  function under(x) { return x > 5.2 && x < 9.4 ? 'wood' : ground(x) > 0.02 ? 'stone' : 'floor'; }
  function hear(from, to) {
    if (!st.sound || !AU || to <= from || to - from > 0.6) return;
    IDS.forEach(function (id) { var c = clipOf(id); if (!c || !c.frames) return; events(id, c).forEach(function (e) { if (e.t > from && e.t <= to) e.fall ? fallSound(id) : e.hit ? hitSound(id, e) : stepSound(id, e); }); });
  }
  function sound() { var b = $('.snd'), on = st.sound; b.setAttribute('aria-pressed', on); b.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 8v4h3l4 3.5v-11L6 8z"/>' + (on ? '<path d="M13 7.5a3.5 3.5 0 010 5M15.3 5.2a6.8 6.8 0 010 9.6"/>' : '<path d="M13.5 8l4 4M17.5 8l-4 4"/>') + '</svg>' + (on ? 'Sound on' : 'Sound off'); }

  // ── the course from the side ────────────────────────────────────────────────────────────────────────────────────
  var mapW = 1000; function X(x) { return 24 + (Math.max(-0.5, Math.min(26, x)) + 0.5) / 26.5 * (mapW - 48); }
  function prof() {
    if (prof.v) return prof.v;
    var P = [[-0.5, 0]], up = function (x, h) { var l = P[P.length - 1]; P.push([x, l[1]], [x, h]); };
    P.push([1.63, 0], [1.72, 0.05], [1.8, 0.07], [1.88, 0.05], [1.97, 0]);
    for (var i = 0; i < 8; i++) up(2.6 + i * 0.25, [0.04, 0.055, 0.03, 0.06, 0.035, 0.05, 0.03, 0.045][i]); up(4.6, 0);
    P.push([5.2, 0], [6.7, 0.4], [7.9, 0.4], [9.4, 0]); up(10.47, 0.12); up(10.53, 0);
    [0.15, 0.3, 0.45, 0.6].forEach(function (h, i) { up(11.25 + i * 0.3, h); }); [0.45, 0.3, 0.15, 0].forEach(function (h, i) { up(14.25 + i * 0.3, h); });
    up(16.45, 0.15); up(16.75, 0); for (i = 0; i < 6; i++) { up(17.175 + i * 0.65, 0.1); up(17.575 + i * 0.65, 0); }
    [0.12, 0.24, 0.36, 0.48].forEach(function (h, i) { up(21.6 + i * 0.3, h); }); [0.36, 0.24, 0.12, 0].forEach(function (h, i) { up(23.5 + i * 0.3, h); });
    P.push([26, 0]); return (prof.v = P);
  }
  var NM = [['Speed bump', 1.8], ['Rough tiles', 3.6], ['Ramp bridge', 7.3], ['Hurdle', 10.5], ['Stairs', 13.2], ['Kerb', 16.6], ['Stepping stones', 19], ['Step pyramid', 23]];
  function map() {
    var s = $('.map'); mapW = Math.max(320, s.clientWidth || 1000); s.setAttribute('viewBox', '0 0 ' + mapW + ' 104');
    var p = prof().map(function (q) { return X(q[0]).toFixed(1) + ',' + (78 - q[1] * 45).toFixed(1); }).join(' ');
    var h = '<polygon points="' + X(-0.5) + ',84 ' + p + ' ' + X(26) + ',84" fill="var(--mut)" fill-opacity=".38"/><line x1="' + X(FIN) + '" x2="' + X(FIN) + '" y1="26" y2="84" stroke="var(--ink)" stroke-dasharray="3 3"/>';
    NM.forEach(function (n, i) { var sm = mapW < 760; if (sm && i % 2) h += ''; else h += '<text x="' + X(n[1]) + '" y="99" text-anchor="middle">' + n[0] + '</text>'; h += '<rect class="hit" x="' + X(n[1] - 1.4) + '" width="' + (X(2.8) - X(0)) + '" y="0" height="104" data-x="' + n[1] + '"><title>Go to ' + n[0].toLowerCase() + '</title></rect>'; });
    IDS.forEach(function (id) { h += '<g class="m-' + id + '" style="display:none;pointer-events:none"><path d="M0 4L-7 -9H7Z" fill="' + M[id].c + '"/><text y="' + (id === 'ppo' ? -14 : -27) + '" text-anchor="middle" style="fill:' + M[id].c + ';font-weight:650">' + M[id].name + '</text></g>'; });
    s.innerHTML = h;
    $$('.map .hit').forEach(function (r) { r.onclick = function () { var x = +r.dataset.x - 1.2, best = null; IDS.forEach(function (id) { var c = clipOf(id); if (!c) return; for (var i = 0; i < c.frames.length; i++) if (c.frames[i][0] >= x) { var t = i / c.fps; if (best == null || t < best) best = t; break; } }); if (best != null) PL.t = best; }; });
  }

  // ── charts ──────────────────────────────────────────────────────────────────────────────────────────────────────
  function rows(id) { var r = D.live[id]; if ((!r || r.length < 2 || !(ctx.run && ctx.run.active)) && D.res && D.res.methods[id] && D.res.methods[id].rows) return D.res.methods[id].rows; return r || []; }
  function nice(m) { var p = Math.pow(10, Math.floor(Math.log10(m || 1))), q = m / p; return (q > 5 ? 10 : q > 2 ? 5 : q > 1 ? 2 : 1) * p; }
  function plot(sel, series, o) {
    var el = $(sel), w = el.clientWidth || 500, H = o.h || 230, l = 36, r = 14, t = 14, b = 30, sv = el.querySelector('svg'); if (sv) sv.remove();
    var pts = series.map(function (s) { return s.rows.map(function (q) { return [+q[o.x], +q[o.y]]; }).filter(function (q) { return isFinite(q[0]) && isFinite(q[1]); }); });
    var mx = Math.max.apply(null, [o.minx || 0.1].concat(pts.map(function (p) { return p.length ? p[p.length - 1][0] : 0; })));
    var lg = o.log, x0 = lg ? 0.05 : 0, fx = function (v) { return lg ? l + (w - l - r) * Math.log(Math.max(v, x0) / x0) / Math.log(Math.max(mx, x0 * 2) / x0) : l + (w - l - r) * v / mx; }, fy = function (v) { return H - b - (H - t - b) * (Math.max(o.y0, Math.min(o.y1, v)) - o.y0) / (o.y1 - o.y0); };
    var h = '<svg viewBox="0 0 ' + w + ' ' + H + '" height="' + H + '">';
    o.ticks.forEach(function (v) { h += '<line x1="' + l + '" x2="' + (w - r) + '" y1="' + fy(v) + '" y2="' + fy(v) + '" stroke="var(--line)"/><text x="' + (l - 7) + '" y="' + (fy(v) + 4) + '" text-anchor="end">' + v + '</text>'; });
    var xt = []; if (lg) for (var v = 0.1; v <= mx * 1.001; v *= 10) xt.push(+v.toPrecision(1)); else { var stp = nice(mx / 5); for (v = 0; v <= mx * 1.001; v += stp) xt.push(+v.toFixed(3)); }
    xt.forEach(function (v) { h += '<text x="' + fx(v) + '" y="' + (H - 11) + '" text-anchor="middle">' + v + '</text>'; });
    h += '<text x="' + (w - r) + '" y="' + (H + 3) + '" text-anchor="end">' + o.xl + '</text>';
    pts.forEach(function (p, i) { if (p.length > 1) { h += '<path d="M' + p.map(function (q) { return fx(q[0]).toFixed(1) + ' ' + fy(q[1]).toFixed(1); }).join('L') + '" fill="none" stroke="' + series[i].c + '" stroke-width="2.4" stroke-linejoin="round"/>'; var e = p[p.length - 1]; h += '<circle cx="' + fx(e[0]) + '" cy="' + fy(e[1]) + '" r="4" fill="' + series[i].c + '"/>'; } });
    if (!pts.some(function (p) { return p.length > 1; })) h += '<text x="' + w / 2 + '" y="' + H / 2 + '" text-anchor="middle">' + (o.none || 'Fills in as the robots learn') + '</text>';
    h += '<line class="cx" y1="' + t + '" y2="' + (H - b) + '" stroke="var(--mut)" style="display:none"/></svg>'; el.insertAdjacentHTML('beforeend', h);
    var tip = el.querySelector('.tip'), cx = el.querySelector('.cx');
    el.onpointermove = function (e) {
      var bx = el.getBoundingClientRect(), px = e.clientX - bx.left, vx = lg ? x0 * Math.pow(mx / x0, (px - l) / (w - l - r)) : (px - l) / (w - l - r) * mx, s = '';
      pts.forEach(function (p, i) { if (!p.length || vx > p[p.length - 1][0] * 1.05) return; var q = p[0]; for (var k = 0; k < p.length; k++) { if (p[k][0] > vx) break; q = p[k]; } s += '<div>' + series[i].n + ': ' + q[1].toFixed(1) + o.u + '</div>'; });
      if (!s || vx < 0) { tip.style.display = cx.style.display = 'none'; return; }
      tip.innerHTML = '<div style="opacity:.7">' + vx.toFixed(vx < 1 ? 2 : 1) + ' ' + o.xu + '</div>' + s; tip.style.display = 'block'; tip.style.left = Math.min(px + 12, w - tip.offsetWidth - 4) + 'px'; tip.style.top = '18px'; cx.style.display = ''; cx.setAttribute('x1', px); cx.setAttribute('x2', px);
    };
    el.onpointerleave = function () { tip.style.display = cx.style.display = 'none'; };
  }
  function charts() {
    var S = IDS.map(function (i) { return { rows: rows(i), c: M[i].c, n: M[i].name }; }), t = st.x === 'minutes';
    plot('.p1', S, { x: st.x, y: 'distance_m', y0: 0, y1: 25, ticks: [0, 5, 10, 15, 20, 25], u: ' m', log: !t, xl: t ? 'minutes of learning' : 'million steps in MuJoCo (log scale)', xu: t ? 'min' : 'M steps', minx: 1, h: 270 });
    plot('.p2', S, { x: 'minutes', y: 'speed_match', y0: 0, y1: 100, ticks: [0, 25, 50, 75, 100], u: '%', xl: 'minutes of learning', xu: 'min', minx: 1 });
    plot('.p3', [{ rows: rows('supermimic').map(function (r) { return { minutes: r.minutes, f: r.wm_fit * 100 }; }), c: M.supermimic.c, n: 'Explained' }], { x: 'minutes', y: 'f', y0: 0, y1: 100, ticks: [0, 25, 50, 75, 100], u: '%', xl: 'minutes of learning', xu: 'min', minx: 1, none: 'Only SuperMimic has one' });
  }

  // ── numbers and words ───────────────────────────────────────────────────────────────────────────────────────────
  function sc(id) { return D.res && D.res.methods[id] && D.res.methods[id].scores; }
  function inf(id) { return (D.res && D.res.methods[id] && D.res.methods[id].info) || {}; }
  function last(id) { var r = rows(id); return r[r.length - 1]; }
  function at90(id) { var r = rows(id); for (var i = 0; i < r.length; i++) if (r[i].finish_pct >= 90) return r[i]; return null; }
  function words() {
    var a = sc('supermimic'), b = sc('ppo'), v = $('.verdict'), t;
    if (a && b) {
      var n = a.attempts, d = a.finish_pct - b.finish_pct, w = d >= 0 ? 'supermimic' : 'ppo', l = w === 'ppo' ? 'supermimic' : 'ppo', W = sc(w), Z = sc(l);
      if (!a.finish_pct && !b.finish_pct) { var fw = a.distance_m >= b.distance_m ? 'supermimic' : 'ppo', fl = fw === 'ppo' ? 'supermimic' : 'ppo'; t = 'Neither policy reaches the finish yet. ' + M[fw].name + ' gets furthest: ' + sc(fw).distance_m.toFixed(1) + ' m on average against ' + sc(fl).distance_m.toFixed(1) + ' m.'; }
      else if (Math.abs(d) < 3) t = (Math.min(a.finish_pct, b.finish_pct) >= 85 ? 'Both master the course: ' : 'Level on the course: ') + 'SuperMimic finishes ' + a.finish_pct + '% of ' + n + ' exam walks, PPO ' + b.finish_pct + '%.';
      else t = M[w].name + ' wins the course: it finishes ' + W.finish_pct + '% of ' + n + ' exam walks, ' + M[l].name + ' ' + Z.finish_pct + '%.';
      var qa = at90('supermimic'), qb = at90('ppo'), ia = inf('supermimic').env_steps_m, ib = inf('ppo').env_steps_m, X1 = function (r) { return r.toFixed(r >= 9.5 ? 0 : 1); };
      if (qa && qb) { var f = qa.minutes <= qb.minutes, A1 = f ? qa : qb, B1 = f ? qb : qa; t += ' ' + M[f ? 'supermimic' : 'ppo'].name + ' learned it faster: its test robots passed 90% after ' + Math.round(A1.minutes) + ' minutes, ' + M[f ? 'ppo' : 'supermimic'].name + '’s after ' + Math.round(B1.minutes) + '.' + (qa.env_steps_m < qb.env_steps_m ? ' SuperMimic needed ' + X1(qb.env_steps_m / qa.env_steps_m) + ' times fewer simulated steps to get there.' : ''); }
      else if (ia && ib && ib > ia) t += ' SuperMimic used ' + X1(ib / ia) + ' times fewer simulated steps.';
    } else if (a || b) { var o1 = a ? 'supermimic' : 'ppo', o2 = a ? 'ppo' : 'supermimic', q1 = at90(o1); t = M[o1].name + ' finishes ' + (a || b).finish_pct + '% of ' + (a || b).attempts + ' exam walks' + (q1 ? '; its test robots passed 90% after ' + Math.round(q1.minutes) + ' minutes.' : '.') + (ctx.run && ctx.run.active ? ' ' + M[o2].name + ' is learning now' + (last(o2) ? ': its test robots get ' + last(o2).distance_m.toFixed(1) + ' m along the course.' : '.') : ''); 
    } else if (ctx.run && ctx.run.active) { var la = last('supermimic'), lb = last('ppo'); t = la || lb ? 'Learning now. ' + [la && 'SuperMimic’s test robots get ' + la.distance_m.toFixed(1) + ' m along the course', lb && (la ? '' : '') + 'PPO’s get ' + lb.distance_m.toFixed(1) + ' m'].filter(Boolean).join(', ') + '.' : 'The robots are being set up on the GPU.'; }
    else t = 'Two copies of the same robot, two ways of learning. Run the flow to see which gets further.';
    v.textContent = t;
    var K = [['Finishes the course', function (s) { return s.finish_pct; }, function (x) { return x + '%'; }, 1], ['Time to finish', function (s) { return s.finish_time_s; }, function (x) { return x.toFixed(1) + ' s'; }, -1], ['Off the speed asked', function (s) { return s.speed_error_mps; }, function (x) { return x.toFixed(2) + ' m/s'; }, -1], ['Motor energy per metre', function (s) { return s.energy_j_per_m; }, function (x) { return Math.round(x) + ' J'; }, -1], ['Training to reach 90%', function (s, i) { var r = at90(i); return r && r.minutes; }, function (x) { return Math.round(x) + ' min'; }, -1], ['Steps to reach 90%', function (s, i) { var r = at90(i); return r && r.env_steps_m; }, function (x) { return Math.round(x) + ' M'; }, -1]];
    $('.kp').innerHTML = K.map(function (k) {
      var V = IDS.map(function (i) { var s = sc(i); if (s) return k[1](s, i); var l = last(i); if (!l) return null; return k[0] === 'Finishes the course' ? l.finish_pct : k[0] === 'Average distance' ? l.distance_m : /^Training|^Steps/.test(k[0]) ? k[1](null, i) : null; });
      var both = V[0] != null && V[1] != null && V[0] !== V[1] && sc('ppo') && sc('supermimic'), wi = both ? ((V[0] - V[1]) * k[3] > 0 ? 0 : 1) : -1;
      return '<div class="k"><span>' + k[0] + '</span>' + IDS.map(function (i, n) { return '<div style="--mc:' + M[i].c + '" class="' + (wi === n ? 'win' : '') + '"><em>' + M[i].name + '</em><strong>' + (V[n] == null ? '–' : k[2](V[n])) + '</strong></div>'; }).join('') + '</div>';
    }).join('');
    var ob = $('.ob');
    if (a || b) { var names = (a || b).obstacles; ob.innerHTML = names.map(function (o, i) { return '<div>' + esc(o.title) + '</div><div class="b">' + IDS.map(function (id) { var s = sc(id), q = s && s.obstacles[i], p = q ? q.overall_pct : 0; return '<div class="t" style="--mc:' + M[id].c + '" title="' + (q ? q.passed + ' of ' + s.attempts + ' attempts; ' + q.reached + ' got to it' : '') + '"><u style="width:' + p + '%"></u></div><div class="n">' + (q ? Math.round(p) + '%' : '–') + '</div>'; }).join('') + '</div>'; }).join(''); }
    else ob.innerHTML = '<span class="mut" style="grid-column:1/-1">Both robots sit the same exam after training: hundreds of walks from the start line, with noisy sensors, uneven motors and one shove.</span>';
    var act = ctx.run && ctx.run.active, lp = D.live.ppo.length, ls = D.live.supermimic.length, done = !!(a && b) && !act;
    var S = [['PPO', done || (act && D.fin.ppo), act && lp && !D.fin.ppo, M.ppo.c, last('ppo')], ['SuperMimic', done || (act && D.fin.supermimic), act && ls && !D.fin.supermimic, M.supermimic.c, last('supermimic')], ['Final exam', done, act && D.fin.exam, 'var(--ink)']];
    $('.steps').innerHTML = S.map(function (s) { return '<span class="stp ' + (s[1] ? 'ok' : s[2] ? 'on' : '') + '" style="--mc:' + s[3] + '"><i></i>' + s[0] + (s[2] && s[4] ? ' · ' + s[4].minutes.toFixed(0) + ' of ' + Math.round(s[4].of_minutes) + ' min' : '') + '</span>'; }).join('');
    var i1 = inf('ppo'), i2 = inf('supermimic');
    $('.foot').textContent = (i1.device ? 'Trained on ' + i1.device + ': PPO with ' + i1.robots + ' robots for ' + Math.round(i1.minutes) + ' minutes, SuperMimic with ' + i2.robots + ' robots for ' + Math.round(i2.minutes || 0) + ' minutes. ' : '') + 'One training of each method, so small differences may be luck. Each gets the recipe that suits it. Both are paid by the same reward; PPO also starts on flat ground and gets the marketplace walking recipe’s bonus for standing on one foot at a time, because without them it only learned to shuffle. SuperMimic here is a re-implementation for walking over obstacles of the method of Liao et al. (arXiv 2610.28480), which was made for imitating motion capture. Robot, motors and objects come from the EsaSim marketplace.';
  }
  D.fin = {};
  function ingest() {
    var inp = ctx.input('live') || {}, L = { ppo: [], supermimic: [] }; D.fin = {};
    (inp.stream || []).forEach(function (s) {
      var d = s.data; if (!d) return;
      if (s.channel === 'race' && L[d.method]) L[d.method].push(d);
      else if (s.channel === 'clip' && M[d.method]) { var o = D.clips[d.method]; if (!o || d.minutes >= o.minutes || d.minutes < 1) D.next = D.next || {}, D.next[d.method] = d; }
      else if (s.channel === 'stage') D.fin[d.done] = true, D.fin.exam = D.fin.exam || d.exam;
    });
    if (L.supermimic.length) D.fin.ppo = true;
    D.live = L;
    if (D.next && (!PL.dur || st.mode !== 'live' || PL.t >= PL.dur || !D.clips.ppo && !D.clips.supermimic)) { Object.assign(D.clips, D.next); D.next = null; }
    var fs = ((ctx.input('results') || {}).files || []).filter(function (x) { return /\.json$/.test(x.name); }), key = fs.map(function (f) { return (f.id || f.name) + ':' + (f.size || 0); }).join('|');
    if (fs.length && key !== D.resKey) {
      D.resKey = key;
      Promise.all(fs.map(function (f) { return ctx.files.json(f).catch(function () { return null; }); })).then(function (L) {
        var had = D.res && Object.keys(D.res.methods).length || 0, hadS = !!D.stress;
        L.forEach(function (j) { if (!j) return; if (j.format === 'g1race.stress/1') D.stress = j; else if (j.methods) { if (!D.res) D.res = { methods: {} }; Object.assign(D.res.methods, j.methods); D.res.course = j.course; } });
        if (D.res && Object.keys(D.res.methods).length > had) { st.mode = 'race'; PL.t = 0; } else if (D.stress && !hadS && !D.res) st.mode = 'fire';
        pick(); map(); all();
      });
    }
    pick();
  }
  function stress() {
    var X = D.stress, el = $('.stress'); el.hidden = !X; if (!X) return;
    var ids = IDS.filter(function (i) { return X.methods[i]; }), Q = function (i) { return X.methods[i]; }, f1 = function (x) { return x == null ? '–' : x.toFixed(1); };
    var K = [['Random hit half survive', function (q) { return q.shots.J50; }, function (x) { return f1(x) + ' N·s'; }, 1], ['Hit 80% survive', function (q) { return q.shots.J80; }, function (x) { return f1(x) + ' N·s'; }, 1], ['Steady again after a hit', function (q) { return q.shots.recovery_s; }, function (x) { return x.toFixed(2) + ' s'; }, -1], ['Course walked, conditions off', function (q) { return q.robustness; }, function (x) { return f1(x) + '%'; }, 1], ['Finishes the new course', function (q) { return q.new_course.finish_pct; }, function (x) { return x + '%'; }, 1]];
    $('.sk').innerHTML = K.map(function (k) { var V = ids.map(function (i) { return k[1](Q(i)); }), w = V.length > 1 && V[0] != null && V[1] != null && V[0] !== V[1] ? ((V[0] - V[1]) * k[3] > 0 ? 0 : 1) : -1; return '<div class="k"><span>' + k[0] + '</span>' + ids.map(function (i, n) { return '<div style="--mc:' + M[i].c + '" class="' + (w === n ? 'win' : '') + '"><em>' + M[i].name + '</em><strong>' + (V[n] == null ? '–' : k[2](V[n])) + '</strong></div>'; }).join('') + '</div>'; }).join('');
    var both = ids.length > 1, R = both && ids.map(function (i) { return Q(i).robustness_ci; }), apart = both && (R[0][0] > R[1][1] || R[1][0] > R[0][1]), bw = both && (Q(ids[0]).robustness > Q(ids[1]).robustness ? ids[0] : ids[1]);
    $('.sp').textContent = 'The trained policies, unchanged, in conditions they never met. They cannot see the projectiles, so this shows how they take a hit, not how they dodge.' + (both ? (apart ? ' ' + M[bw].name + ' keeps more of its ability overall.' : ' Overall the two are too close to call.') : '');
    plot('.s1', ids.map(function (i) { return { rows: Q(i).shots.curve, c: M[i].c, n: M[i].name }; }), { x: 'J', y: 'survive_pct', y0: 0, y1: 100, ticks: [0, 25, 50, 75, 100], u: '%', xl: 'strength of the hit (N·s)', xu: 'N·s', minx: X.jmax, h: 270 });
    // directions
    var cx = 160, cy = 146, mx = 10; ids.forEach(function (i) { Q(i).shots.by_direction.forEach(function (d) { if (d.J50 != null && isFinite(d.J50)) mx = Math.max(mx, Math.min(X.jmax || 60, d.J50)); }); }); mx = Math.ceil(mx / 10) * 10;
    var pt = function (deg, v) { var a = (deg - 90) * Math.PI / 180, r = 104 * Math.max(0, Math.min(mx, v)) / mx; return (cx - r * Math.cos(a - 0) * -1 * -1).toFixed(1) + ',' + (cy + r * Math.sin(a)).toFixed(1); }, h = '';
    [0.25, 0.5, 0.75, 1].forEach(function (k) { h += '<circle cx="' + cx + '" cy="' + cy + '" r="' + 104 * k + '" fill="none" stroke="var(--line)"/><text x="' + (cx + 3) + '" y="' + (cy - 104 * k + 11) + '">' + Math.round(mx * k) + '</text>'; });
    ids.forEach(function (i) { var P = Q(i).shots.by_direction.filter(function (d) { return d.J50 != null; }); h += '<polygon points="' + P.map(function (d) { return pt(d.deg, d.J50); }).join(' ') + '" fill="' + M[i].c + '" fill-opacity=".13" stroke="' + M[i].c + '" stroke-width="2.2" stroke-linejoin="round"/>'; P.forEach(function (d) { var q = pt(d.deg, d.J50).split(','); h += '<circle cx="' + q[0] + '" cy="' + q[1] + '" r="3.4" fill="' + M[i].c + '"><title>' + M[i].name + ': ' + d.J50 + ' N·s (' + (d.J50_ci || []).join(' to ') + ')</title></circle>'; }); });
    h += '<text x="160" y="28" text-anchor="middle">pushed forward</text><text x="160" y="270" text-anchor="middle">pushed back</text><text x="50" y="142" text-anchor="end">to its</text><text x="50" y="156" text-anchor="end">left</text><text x="270" y="142">to its</text><text x="270" y="156">right</text>';
    $('.polar').innerHTML = h;
    // one small chart an axis
    $('.sm').innerHTML = X.axes.map(function (a) {
      var W = 200, H = 112, l = 26, r = 8, t = 8, b = 20, n = a.levels.length, fx = function (i) { return l + (W - l - r) * i / (n - 1); }, fy = function (v) { return H - b - (H - t - b) * v / 100; }, g = '';
      [0, 50, 100].forEach(function (v) { g += '<line x1="' + l + '" x2="' + (W - r) + '" y1="' + fy(v) + '" y2="' + fy(v) + '" stroke="var(--line)"/><text x="' + (l - 4) + '" y="' + (fy(v) + 4) + '" text-anchor="end">' + v + '</text>'; });
      a.levels.forEach(function (v, i) { g += '<text x="' + fx(i) + '" y="' + (H - 4) + '" text-anchor="middle">' + v + '</text>'; });
      ids.forEach(function (i) { var q = Q(i).sweeps[a.key]; if (!q) return; g += '<polyline points="' + q.rows.map(function (e, k) { return fx(k) + ',' + fy(e.progress_pct); }).join(' ') + '" fill="none" stroke="' + M[i].c + '" stroke-width="2.2" stroke-linejoin="round"/>'; q.rows.forEach(function (e, k) { g += '<circle cx="' + fx(k) + '" cy="' + fy(e.progress_pct) + '" r="3.2" fill="' + M[i].c + '"><title>' + M[i].name + ' at ' + e.level + ': ' + e.progress_pct + '% of the course, ' + e.finish_pct + '% finish (' + e.ci.join(' to ') + ')</title></circle>'; }); });
      return '<div><h3>' + esc(a.title) + '</h3><small>' + esc(a.unit) + '; trained: ' + esc(a.trained) + '</small><svg viewBox="0 0 ' + W + ' ' + H + '">' + g + '</svg></div>';
    }).join('');
    // who hits whom
    var cell = function (a, m) { var c = X.cross[a + '>' + m]; return '<td style="color:' + M[m].c + '">' + (c ? f1(c.J50) + '<small>' + (c.J50_ci || []).join(' to ') + '</small>' : '–') + '</td>'; };
    $('.cx2').innerHTML = '<tr><th></th>' + ids.map(function (m) { return '<th>fired at ' + M[m].name + '</th>'; }).join('') + '</tr><tr><th>Random hits</th>' + ids.map(function (m) { var q = Q(m).shots; return '<td style="color:' + M[m].c + '">' + f1(q.J50) + '<small>' + (q.J50_ci || []).join(' to ') + '</small></td>'; }).join('') + '</tr>' + ids.map(function (a) { return '<tr><th>Learned on ' + M[a].name + '</th>' + ids.map(function (m) { return cell(a, m); }).join('') + '</tr>'; }).join('');
    var N = Q(ids[0]).new_course;
    $('.nc').innerHTML = N.obstacles.map(function (o, i) { return '<div>' + esc(o.title) + (o.seen ? '' : ' <span class="mut">(new)</span>') + '</div><div class="b">' + ids.map(function (id) { var q = Q(id).new_course, p = Math.round(100 * q.obstacles[i].passed / q.attempts); return '<div class="t" style="--mc:' + M[id].c + '"><u style="width:' + p + '%"></u></div><div class="n">' + p + '%</div>'; }).join('') + '</div>'; }).join('');
  }
  function all() { words(); charts(); stress(); press(); }
  function press() {
    [['.spd', String(st.speed)], ['.cam', st.cam], ['.mode', st.mode], ['.xax', st.x]].forEach(function (q) { $$(q[0] + ' button').forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.v === q[1]); }); });
    $('.play').textContent = PL.on ? 'Pause' : 'Play';
  }
  $$('.spd button').forEach(function (b) { b.onclick = function () { st.speed = +b.dataset.v; press(); save(); }; });
  $$('.cam button').forEach(function (b) { b.onclick = function () { st.cam = b.dataset.v; orb = { az: 0, el: 0, k: 1 }; press(); save(); }; });
  $$('.mode button').forEach(function (b) { b.onclick = function () { st.mode = b.dataset.v; PL.t = 0; pick(); save(); }; });
  $$('.xax button').forEach(function (b) { b.onclick = function () { st.x = b.dataset.v; charts(); press(); save(); }; });
  $('.snd').onclick = function () { st.sound = !st.sound; if (st.sound) audio(); else if (AU) AU.c.suspend(); sound(); save(); };
  if (st.sound) ctx.el.addEventListener('pointerdown', function () { if (st.sound) audio(); }, { once: true });          // (browsers play sound only after a click)
  sound(); if (ctx.debug) ctx.debug.ev = function () { return IDS.map(function (i) { var c = clipOf(i); return c && events(i, c); }); };
  $('.play').onclick = function () { PL.on = !PL.on; if (PL.on && PL.t >= PL.dur) PL.t = 0; press(); };
  $('.gr input[type=range]').oninput = function () { PL.t = this.value / 1000 * PL.dur; PL.on = false; press(); };
  try { start3d(); } catch (e) { say('This browser cannot draw 3D here: ' + e.message); }
  ingest(); map(); all(); requestAnimationFrame(frame);
  var tm = null; ctx.on('update', function () { if (tm) return; tm = setTimeout(function () { tm = null; ingest(); all(); }, 400); });
  ctx.on('run', function () { ingest(); all(); });
  ctx.on('resize', function () { map(); charts(); stress(); });
}
