// ── EsaSim block ──────────────────────────────────────────────────────
// G1 course · Dashboard (ws-g1-course-dashboard) · version 19 · view, JavaScript: function render(ctx)
// Trained G1s side by side, one lane for each method, on the obstacle course, an unseen course and moving ground: live in the page, while learning, in the exam and under stress, with every figure compar
// Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
// Saved: 2026-12-27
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
    supermimic: { name: 'SuperMimic', kind: 'learns a world model, then trains inside it', c: dark ? '#4cc2ff' : '#0077b6', hex: 0x4cc2ff, h: '#4cc2ff', y: 0 },
    csupermimic: { name: 'C-SuperMimic', kind: 'the same, with the motors’ energy in its goal', c: dark ? '#3ddc97' : '#0b7a4b', hex: 0x3ddc97, h: '#3ddc97', y: 0 },
    ppo: { name: 'PPO', kind: 'learns by trial and error in the simulator', c: dark ? '#f5a524' : '#b86e00', hex: 0xf5a524, h: '#f5a524', y: 0 },
    fastsac: { name: 'FastSAC', kind: 'trial and error too, but it reuses what it has seen', c: dark ? '#c79bff' : '#7440b8', hex: 0xc79bff, h: '#c79bff', y: 0 }
  }, IDS = ['supermimic', 'csupermimic', 'ppo', 'fastsac'], LANE = 3.5, ON = ['supermimic', 'ppo'];
  var st = Object.assign({ x: 'minutes', cam: 'follow', speed: 1, mode: null, sound: false, dots: true, off: {} }, ctx.state || {});
  var D = { course: null, live: {}, clips: {}, res: null, resKey: '' };
  var FIN = 25;
  // the tracks: the training course, the course nobody trained on, the moving ground
  function nc() { return st.mode === 'new' || (st.mode === 'try' && T.set.where === 'newc'); }
  function fin() { return nc() ? 27.6 : FIN; }
  function has(id) { return !st.off[id]; }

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
.gr .tags{position:absolute;top:12px;left:12px;right:12px;display:flex;justify-content:space-between;gap:8px;pointer-events:none}.gr .tags .tag{position:static;min-width:0}.gr .tags.n1,.gr .tags.n2{--mw:150px}.gr .who{display:inline-flex;gap:6px;flex-wrap:wrap}.gr .who button{display:inline-flex;align-items:center;gap:7px;border:1px solid var(--line);border-radius:8px;background:transparent;padding:6px 11px;font-size:13px;color:var(--mut)}.gr .who button::before{content:"";width:9px;height:9px;border-radius:50%;border:2px solid var(--mc)}.gr .who button[aria-pressed=true]{color:var(--ink);border-color:var(--mc)}.gr .who button[aria-pressed=true]::before{background:var(--mc)}\
.gr .msg{position:absolute;left:50%;top:98px;transform:translateX(-50%);background:rgba(9,13,20,.82);color:#eef4fb;border-radius:9px;padding:8px 14px;font-size:13px;max-width:80%;text-align:center}\
.gr .bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;padding:10px 12px;border-top:1px solid var(--line);background:var(--card)}\
.gr .seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}.gr .seg button{border:0;background:transparent;padding:6px 11px;font-size:13px;color:var(--mut)}.gr .seg button+button{border-left:1px solid var(--line)}\
.gr .seg button[aria-pressed=true]{background:var(--ink);color:var(--card)}.gr button:focus-visible{outline:2px solid var(--sm);outline-offset:1px}\
.gr .play{border:0;border-radius:8px;background:var(--ink);color:var(--card);padding:7px 0;width:76px;font-weight:600;font-size:13px}\
.gr .snd{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);border-radius:8px;background:transparent;padding:6px 11px;font-size:13px;color:var(--mut)}.gr .snd svg{width:16px;height:16px;fill:none;stroke:currentColor;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}.gr .snd[aria-pressed=true]{background:var(--ink);color:var(--card);border-color:var(--ink)}\
.gr input[type=range]{flex:1;min-width:120px;accent-color:var(--sm)}.gr .tm{font-variant-numeric:tabular-nums;color:var(--mut);font-size:13px;min-width:92px;text-align:right}\
.gr .try{padding:12px;border-top:1px solid var(--line);background:var(--card)}.gr .try .tr1{display:flex;gap:8px 10px;flex-wrap:wrap;align-items:center}.gr .try .tr1+.tr1{margin-top:10px}.gr .try .lb{font-size:13px;color:var(--mut)}\
.gr .try .sl{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px 18px;margin-top:12px}.gr .try label{display:block;font-size:13px;color:var(--mut)}.gr .try label b{float:right;color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}.gr .try label.off b{color:var(--mut);font-weight:400}.gr .try input[type=range]{display:block;width:100%;min-width:0;margin:6px 0 0;height:22px}\
.gr .try .go{border:0;border-radius:8px;background:var(--ink);color:var(--card);padding:8px 14px;font-weight:600;font-size:13px}.gr .try .th{border:1px solid #ff6b6b;border-radius:8px;background:transparent;padding:7px 12px;font-size:13px}.gr .try .th:hover{background:rgba(255,77,77,.16)}.gr .try .th:active{background:rgba(255,77,77,.35)}.gr .try .sc{font-size:13px;margin-top:12px;color:var(--mut)}.gr .try .sc b{color:var(--ink)}\
.gr .map{display:block;width:100%;height:128px;background:var(--card);border-top:1px solid var(--line)}.gr .map text{font-size:11px;fill:var(--mut)}.gr .map .hit{cursor:pointer;fill:transparent}.gr .map .hit:hover{fill:var(--mut);fill-opacity:.12}\
.gr .verdict{margin:18px 2px 12px;font-size:18px;line-height:1.4;max-width:75ch;font-weight:520;text-wrap:pretty}\
.gr .kp{display:grid;grid-template-columns:repeat(auto-fit,minmax(176px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:12px;overflow:hidden}\
.gr .k{background:var(--card);padding:13px 14px}.gr .k>span{font-size:13px;color:var(--mut)}.gr .k div{display:flex;justify-content:space-between;align-items:baseline;gap:6px;flex-wrap:wrap;margin-top:5px}.gr .k em{font-style:normal;font-size:13px;color:var(--mc)}\
.gr .k strong{white-space:nowrap;font-size:18px;font-weight:640;font-variant-numeric:tabular-nums}.gr .k .win strong::after{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--mc);margin-left:7px;vertical-align:middle}\
.gr .two{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:14px;margin-top:14px}@container (max-width:860px){.gr .tags{gap:5px;left:8px;right:8px}.gr .tags.n3 .tag,.gr .tags.n4 .tag{flex:1 1 0;padding:5px 7px;border-left-width:3px}.gr .tags.n3 .tag b,.gr .tags.n4 .tag b{font-size:11px;white-space:nowrap;letter-spacing:-.02em}.gr .tags.n4 .tag b{font-size:10px}.gr .tags.n3 .tag .big,.gr .tags.n4 .tag .big{font-size:15px}.gr .tags.n3 .tag small,.gr .tags.n4 .tag small{display:block;font-size:11px;line-height:1.25}.gr .two{grid-template-columns:minmax(0,1fr)}.gr .tag{min-width:0;padding:7px 10px}.gr .tag .big{font-size:18px}}\
.gr .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;min-width:0}.gr .ch{display:flex;justify-content:space-between;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:8px}\
.gr .plot{position:relative}.gr .plot svg{display:block;width:100%;overflow:visible}.gr .plot text{font-size:11px;fill:var(--mut)}.gr .tip{position:absolute;pointer-events:none;background:var(--ink);color:var(--card);padding:6px 9px;border-radius:7px;font-size:12px;white-space:nowrap;display:none;z-index:3}\
.gr .key{display:flex;gap:14px;font-size:13px}.gr .key span::before{content:"";display:inline-block;width:14px;height:3px;border-radius:2px;background:var(--mc);margin-right:6px;vertical-align:middle}\
.gr .ob{display:grid;grid-template-columns:minmax(110px,1.1fr) 2fr;gap:9px 12px;align-items:center;font-size:13px}.gr .ob .b{display:grid;grid-template-columns:1fr 44px;gap:3px 8px;align-items:center}.gr .ob .t{height:8px;border-radius:4px;background:var(--line);overflow:hidden}.gr .ob .t u{display:block;height:100%;background:var(--mc);border-radius:4px}.gr .ob .n{font-size:12px;font-variant-numeric:tabular-nums;text-align:right}\
.gr [hidden]{display:none!important}.gr .sh{font-size:19px;margin:26px 2px 2px}.gr .sp{margin:0 2px 12px;max-width:80ch}.gr .sm{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:16px 20px}.gr .sm h3{font-size:13px;font-weight:600;margin:0}.gr .sm small{color:var(--mut);font-size:12px}.gr .sm svg{display:block;width:100%;height:auto;margin-top:4px}.gr .sm text,.gr .polar text{font-size:11px;fill:var(--mut)}.gr .polar{display:block;width:100%;max-height:320px}\
.gr .cx2{border-collapse:collapse;width:100%;font-size:13px}.gr .cx2 th{font-weight:500;color:var(--mut);text-align:left;padding:7px 10px 7px 0}.gr .cx2 td{padding:7px 10px 7px 0;font-size:18px;font-weight:640;font-variant-numeric:tabular-nums;border-top:1px solid var(--line)}.gr .cx2 td small{display:block;font-weight:400;font-size:12px;color:var(--mut)}.gr .cx2 tr>th:first-child{border-top:1px solid var(--line);color:var(--ink)}.gr .cx2 tr:first-child>th{border-top:0}\
.gr .how{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:14px;margin-top:14px}.gr .how p{margin:6px 0 0;color:var(--mut);max-width:62ch}.gr .how .card{border-top:3px solid var(--mc)}\
.gr .foot{margin:14px 2px 0;color:var(--mut);font-size:13px;max-width:95ch}';
  ctx.el.innerHTML = '<style>' + css + '</style><div class="gr">' +
    '<div class="top"><div><h1>G1 obstacle course</h1><div class="mut sub">Same robot, same tracks, same training time on the same GPU. Different ways of learning.</div></div><div class="steps"></div></div>' +
    '<div class="hero"><canvas class="cv"></canvas><div class="tags"></div><div class="msg" hidden></div>' +
    '<div class="bar"><button class="play">Pause</button><span class="seg spd"><button data-v="0.5">0.5×</button><button data-v="1">1×</button><button data-v="2">2×</button><button data-v="4">4×</button></span>' +
    '<input type="range" min="0" max="1000" value="0" aria-label="Time in the race"><span class="tm"></span>' +
    '<span class="seg mode"><button data-v="try">Try it live</button><button data-v="race">Obstacle course</button><button data-v="new">Unseen course</button><button data-v="ground">Moving ground</button><button data-v="fire">Under fire</button><button data-v="trap">Learning trap</button><button data-v="live">While learning</button></span><span class="seg lvl" hidden><button data-v="1">Level 1</button><button data-v="2">2</button><button data-v="3">3</button><button data-v="4">4</button></span>' +
    '<span class="who" role="group" aria-label="Robots shown"></span><button class="snd eye" aria-pressed="false" title="The 45 points of the ground each policy is given, around the robot">Sensed ground</button><button class="snd aud" aria-pressed="false"></button><span class="seg cam"><button data-v="follow">Follow</button><button data-v="side">Side</button><button data-v="front">Front</button><button data-v="over">Course</button></span></div>' +
    '<div class="try" hidden></div>' +
    '<svg class="map" preserveAspectRatio="none" role="img" aria-label="The course from the side, with the robots"></svg></div>' +
    '<p class="verdict"></p><div class="kp"></div>' +
    '<div class="two"><div class="card"><div class="ch"><h2>How far the test robots get</h2><span class="seg xax"><button data-v="minutes">by training time</button><button data-v="env_steps_m">by simulated steps</button></span></div><div class="key"></div><div class="plot p1"><div class="tip"></div></div></div>' +
    '<div class="card"><div class="ch"><h2>Obstacles cleared in the final exam</h2></div><div class="ob"></div></div></div>' +
    '<div class="two"><div class="card"><div class="ch"><h2>Keeping the speed asked, while learning</h2></div><div class="plot p2"><div class="tip"></div></div></div><div class="card"><div class="ch"><h2>How well the world model predicts</h2></div><div class="plot p3"><div class="tip"></div></div></div></div>' +
    '<section class="stress" hidden><h2 class="sh">Beyond what they were trained for</h2><p class="mut sp"></p><div class="kp sk"></div>' +
    '<div class="two"><div class="card"><div class="ch"><h2>Surviving one thrown ball, by how hard it hits</h2></div><div class="key"></div><div class="plot s1"><div class="tip"></div></div></div><div class="card"><div class="ch"><h2>Hit that topples half of them, by direction</h2></div><svg class="polar" viewBox="0 0 320 290"></svg></div></div>' +
    '<div class="card" style="margin-top:14px"><div class="ch"><h2>How far they get as one thing goes wrong</h2><span class="mut" style="font-size:13px">share of the course walked; the leftmost point is the trained condition</span></div><div class="sm"></div></div>' +
    '<div class="two"><div class="card"><div class="ch"><h2>The trap that learns</h2></div><p class="mut" style="margin:0 0 10px;max-width:62ch">It throws volleys of balls, keeps what worked, and searches for the smallest hit that topples each robot. Then it fires at all of them. The number is the hit half of the robots survive, in N·s.</p><table class="cx2"></table></div><div class="card"><div class="ch"><h2>A course they have never seen</h2></div><div class="ob nc"></div></div></div>' +
    '<div class="two mv" hidden><div class="card"><div class="ch"><h2>Finishing while the ground moves</h2></div><p class="mut" style="margin:0 0 6px;max-width:62ch">A bridge that changes slope, steps that rise and fall, plates that roll and slide. Each part starts when the robot reaches it, the same way for all. Level 0 stands still.</p><div class="plot s2"><div class="tip"></div></div></div><div class="card"><div class="ch"><h2>Whole jobs, several things off at once</h2></div><table class="cx2 ms"></table></div></div></section>' +
    '<div class="how"><div class="card" style="--mc:var(--sm)"><h2>SuperMimic</h2><p>Every step in MuJoCo is stored. A network learns from them how the G1’s joints, body and feet respond to an action on the ground beneath it. The policy then practises 24 steps ahead inside that network, and the error flows back through the predicted physics to say how each action should change.</p></div>' +
    '<div class="card" style="--mc:var(--ppo)"><h2>PPO</h2><p>Thousands of G1s try actions with random variation in MuJoCo. Actions that turned out better than expected become more likely, a small step at a time. It never knows why an action worked, so it needs many more tries, but it has no model that can be wrong.</p></div>' +
    '<div class="card" style="--mc:' + M.csupermimic.c + '"><h2>C-SuperMimic</h2><p>Compensated SuperMimic. It learns like SuperMimic until nearly every test robot finishes. From then on the power its motors draw costs reward, a little more each minute, so it looks for a way of walking that gets there on less energy.</p></div>' +
    '<div class="card" style="--mc:' + M.fastsac.c + '"><h2>FastSAC</h2><p>Trial and error like PPO, but it keeps what thousands of G1s have lived through and learns from it again and again. Two networks judge how good an action was, and it is rewarded for staying varied while it learns.</p></div></div>' +
    '<p class="foot"></p></div>';
  var $ = function (q) { return ctx.el.querySelector(q); }, $$ = function (q) { return Array.prototype.slice.call(ctx.el.querySelectorAll(q)); };
  var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); };
  function save() { try { ctx.saveState && ctx.saveState({ x: st.x, cam: st.cam, speed: st.speed, mode: st.mode, sound: st.sound, dots: st.dots, off: st.off }); } catch (e) { } }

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
      var m = M[id], w = 2.9, Ln = new THREE.Group(), gate = new THREE.Group(), g = bot[id] = { root: new THREE.Group(), j: [], body: new THREE.Group(), lane: Ln, gate: gate, obj: new THREE.Group(), objN: new THREE.Group() }; s.add(Ln); Ln.add(gate); Ln.add(g.obj); Ln.add(g.objN); g.objN.visible = false;
      var ln = new THREE.Mesh(new THREE.PlaneGeometry(38.5, w), new THREE.MeshStandardMaterial({ color: 0x263143, roughness: 0.85 })); ln.position.set(9.75, 0, -0.006); ln.receiveShadow = true; Ln.add(ln);
      [-1, 1].forEach(function (k) { var e = new THREE.Mesh(new THREE.BoxGeometry(38.5, 0.035, 0.012), new THREE.MeshBasicMaterial({ color: m.hex })); e.position.set(9.75, k * w / 2, 0); Ln.add(e); });
      for (var x = 0; x <= FIN; x += 5) { var tk = new THREE.Mesh(new THREE.PlaneGeometry(x === 0 || x === FIN ? 0.09 : 0.025, w), new THREE.MeshBasicMaterial({ color: x === 0 || x === FIN ? 0xffffff : 0x5a6a82 })); tk.position.set(x === FIN ? 0 : x, 0, -0.002); (x === FIN ? gate : Ln).add(tk); }
      [-1, 1].forEach(function (k) { var p = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 2.1, 16), new THREE.MeshStandardMaterial({ color: 0xdfe6ef, metalness: 0.6, roughness: 0.35 })); p.rotation.x = Math.PI / 2; p.position.set(0, k * w / 2, 1.05); p.castShadow = true; gate.add(p); });
      var bn = new THREE.Mesh(new THREE.BoxGeometry(0.06, w + 0.07, 0.46), new THREE.MeshStandardMaterial({ color: m.hex, emissive: m.hex, emissiveIntensity: 0.35, roughness: 0.6 })); bn.position.set(0, 0, 2.1); gate.add(bn); gate.position.x = FIN;
      var tc = document.createElement('canvas'); tc.width = 1024; tc.height = 160; var tx = tc.getContext('2d');
      tx.fillStyle = m.h; tx.fillRect(0, 0, 1024, 160); tx.fillStyle = '#0b1018'; tx.textAlign = 'center'; tx.textBaseline = 'middle'; tx.font = '800 118px Inter, system-ui, "Segoe UI", sans-serif'; tx.fillText(m.name, 512, 86);
      var tt = new THREE.CanvasTexture(tc); if (THREE.SRGBColorSpace) tt.colorSpace = THREE.SRGBColorSpace; tt.anisotropy = r.capabilities.getMaxAnisotropy();
      [-1, 1].forEach(function (k) { var f = new THREE.Mesh(new THREE.PlaneGeometry(w + 0.07, 0.46), new THREE.MeshBasicMaterial({ map: tt, toneMapped: false, fog: false })); f.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3(0, k, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(k, 0, 0))); f.position.set(k * 0.033, 0, 2.1); gate.add(f); });
      g.root.visible = false; s.add(g.root); g.root.add(g.body);
      g.ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.35, 56), new THREE.MeshBasicMaterial({ color: m.hex, transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthWrite: false })); g.ring.visible = false; s.add(g.ring);
      g.shots = [0, 1, 2].map(function (k) {
        var q = k < 2 ? new THREE.Mesh(new THREE.SphereGeometry(0.11, 28, 20), new THREE.MeshStandardMaterial({ color: 0xff4d4d, roughness: 0.45, emissive: 0x7a0d0d, emissiveIntensity: 0.5 })) : new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.3, 0.3), new THREE.MeshStandardMaterial({ color: 0xc89b66, roughness: 0.9 }));
        q.castShadow = true; q.visible = false; s.add(q); return q;
      });
    });
    objects(OBJ, 'obj');
    loadRobot(); orbit();
  }
  // a course's objects, once from the assets and then in every lane
  var OBN = [['doorway-threshold', 2], ['pallet-euro', 4], ['stairs-pyramid-up-down', 7.2], ['ramp-wave', 11.8], ['speed-bump', 15], ['stepping-stones-6', 17.8], ['stairs-bridge-up-over-down', 22.2], ['platform-low-2x2', 26.2]];
  function objects(L, slot) {
    if (objects[slot]) return; objects[slot] = true;
    L.forEach(function (o) {
      var put = function (h) { h.traverse(function (q) { if (q.isMesh) q.castShadow = q.receiveShadow = true; }); IDS.forEach(function (id, i) { var c = i ? h.clone() : h; c.position.set(o[1], 0, 0); bot[id][slot].add(c); }); };
      var a = find(new RegExp('(^|/)' + o[0] + '_\\d+\\.glb$')); if (!a || !AD.GLTFLoader) return boxes(o, put);
      ctx.assets.buffer(a).then(function (b) { new AD.GLTFLoader().parse(b, '', function (gl) { var h = new THREE.Group(); gl.scene.rotation.x = Math.PI / 2; h.add(gl.scene); put(h); }, function () { boxes(o, put); }); }, function () { boxes(o, put); });
    });
  }
  function boxes(o, put) {
    var a = find(new RegExp('(^|/)' + o[0] + '_\\d+\\.prop\\.json$')); if (!a) return;
    ctx.assets.json(a).then(function (p) { var h = new THREE.Group(); (p.geoms || []).forEach(function (g) { var q = new THREE.Mesh(g.type === 'box' ? new THREE.BoxGeometry(2 * g.half_size[0], 2 * g.half_size[1], 2 * g.half_size[2]) : new THREE.CylinderGeometry(g.radius, g.radius, 2 * g.half_height, 32).rotateX(Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0x8b95a5, roughness: 0.85 })); q.position.set(g.pos[0], g.pos[1], g.pos[2]); if (g.euler) q.rotation.set(g.euler[0], g.euler[1], g.euler[2], 'ZYX'); h.add(q); }); put(h); });
  }
  // which robots are on show, and their lanes side by side
  function can(id) { if (st.mode === 'try') return T.has(id); if (st.mode !== 'live') return !!clipOf(id); return !!D.clips[id] || !!(D.live[id] || []).length; }
  function lanes() {
    var A = IDS.filter(can); if (!A.length) A = st.mode === 'try' && !T.S ? ['supermimic', 'csupermimic', 'ppo'] : ['supermimic', 'ppo'];
    var w = $('.who'), key = A.join() + '|' + A.map(has).join(); if (w._k !== key) { w._k = key; w.hidden = A.length < 2; w.innerHTML = A.map(function (i) { return '<button data-v="' + i + '" style="--mc:' + M[i].c + '" aria-pressed="' + has(i) + '">' + M[i].name + '</button>'; }).join(''); $$('.who button').forEach(function (b) { b.onclick = function () { var i = b.dataset.v; if (has(i) && ON.length < 2) return; st.off[i] = has(i); if (!st.off[i]) delete st.off[i]; if (st.mode === 'try' && T.S && has(i)) { lanes(); T.start(T.at); } else if (st.mode === 'try' && T.bots[i]) { T.bots[i].free(); delete T.bots[i]; delete T.clip[i]; } pick(); save(); }; }); }
    var B = A.filter(has); if (!B.length) B = A; ON = B;
    var tg = $('.tags'), k2_ = B.join(); if (tg._k !== k2_) { tg._k = k2_; tg.className = 'tags n' + B.length; tg.innerHTML = B.map(function (i) { return '<div class="tag t-' + i + '" style="--mc:' + M[i].h + '"></div>'; }).join(''); map(); }
    IDS.forEach(function (id) { var g = bot[id], k = B.indexOf(id); if (k >= 0) M[id].y = ((B.length - 1) / 2 - k) * LANE; if (g) { g.lane.visible = k >= 0; g.lane.position.y = M[id].y; g.gate.position.x = fin(); g.lane.updateMatrixWorld(true); if (k < 0) { g.root.visible = g.ring.visible = false; if (g.dots) g.dots.visible = false; g.shots.forEach(function (q) { q.visible = false; }); } } });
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
  // ── the live simulation: MuJoCo (WebAssembly) and the trained policies, in this page ─────────────────────────────────
  function Sim(MJ, kit) {
    var DT = 0.02, PI2 = 2 * Math.PI;
    function raw(b) { var s = atob(b), u = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return u; }
    ['course', 'ground', 'newc'].forEach(function (k) { if (!kit[k]) return;
      var K = kit[k]; if (K.model) return;
      var f = '/' + k + '.mjb'; MJ.FS.writeFile(f, raw(K.mjb)); K.model = MJ.MjModel.from_binary_path(f, new MJ.MjVFS()); MJ.FS.unlink(f); K.mjb = null;
      if (K.H) K.H = new Int16Array(raw(K.H).buffer);
    });
    function half(u) { var f = new Float32Array(u.length); for (var i = 0; i < u.length; i++) { var h = u[i], e = (h >> 10) & 31, m = h & 1023; f[i] = (h & 32768 ? -1 : 1) * (e ? Math.pow(2, e - 15) * (1 + m / 1024) : m * 5.960464477539063e-8); } return f; }
    // a network: normalised observations through three hidden layers (ELU) to 29 joint targets
    function Net(p) {
      var v = half(new Uint16Array(raw(p.w).buffer)), o = 0, L = [], i;
      for (i = 0; i < p.shapes.length; i += 2) { var s = p.shapes[i], n = s[0], m = s[1]; L.push({ n: n, m: m, W: v.subarray(o, o + n * m), b: v.subarray(o + n * m, o + n * m + n), y: new Float32Array(n) }); o += n * m + n; }
      var no = L[0].m, mean = v.subarray(o, o + no), sd = v.subarray(o + no, o + 2 * no), x0 = new Float32Array(no);
      return function (ob) {
        for (var i = 0; i < no; i++) x0[i] = Math.max(-5, Math.min(5, (ob[i] - mean[i]) / sd[i]));
        var x = x0;
        L.forEach(function (l, k) { var W = l.W, y = l.y, m = l.m, last = k === L.length - 1; for (var i = 0, w = 0; i < l.n; i++) { var s = l.b[i]; for (var j = 0; j < m; j++, w++) s += W[w] * x[j]; y[i] = last ? s : s > 0 ? s : Math.expm1(s); } x = y; });
        var a = new Float64Array(29); for (i = 0; i < 29; i++) a[i] = Math.max(-5, Math.min(5, x[i])); return a;
      };
    }
    function rnd(seed) { return function () { seed = (seed + 0x6D2B79F5) | 0; var t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
    var GX = [-0.2, -0.05, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0], GY = [-0.3, -0.15, 0, 0.15, 0.3], ST = []; for (var q = 0; q < 16; q++) ST.push(1.2 + 1.7 * q);

    // one robot on its lane. set: hit (N·s), grip, strength, delay (ms), weight (kg), noise, level, speed; seed: the same for both lanes, so both get the same trial
    function Robot(policy, where, set, seed) {
      var K = kit[where], SA = K.sa || K.qa, SV = K.sv || K.va, m = K.model, d = new MJ.MjData(m), net = Net(policy), me = this, R1 = rnd(seed), R2 = rnd(seed * 7 + 13);
      var fr = K.fr || (K.fr = Float64Array.from(m.geom_friction)), i;
      var prev = new Float64Array(29), tgt = new Float64Array(29), ap = new Float64Array(29), Q = [], kp = K.kp.slice(), kd = K.kd.slice(), pk = K.peak.slice(), dl = set.exact ? K.delay : Math.round((K.delay_ms + 8 * R1()) / 4), o = new Float64Array(148), phase, t = 0;
      if (!set.exact) for (i = 0; i < 29; i++) { kp[i] *= 1 + 0.1 * (2 * R1() - 1); kd[i] *= 1 + 0.1 * (2 * R1() - 1); pk[i] *= 1 + 0.1 * (2 * R1() - 1); }
      MJ.mj_resetData(m, d);
      var qp = d.qpos, qv = d.qvel, x = set.exact ? -0.2 : -0.4 + 0.4 * R1(), y = set.exact ? 0 : -0.05 + 0.1 * R1(), yaw = set.exact ? 0 : -0.05 + 0.1 * R1(), h0 = 0; if (set.from != null) x = set.from + 0.2 * R1();
      for (i = 0; i < K.q0.length; i++) qp[i] = K.q0[i];
      qp[0] = x; qp[1] = y; qp[2] = K.stand + 0.01; qp[3] = Math.cos(yaw / 2); qp[4] = qp[5] = 0; qp[6] = Math.sin(yaw / 2);
      for (i = 0; i < 29; i++) prev[i] = tgt[i] = qp[K.jq[i]];
      function views() { qp = d.qpos; qv = d.qvel; me.qpos = qp; }          // (the simulator's memory can move when it grows)
      phase = set.exact || R1() < 0.5 ? 0 : Math.PI;
      var plan = ST.map(function () { return PI2 * R1(); }), nxt = 0, last = -1, P = K.parts, pq = P && P.map(function () { return 0; }), pt = P && P.map(function () { return -1; }), ph = PI2 * R1(), un = P && P.map(function () { return 2 * R1() - 1; });
      this.walked = 0; this.state = 'walking'; this.t = 0; this.hits = 0;
      function place(i, s) {
        var p = P[i], A = K.amp[p.sec][set.level | 0], om = PI2 / K.period[p.sec][set.level | 0], e = Math.max(0, Math.min(0.6, s)) / 0.6; e = e * e * (3 - 2 * e);
        var v = (p.sec === 'uneven' ? un[i] : e * Math.sin(om * Math.max(0, s) + ph + p.shift)) * A;
        return /ramp/.test(p.kind) ? Math.asin(Math.max(0, Math.min(0.9, (p.top + v) / p.len))) : p.kind === 'roll' ? v * Math.PI / 180 : v;
      }
      function high(x, y) {
        if (P) {
          var z = 0; if (Math.abs(y) > K.width / 2) return 0;
          for (var i = 0; i < P.length; i++) { var p = P[i], v = pq[i], h = -1; if (p.kind === 'rampup') { if (x >= p.x && x <= p.x + p.len * Math.cos(v)) h = (x - p.x) * Math.tan(v); } else if (p.kind === 'rampdn') { if (x <= p.x && x >= p.x - p.len * Math.cos(v)) h = (p.x - x) * Math.tan(v); } else if (Math.abs(x - p.x) <= p.len / 2) h = p.top + (p.kind === 'roll' ? y * Math.tan(v) : p.kind === 'lift' ? v : 0); if (h > z) z = h; }
          return z;
        }
        var u = Math.max(0, Math.min(K.nx - 1.001, (x - K.x0) / K.res)), w = Math.max(0, Math.min(K.ny - 1.001, (y - K.y0) / K.res)), a = u | 0, b = w | 0, k = b * K.nx + a, H = K.H; u -= a; w -= b;
        return ((H[k] * (1 - u) + H[k + 1] * u) * (1 - w) + (H[k + K.nx] * (1 - u) + H[k + K.nx + 1] * u) * w) / 1000;
      }
      this.high = high;
      function parts() { for (var i = 0; i < P.length; i++) { qp[K.qa[i]] = pq[i]; } }
      if (P) { for (i = 0; i < P.length; i++) pq[i] = place(i, -1); parts(); }
      while (set.auto !== false && nxt < ST.length && ST[nxt] < x + 0.3) nxt++;
      MJ.mj_forward(m, d);
      function rot() { var a = qp[3], b = qp[4], c = qp[5], e = qp[6], n = Math.hypot(a, b, c, e) || 1; a /= n; b /= n; c /= n; e /= n; return [1 - 2 * (c * c + e * e), 2 * (b * c - a * e), 2 * (b * e + a * c), 2 * (b * c + a * e), 1 - 2 * (b * b + e * e), 2 * (c * e - a * b), 2 * (b * e - a * c), 2 * (c * e + a * b), 1 - 2 * (b * b + c * c)]; }
      // a projectile that meets the torso 0.24 s from now with the momentum J, relative to the robot
      this.fire = function (k, az, J) {
        if (!K.mass || !(J > 0)) return; var R = rot(), n = Math.hypot(R[0], R[3]) || 1, c = R[0] / n, s = R[3] / n, T = 0.24, V = Math.max(0.5, J / K.mass[k]), dx = c * Math.cos(az) - s * Math.sin(az), dy = s * Math.cos(az) + c * Math.sin(az), a = SA[k], b = SV[k];
        qp[a] = qp[0] + R[2] * 0.25 - dx * (V * T + 0.18); qp[a + 1] = qp[1] + R[5] * 0.25 - dy * (V * T + 0.18); qp[a + 2] = qp[2] + R[8] * 0.25; qp[a + 3] = 1; qp[a + 4] = qp[a + 5] = qp[a + 6] = 0;
        qv[b] = dx * V + qv[0]; qv[b + 1] = dy * V + qv[1]; qv[b + 2] = 9.81 * T / 2; qv[b + 3] = qv[b + 4] = qv[b + 5] = 0; me.hits++; last = k;
      };
      // from the page: one of the two balls
      this.push = function (az, J) { if (!qp.length) views(); me.fire(last === 0 ? 1 : 0, az, J); };
      this.obs = function () {
        var R = rot(), n = Math.sqrt(R[0] * R[0] + R[3] * R[3] + 1e-6), c = R[0] / n, s = R[3] / n, vx = qv[0], vy = qv[1], vz = qv[2], k = 0, i, j;
        o[k++] = R[0] * vx + R[3] * vy + R[6] * vz; o[k++] = R[1] * vx + R[4] * vy + R[7] * vz; o[k++] = R[2] * vx + R[5] * vy + R[8] * vz;
        for (i = 3; i < 6; i++) o[k++] = qv[i] * 0.25;
        o[k++] = -R[6]; o[k++] = -R[7]; o[k++] = -R[8]; o[k++] = set.speed || 0.6; o[k++] = 0; o[k++] = Math.max(-0.6, Math.min(0.6, -Math.atan2(s, c) - 0.8 * qp[1]));
        for (i = 0; i < 29; i++) o[k++] = qp[K.jq[i]] - K.default[i];
        for (i = 0; i < 29; i++) o[k++] = Math.max(-60, Math.min(60, qv[K.jv[i]])) * 0.05;
        for (i = 0; i < 29; i++) o[k++] = ap[i];
        o[k++] = Math.cos(phase); o[k++] = Math.cos(phase + Math.PI); o[k++] = Math.sin(phase); o[k++] = Math.sin(phase + Math.PI);
        var un = 0; for (i = 0; i < 9; i++) for (j = 0; j < 5; j++) { var h = qp[2] - high(qp[0] + c * GX[i] - s * GY[j], qp[1] + s * GX[i] + c * GY[j]) - K.stand, q = i * 5 + j; if (q >= 5 && q < 15) un += h / 10; o[k++] = Math.max(-1, Math.min(1, h)); }
        me.under = un; me.up = R[8]; return o;
      };
      this.step = function () {
        if (!qp.length) views();
        var ob = me.obs(), i, k; if (!set.exact) for (i = 0; i < 148; i++) ob[i] += (2 * R2() - 1) * K.noise[i] * (set.noise == null ? 1 : set.noise);
        var vx = Math.max(0, qv[0]);
        if (K.mass && me.state === 'walking') while (nxt < ST.length && qp[0] + vx * 0.24 >= ST[nxt]) { if (set.hit > 0) me.fire(nxt % 3, plan[nxt], set.hit); nxt++; }
        var a = net(ob); ap.set(a); Q.unshift(a); if (Q.length > 5) Q.pop(); a = Q[Math.min(Q.length - 1, Math.round((set.delay || 0) / 20))]; if (set.delay) ap.set(a);
        prev.set(tgt); for (i = 0; i < 29; i++) tgt[i] = K.default[i] + a[i] * K.act_scale[i];
        if (P) for (i = 0; i < P.length; i++) { var s1 = pt[i] >= 0 ? pt[i] + DT : qp[0] >= P[i].begin ? 0 : -1, q1 = place(i, s1); qp[K.qa[i]] = pq[i]; qv[K.va[i]] = (q1 - pq[i]) / DT; pt[i] = s1; pq[i] = q1; }
        var gf = m.geom_friction, g = set.grip == null ? 1 : set.grip; if (K.g !== g) { for (i = 0; i < fr.length; i += 3) gf[i] = fr[i] * g; K.g = g; }
        d.xfrc_applied[6 * K.torso + 2] = -9.81 * (set.weight || 0);
        var ct = d.ctrl, sg = set.strength == null ? 1 : set.strength;
        for (k = 0; k < K.n_sub; k++) {
          for (i = 0; i < 29; i++) { var v = qv[K.jv[i]], T = k < dl ? prev[i] : tgt[i], tau = kp[i] * (T - qp[K.jq[i]]) - kd[i] * v, av = Math.abs(v), p = pk[i] * sg, lim = tau * v > 0 && av > K.wk[i] ? Math.max(0, p * (K.w0[i] - av) / (K.w0[i] - K.wk[i])) : p; ct[i] = Math.max(-lim, Math.min(lim, tau)) + K.kd[i] * v; }
          MJ.mj_step(m, d);
        }
        phase = (phase + PI2 * DT * 1.375) % PI2; t++; me.t = t * DT;
        if (me.state === 'walking') { me.obs(); if (qp[0] > me.walked) me.walked = qp[0]; if (qp[0] > K.finish) me.state = 'finished'; else if (me.under < -0.27 || me.up < 0.5 || Math.abs(qp[1]) > 1 || !isFinite(qp[0])) me.state = 'fell'; }
      };
      this.frame = function () { var f = [], i, k; for (i = 0; i < 36; i++) f.push(qp[i]); if (P) for (i = 0; i < P.length; i++) f.push(pq[i]); if (K.mass) for (k = 0; k < 3; k++) for (i = 0; i < 3; i++) f.push(qp[SA[k] + i]); return f; };
      this.qpos = qp; this.free = function () { if (d) d.delete(); d = null; };
    }
    this.Robot = Robot; this.kit = kit;
  }
  // ── try it live: the trained robots, simulated here, in conditions set by hand ───────────────────────────────────────
  var T = {
    S: null, bots: {}, clip: {}, seed: 1, n: 0, score: {}, key: '', busy: false, wait: 0, step: {},
    set: { where: 'course', level: 2, J: 25, auto: false, grip: 1, strength: 1, delay: 0, weight: 0, noise: 1, speed: 0.6, hit: 0 },
    file: function (n) { return ctx.assets.list().filter(function (a) { return a.name.split('/').pop() === n; })[0]; },
    kit: function () { return T.file('g1-live.json.gz') && T.file('mujoco.js.gz') && T.file('mujoco.wasm.gz'); },
    open: function () {
      if (!T.ui) T.panel();
      if (T.S) { scene(); say(''); if (!Object.keys(T.clip).length) T.start(); return; }
      say(T.err || 'Loading the simulator and the trained policies (about 7 MB).'); if (T.busy || T.err) return; T.busy = true;
      var get = function (n, how) { return ctx.assets.buffer(T.file(n)).then(function (b) { return new Response(new Response(b).body.pipeThrough(new DecompressionStream('gzip')))[how](); }); };
      Promise.all([get('mujoco.js.gz', 'text'), get('mujoco.wasm.gz', 'arrayBuffer'), get('g1-live.json.gz', 'json')]).then(function (q) {
        var js = q[0].replace(/export default (\w+);?\s*$/, 'return $1;').replace(/import\.meta\.url/g, '"https://localhost/"');
        return new Function(js)()({ wasmBinary: q[1], locateFile: function (f) { return f; }, print: function () { }, printErr: function (t) { console.warn(t); } }).then(function (MJ) { T.S = new Sim(MJ, q[2]); });
      }).then(function () { T.busy = false; T.seeds(); if (st.mode === 'try') { scene(); map(); T.start(); } }).catch(function (e) { T.busy = false; T.err = 'The live simulation could not start here: ' + (e && e.message || e); if (st.mode === 'try') say(T.err); });
    },
    has: function (id) { return !!T.S && T.S.kit.policies.some(function (q) { return q.method === id && q.seed === T.seed; }); },
    fresh: function () { T.clip = {}; IDS.forEach(function (i) { if (T.bots[i]) T.bots[i].free(); }); T.bots = {}; },
    // both robots start again; at: a place on the course to start in front of (default: the start line)
    start: function (at) {
      if (!T.S) return; T.fresh(); var w = T.set.where, K = T.S.kit, sd = 1 + Math.floor(Math.random() * 1e9); T.set.from = null; T.at = null;
      if (at != null && at > 0) { T.at = at; T.set.from = T.flat(at); }
      if (w === 'newc' && !K.newc) w = T.set.where = 'course'; lanes();
      ON.forEach(function (id) {
        var p = K.policies.filter(function (q) { return q.method === id && q.seed === T.seed; })[0]; if (!p) return;
        var r = T.bots[id] = new T.S.Robot(p, w, T.set, sd); T.clip[id] = { fps: 50, frames: [r.frame()], state: 'walking' }; T.step[id] = null;
      });
      PL.t = 0; PL.dur = 0.02; PL.on = true; T.done = 0; T.clean = T.at == null; G.init = false; scene(); say(''); T.tally(); press();
    },
    flat: function (at) {          // the nearest level spot before a place
      var r = null, x = at - 0.9, w = T.set.where; if (w === 'ground') { var g = T.S.kit.ground.meta.sections.filter(function (q) { return at >= q.from - 0.1 && at <= q.to + 0.1; })[0]; return g ? g.from - 0.75 : 0; }
      for (; x > 0; x -= 0.1) { r = Math.max(ground(x - 0.25), ground(x), ground(x + 0.2), ground(x + 0.45)); if (r < 0.005) return x; } return 0;
    },
    tick: function (dt) {
      if (!T.S || !Object.keys(T.clip).length || !vis) return; if (!PL.on) return;
      var end = T.time(); PL.t += dt * st.speed;
      if (PL.t > end) {          // simulate up to now, within what a frame allows
        var t0 = performance.now(), go = true;
        while (go && end < PL.t && performance.now() - t0 < 24) {
          go = false;
          IDS.forEach(function (id) { var r = T.bots[id], c = T.clip[id]; if (!r || c.over) return; go = true; r.step(); c.frames.push(r.frame()); if (r.state !== 'walking' && c.state === 'walking') { c.state = r.state; c.at = r.t; T.count(id, r); } if (c.at != null && r.t > c.at + (c.state === 'fell' ? 1.6 : 0.7)) c.over = true; });
          end = T.time();
        }
        if (PL.t > end) { if (IDS.every(function (i) { return !T.clip[i] || T.clip[i].over; })) { T.done += dt; if (T.done > 2.2) return T.start(T.at); } PL.t = end; }
      }
      PL.dur = Math.max(end, 0.02);
    },
    time: function () { var n = 0; IDS.forEach(function (i) { if (T.clip[i]) n = Math.max(n, T.clip[i].frames.length); }); return (n - 1) / 50; },
    now: function () { var s = T.set; return [T.seed, s.where, s.where === 'ground' ? s.level : '', s.auto ? s.J : '', s.grip, s.strength, s.delay, s.weight, s.noise, s.speed].join('|'); },
    count: function (id, r) {          // whole walks from the start line, in conditions that did not change on the way
      if (T.key !== T.now()) T.reset(); if (!T.clean || r.pushed) return;
      var q = T.score[id] = T.score[id] || { n: 0, ok: 0, m: 0 }; q.n++; q.ok += r.state === 'finished' ? 1 : 0; q.m += Math.max(0, Math.min(r.walked, fin())); T.tally();
    },
    reset: function () { T.key = T.now(); T.score = {}; T.clean = false; T.tally(); },
    changed: function () { T.set.hit = T.set.auto ? T.set.J : 0; if (T.key !== T.now()) { var early = T.time() < 0.5; T.reset(); T.clean = early && T.at == null; } },
    push: function (az) { IDS.forEach(function (i) { var r = T.bots[i]; if (r && r.state === 'walking') { r.push(az, T.set.J); r.pushed = true; } }); PL.t = T.time(); PL.on = true; press(); },
    line: function (id, end) {
      var c = T.clip[id]; if (end && c.state === 'fell') { var e = T.bots[id]; return Math.abs(e.qpos.length ? e.qpos[1] : 0) > 1 && e.up > 0.7 ? 'left the lane here' : 'fell here'; }
      return end && c.state === 'finished' ? 'finished in ' + c.at.toFixed(1) + ' s' : 'of ' + (T.set.where === 'ground' ? 24 : fin()) + ' m, live';
    },
    tally: function () {
      var el = $('.try .sc'); if (!el) return;
      el.innerHTML = 'Whole walks in these conditions: ' + ON.map(function (i) { var q = T.score[i]; return '<b style="color:' + M[i].c + '">' + M[i].name + '</b> ' + (q ? q.ok + ' of ' + q.n + ' finished, ' + (q.m / q.n).toFixed(1) + ' m on average' : 'none yet'); }).join(' · ') + '. Walks in which you threw something by hand are not counted.';
    },
    seeds: function () { var S = {}; T.S.kit.policies.forEach(function (p) { S[p.seed] = 1; }); var L = Object.keys(S); $('.try .ts').innerHTML = L.map(function (n) { return '<button data-v="' + n + '">' + n + '</button>'; }).join(''); $('.try .tsw').hidden = L.length < 2; $('.try .nw').hidden = !T.S.kit.newc; if (!S[T.seed]) T.seed = +L[0]; $$('.ts button').forEach(function (b) { b.onclick = function () { T.seed = +b.dataset.v; T.reset(); T.start(); }; }); press(); },
    // footsteps, hits and falls, from the picture just drawn
    hear: function (P) {
      if (!st.sound || !AU || !PL.on) return; var now = performance.now() / 1000;
      IDS.forEach(function (id) {
        var p = P[id], c = T.clip[id], q = T.step[id]; if (!p || !bot[id].j.length) return; if (!q) q = T.step[id] = { f: [null, null], on: [], fell: false };
        if (now - (q.t || 0) < 0.03) return; var dt = Math.min(0.2, now - (q.t || now - 0.04)); q.t = now;
        var fr = c.frames[Math.min(c.frames.length - 1, Math.round(PL.t * 50))], k;
        for (k = 0; k < 3; k++) { var o = shotAt(fr) + 3 * k, dd = Math.hypot(fr[o] - fr[0], fr[o + 1] - fr[1], fr[o + 2] - fr[2] - 0.2); if (dd < 0.55 && !q.on[k]) { q.on[k] = true; hitSound(id, { box: k === 2 }); } else if (dd > 0.9) q.on[k] = false; }
        if (c.state === 'fell' && !q.fell && fr[2] - (mg() ? 0.2 : ground(fr[0])) < 0.42) { q.fell = true; fallSound(id); } if (c.state === 'fell') return;
        for (k = 0; k < 2; k++) {
          bot[id].j[k ? 11 : 5].g.getWorldPosition(pv); var f = q.f[k]; if (!f) { q.f[k] = { x: pv.x, y: pv.y, z: pv.z, top: 0, dn: 0, down: true }; continue; }
          var v = Math.hypot(pv.x - f.x, pv.y - f.y, pv.z - f.z) / dt / st.speed, vz = (pv.z - f.z) / dt / st.speed; f.top = Math.max(f.top, v); f.dn = Math.max(f.dn * 0.8, -vz);
          if (v > 0.55) f.down = false; else if (!f.down && v < 0.3) { f.down = true; if (f.top > 0.7) stepSound(id, { v: Math.min(1, 0.4 + 0.35 * f.dn + 0.1 * f.top), on: mg() ? 'stone' : under(pv.x) }); f.top = 0; }
          f.x = pv.x; f.y = pv.y; f.z = pv.z;
        }
      });
    },
    panel: function () {
      T.ui = true; T.key = T.now(); var s = T.set, D0 = JSON.parse(JSON.stringify(s));
      var R = [['J', 'Hit strength', 5, 70, 1, function (v) { return v + ' N·s'; }], ['grip', 'Floor grip', 0.15, 1, 0.05, function (v) { return Math.round(v * 100) + '%'; }], ['strength', 'Motor strength', 0.4, 1, 0.05, function (v) { return Math.round(v * 100) + '%'; }], ['delay', 'Command delay', 0, 60, 20, function (v) { return v + ' ms'; }], ['weight', 'Extra weight', 0, 20, 1, function (v) { return v + ' kg'; }], ['noise', 'Sensor noise', 0, 8, 0.5, function (v) { return v + '×'; }], ['speed', 'Speed asked', 0.3, 1.2, 0.05, function (v) { return v.toFixed(2) + ' m/s'; }]];
      $('.try').innerHTML = '<div class="tr1"><button class="go">New try</button><span class="seg tw"><button data-v="c">Obstacle course</button><button data-v="n" class="nw" hidden>Unseen course</button><button data-v="g1">Moving ground 1</button><button data-v="g2">2</button><button data-v="g3">3</button><button data-v="g4">4</button></span><span class="tsw"><span class="lb">Training </span><span class="seg ts"></span></span><button class="snd rs">Normal conditions</button></div>' +
        '<div class="tr1"><span class="lb tl0">Throw a 5 kg ball at each, from</span><button class="th" data-a="0">behind</button><button class="th" data-a="3.1416">the front</button><button class="th" data-a="-1.5708">their left</button><button class="th" data-a="1.5708">their right</button><button class="snd au" aria-pressed="false">Traps along the course</button></div>' +
        '<div class="sl">' + R.map(function (r) { return '<label data-k="' + r[0] + '">' + r[1] + '<b></b><input type="range" min="' + r[2] + '" max="' + r[3] + '" step="' + r[4] + '"></label>'; }).join('') + '</div><div class="sc"></div>';
      function show() { R.forEach(function (r) { var l = $('.try label[data-k=' + r[0] + ']'); l.querySelector('b').textContent = r[5](s[r[0]]); l.querySelector('input').value = s[r[0]]; l.className = r[0] !== 'J' && s[r[0]] === D0[r[0]] ? 'off' : ''; }); $('.au').setAttribute('aria-pressed', !!s.auto); T.tally(); }
      R.forEach(function (r) { $('.try label[data-k=' + r[0] + '] input').oninput = function () { s[r[0]] = +this.value; T.changed(); show(); }; });
      $('.go').onclick = function () { T.start(); };
      $('.rs').onclick = function () { R.forEach(function (r) { s[r[0]] = D0[r[0]]; }); s.auto = false; T.changed(); show(); };
      $('.au').onclick = function () { s.auto = !s.auto; T.changed(); show(); };
      $$('.th').forEach(function (b) { b.onclick = function () { T.push(+b.dataset.a); }; });
      $$('.tw button').forEach(function (b) { b.onclick = function () { var v = b.dataset.v; s.where = v === 'c' ? 'course' : v === 'n' ? 'newc' : 'ground'; if (v[0] === 'g') s.level = +v[1]; T.reset(); show(); scene(); T.start(); }; });
      show();
    }
  };

  // where a frame holds the projectiles: after the moving parts, where there are any (the recorded moving-ground walks have none)
  function shotAt(f) { var n = mg() && GM() ? GM().parts.length : 0; return f.length >= 36 + n + 9 ? 36 + n : -99; }
  function mg() { return st.mode === 'ground' || (st.mode === 'try' && T.set.where === 'ground'); }
  function GM() { return st.mode === 'try' ? T.S && T.S.kit.ground.meta : D.stress && D.stress.moving_ground; }
  function clipOf(id) {
    if (st.mode === 'try') return T.clip[id];
    var q = D.stress && D.stress.methods[id];
    if (st.mode === 'fire') return q && q.fire_film; if (st.mode === 'trap') return q && q.trap && q.trap.film;
    if (st.mode === 'new') return q && q.new_course && q.new_course.film;
    if (st.mode === 'ground') return q && q.moving_ground && q.moving_ground.films.filter(function (f) { return f.level === (st.lvl || 3); })[0];
    return raceClip(id);
  }
  function raceClip(id) { return st.mode === 'live' ? D.clips[id] : D.res && D.res.methods[id] && D.res.methods[id].replay; }
  var qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
  function pose(id, t) {
    var B = bot[id], c = clipOf(id), F = c && c.frames; if (!B || ON.indexOf(id) < 0) return null;
    var show = !!(F && F.length && G.ready); B.root.visible = B.ring.visible = show; if (!show && B.dots) B.dots.visible = false; if (!show) B.shots.forEach(function (q) { q.visible = false; }); if (!F || !F.length) return null;
    var u = Math.max(0, Math.min(F.length - 1, t * c.fps)), i = Math.floor(u), k = u - i, a = F[i], b = F[Math.min(F.length - 1, i + 1)];
    var L = function (n) { return a[n] + (b[n] - a[n]) * k; };
    var p = [L(0), L(1), L(2)];
    B.shots.forEach(function (q, k) { var o = shotAt(a) + 3 * k; q.visible = show && o > 0 && a.length > o && Math.abs(a[o + 1]) < 3 && Math.abs(a[o] - p[0]) < 7; if (q.visible) { var far = Math.hypot(b[o] - a[o], b[o + 1] - a[o + 1]) > 2, w = far ? 0 : k2(k, u, i); q.position.set(a[o] + (b[o] - a[o]) * w, a[o + 1] + (b[o + 1] - a[o + 1]) * w + M[id].y, a[o + 2] + (b[o + 2] - a[o + 2]) * w + (k === 2 ? 0.15 : 0)); } });
    if (show && mg()) parts(id, a, b, k);
    if (show) {
      B.root.position.set(p[0], p[1] + M[id].y, p[2]);
      qa.set(a[4], a[5], a[6], a[3]); qb.set(b[4], b[5], b[6], b[3]); B.root.quaternion.copy(qa.slerp(qb, k));
      B.j.forEach(function (j, n) { j.g.quaternion.setFromAxisAngle(j.ax, L(7 + n)); });
      B.ring.position.set(p[0], p[1] + M[id].y, (mg() ? top(p[0], p[1], a) : ground(p[0])) + 0.015);
    }
    var Y = B.root.quaternion; dots(id, p, Math.atan2(2 * (Y.w * Y.z + Y.x * Y.y), 1 - 2 * (Y.y * Y.y + Y.z * Y.z)), show);
    return { x: p[0], end: u >= F.length - 1, c: c };
  }
  var SCAN = []; [-0.2, -0.05, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0].forEach(function (x) { [-0.3, -0.15, 0, 0.15, 0.3].forEach(function (y) { SCAN.push([x, y]); }); });
  // the ground each policy is given: 45 heights around the pelvis, turned with the robot (drawn without the sensor's noise)
  function dots(id, p, yaw, show) {
    var B = bot[id], on = show && st.dots; if (!B.dots) { if (!on) return; B.dots = new THREE.InstancedMesh(new THREE.SphereGeometry(0.021, 10, 8), new THREE.MeshBasicMaterial({ toneMapped: false }), 45); B.dots.frustumCulled = false; G.s.add(B.dots); G.ray = G.ray || new THREE.Raycaster(); }
    B.dots.visible = on; if (!on) return;
    var what = mg() ? B.parts || [] : [nc() ? B.objN : B.obj], c = Math.cos(yaw), s = Math.sin(yaw), mt = new THREE.Matrix4(), col = new THREE.Color(), dn = new THREE.Vector3(0, 0, -1), z = [], i;
    for (i = 0; i < 45; i++) { var g = SCAN[i], x = p[0] + c * g[0] - s * g[1], y = p[1] + M[id].y + s * g[0] + c * g[1]; G.ray.set(new THREE.Vector3(x, y, 1.6), dn); var h = G.ray.intersectObjects(what, true)[0]; z.push([x, y, h ? Math.max(0, h.point.z) : 0]); }
    var base = 0; for (i = 5; i < 15; i++) base += z[i][2] / 10;
    z.forEach(function (q, k) { mt.makeTranslation(q[0], q[1], q[2] + 0.018); B.dots.setMatrixAt(k, mt); var d = Math.max(-1, Math.min(1, (q[2] - base) / 0.25)); col.setHSL(d >= 0 ? 0.33 - 0.33 * d : 0.33 + 0.27 * -d, 0.95, 0.5); B.dots.setColorAt(k, col); });
    B.dots.instanceMatrix.needsUpdate = true; B.dots.instanceColor.needsUpdate = true;
  }
  // the course of the moving-ground test: plates drawn where the simulation had them
  function scene() {
    var on = mg(), g = GM(); if (!G.s) return;
    if (nc()) objects(OBN, 'objN');
    IDS.forEach(function (id) { var B = bot[id]; if (B) { B.obj.visible = !on && !nc(); B.objN.visible = nc(); } }); lanes();
    IDS.forEach(function (id) {
      var B = bot[id]; if (!B) return;
      if (on && g && !B.parts) B.parts = g.parts.map(function (p, i) {
        var tilt = /ramp/.test(p.kind), h = tilt || p.kind === 'roll' ? 0.1 : 0.6, C = { bridge: 0x6d7f99, stairs: 0x7d93b0, tilt: 0x8a7fb0, uneven: 0x8c98a8, slide: 0x5f9a96 }[p.section] || 0x8b95a5;
        var q = new THREE.Group(), b = new THREE.Mesh(new THREE.BoxGeometry(p.length - 0.008, p.width, h), new THREE.MeshStandardMaterial({ color: C, roughness: 0.8 })); b.castShadow = b.receiveShadow = true;
        b.position.set(p.kind === 'rampup' ? p.length / 2 : p.kind === 'rampdn' ? -p.length / 2 : 0, 0, -h / 2); q.add(b); q.position.set(p.x, 0, tilt ? 0 : p.top); B.lane.add(q); return q;
      });
      (B.parts || []).forEach(function (q) { q.visible = on; });
    });
    var wh = on ? 1 : nc() ? 2 : 0; if (on && !g) return; if (scene.on !== wh) { scene.on = wh; map(); }
  }
  function parts(id, a, b, k) {
    var g = GM().parts, P = bot[id].parts; if (!P) return;
    P.forEach(function (q, i) { var p = g[i], v = a[36 + i] + (b[36 + i] - a[36 + i]) * k; if (p.kind === 'lift') q.position.z = p.top + v; else if (p.kind === 'slide') q.position.y = v; else if (p.kind === 'roll') q.rotation.x = v; else q.rotation.y = p.kind === 'rampup' ? -v : v; });
  }
  function top(x, y, a) {          // the moving ground's height under a robot, in a frame
    var h = 0; GM().parts.forEach(function (p, i) { var v = a[36 + i], z = -1; if (p.kind === 'rampup') { if (x >= p.x && x <= p.x + p.length * Math.cos(v)) z = (x - p.x) * Math.tan(v); } else if (p.kind === 'rampdn') { if (x <= p.x && x >= p.x - p.length * Math.cos(v)) z = (p.x - x) * Math.tan(v); } else if (Math.abs(x - p.x) <= p.length / 2) z = p.top + (p.kind === 'lift' ? v : p.kind === 'roll' ? y * Math.tan(v) : 0); h = Math.max(h, z); }); return h;
  }
  function k2(k, u, i) { return u - i; }
  function ground(x) { var h = 0; prof().forEach(function (q, i, A) { if (i && x >= A[i - 1][0] && x <= q[0]) { var w = q[0] - A[i - 1][0]; h = w ? A[i - 1][1] + (q[1] - A[i - 1][1]) * (x - A[i - 1][0]) / w : q[1]; } }); return h; }
  function pick() {
    var hs = D.res && IDS.some(function (i) { return D.res.methods[i] && D.res.methods[i].replay; }), lv = IDS.some(function (i) { return D.clips[i]; });
    if (!st.mode || (st.mode === 'try' && !T.kit()) || (st.mode === 'race' && !hs) || (st.mode === 'live' && !lv && hs) || (/fire|trap|new/.test(st.mode) && !D.stress) || (st.mode === 'ground' && !(D.stress && D.stress.moving_ground))) D.auto = true, st.mode = hs ? 'race' : D.stress ? 'fire' : T.kit() && !lv && !(ctx.run && ctx.run.active) ? 'try' : 'live';
    $$('.mode button').forEach(function (b) { var v = b.dataset.v; b.hidden = v === 'try' ? !T.kit() : v === 'race' ? !hs : v === 'live' ? !lv && (hs || !!D.stress || (!!T.kit() && !(ctx.run && ctx.run.active))) : v === 'ground' ? !(D.stress && D.stress.moving_ground) : !D.stress; });
    $('.lvl').hidden = st.mode !== 'ground'; scene();
    $('.try').hidden = st.mode !== 'try'; if (st.mode === 'try') { T.open(); press(); return; }
    PL.dur = 0; ON.forEach(function (i) { var c = clipOf(i); if (c) PL.dur = Math.max(PL.dur, c.frames.length / c.fps); });
    if (PL.t > PL.dur) PL.t = 0;
    say(PL.dur ? '' : D.loading ? 'Loading the recorded walks. This can take half a minute.' : (ctx.run && ctx.run.active ? 'The robots are getting ready. The first test walk shows here in a minute or two.' : 'Run this flow to train the robots and see them race.'));
    press();
  }
  function say(t) { var m = $('.msg'); m.hidden = !t; m.textContent = t || ''; }
  function frame(now) {
    if (!document.body.contains(cv)) return;
    requestAnimationFrame(frame);
    var dt = Math.min(0.1, (now - PL.last) / 1000); PL.last = now;
    if (st.mode === 'try') T.tick(dt); else if (PL.on && PL.dur) { var was = PL.t; PL.t += dt * st.speed; hear(was === 0 ? -1e-3 : was, PL.t); if (PL.t > PL.dur + 1.5) PL.t = 0; }
    var P = {}; IDS.forEach(function (i) { P[i] = pose(i, PL.t); }); if (st.mode === 'try') T.hear(P);
    var xs = IDS.map(function (i) { return P[i] && P[i].x; }).filter(function (x) { return x != null; });
    var x = xs.length ? xs.reduce(function (a, b) { return a + b; }) / xs.length : 1.5, sp = xs.length > 1 ? Math.max.apply(null, xs) - Math.min.apply(null, xs) : 0, lead = xs.length ? Math.max.apply(null, xs) : 1.5;
    if (sp > 5) { x = lead - 2; sp = 5; }
    if (R3 && vis && now - (frame.r || 0) > 31) {
      dt = Math.min(0.1, (now - (frame.r || now)) / 1000); frame.r = now; var w = cv.clientWidth, h = cv.clientHeight; if (cv._w !== w || cv._h !== h) { cv._w = w; cv._h = h; R3.setSize(w, h, false); G.cam.aspect = w / h; G.cam.updateProjectionMatrix(); }
      var nar = Math.max(1, 1.5 / G.cam.aspect), wide = Math.max(0, ON.length - 2), d = (5.6 + wide * (G.cam.aspect < 1.4 ? 2.7 : 2.3) + sp * 0.75) * orb.k * nar, V = { follow: [-0.72, 0.34], side: [-1.5, 0.2], front: [-2.55, 0.24], over: [-1.35, 0.42] }[st.cam] || [-0.72, 0.34];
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
  function lost(c) { if (st.mode === 'try') return c.state === 'fell'; if (st.mode === 'live') return c.fell; if (c.finished != null) return !c.finished; var e = c.frames[c.frames.length - 1]; return e[2] - ground(e[0]) < 0.45 || (e[0] < fin() - 0.3 && st.mode !== 'trap'); }
  function hud(P) {
    ON.map(function (i) { return [i, '.t-' + i]; }).forEach(function (q) {
      var p = P[q[0]], h = '<b>' + M[q[0]].name + '</b>', c = p && p.c;
      if (p) { var fell = p.end && lost(c), x = Math.max(st.mode === 'trap' ? -9 : 0, Math.min(fin(), p.x)); h += '<div class="big">' + (st.mode === 'trap' ? D.stress.methods[q[0]].trap.J.toFixed(0) + ' N·s hit' : x.toFixed(1) + ' m') + '</div><small>' + (st.mode === 'try' ? T.line(q[0], p.end) : fell ? (Math.abs(c.frames[c.frames.length - 1][1]) > 0.95 && c.frames[c.frames.length - 1][2] - ground(p.x) > 0.45 ? 'left the lane here' : 'fell here') : p.end && st.mode === 'trap' ? 'took the hit and walked on' : p.end && !lost(c) && st.mode !== 'live' ? 'finished in ' + (c.frames.length / c.fps).toFixed(1) + ' s' : st.mode === 'live' ? 'after ' + (c.minutes || 0).toFixed(1) + ' min of learning' : st.mode === 'trap' ? 'aimed where it learned to' : st.mode === 'fire' ? D.stress.methods[q[0]].fire_film.J + ' N·s hits, at the same spots' : mg() ? 'ground moving, level ' + (st.lvl || 3) : (nc() ? 'a course it never saw, of ' : 'of ') + fin() + ' m') + '</small>'; }
      else h += '<small>' + (D.loading || st.mode === 'try' ? 'loading' : st.mode === 'live' ? 'not learning yet' : 'no race yet') + '</small>';
      var e = $(q[1]); if (e && e._h !== h) { e._h = h; e.innerHTML = h; }
      var mk = $('.map .m-' + q[0]); if (mk) { mk.style.display = p ? '' : 'none'; if (p) { mk.setAttribute('transform', 'translate(' + X(p.x) + ',' + (96 - ground(p.x) * 45) + ')'), mk.lastChild.setAttribute('x', Math.max(0, 40 - X(p.x)) - Math.max(0, X(p.x) - mapW + 40)); } }
    });
    var sl = $('.bar input[type=range]'); if (document.activeElement !== sl || PL.on) sl.value = PL.dur ? 1000 * Math.min(1, PL.t / PL.dur) : 0;
    $('.tm').textContent = PL.dur ? Math.min(PL.t, PL.dur).toFixed(1) + ' / ' + PL.dur.toFixed(1) + ' s' : '';
  }

  // ── sound: footsteps where the feet really land in the replay, a crash where a robot falls ─────────────────────────
  var AU = null, PAN = function (id) { var k = ON.indexOf(id); return ON.length < 2 || k < 0 ? 0 : -0.5 + k / (ON.length - 1); };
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
  function bus(A, id) { var g = A.c.createGain(); if (A.c.createStereoPanner) { var p = A.c.createStereoPanner(); p.pan.value = PAN(id); g.connect(p); p.connect(A.out); } else g.connect(A.out); return g; }
  function stepSound(id, e) {
    var A = audio(); if (!A) return; var to = bus(A, id), t = A.c.currentTime + 0.005, v = e.v, r = 0.94 + Math.random() * 0.12, k = { ppo: 0.92, supermimic: 1.08, csupermimic: 1.18, fastsac: 0.84 }[id];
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
    if (ON.indexOf(id) < 0) return [];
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
    if (!mg() && c.frames[0].length > 36) for (k = 0; k < 3; k++) for (var o = 36 + 3 * k, on = false, i2 = 0; i2 < c.frames.length; i2++) { var q = c.frames[i2], dd = Math.hypot(q[o] - q[0], q[o + 1] - q[1], q[o + 2] - q[2] - 0.2); if (dd < 0.42 && !on) { on = true; E.push({ t: i2 / fs, hit: true, box: k === 2 }); } else if (dd > 0.9) on = false; }
    if (lost(c)) { var hit = c.frames.length - 1, zz = c.frames[hit]; if (Math.abs(zz[1]) > 0.95 && zz[2] - ground(zz[0]) > 0.45) return (c.ev = E); for (i = 0; i < c.frames.length; i++) if (c.frames[i][2] - ground(c.frames[i][0]) < 0.3) { hit = i; break; } E = E.filter(function (e) { return e.hit || e.t < hit / fs - 0.15; }); E.push({ t: hit / fs, fall: true }); }
    return (c.ev = E);
  }
  function under(x) { return x > 5.2 && x < 9.4 ? 'wood' : ground(x) > 0.02 ? 'stone' : 'floor'; }
  function hear(from, to) {
    if (!st.sound || !AU || to <= from || to - from > 0.6) return;
    ON.forEach(function (id) { var c = clipOf(id); if (!c || !c.frames) return; events(id, c).forEach(function (e) { if (e.t > from && e.t <= to) e.fall ? fallSound(id) : e.hit ? hitSound(id, e) : stepSound(id, e); }); });
  }
  function sound() { var b = $('.aud'), on = st.sound; b.setAttribute('aria-pressed', on); b.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 8v4h3l4 3.5v-11L6 8z"/>' + (on ? '<path d="M13 7.5a3.5 3.5 0 010 5M15.3 5.2a6.8 6.8 0 010 9.6"/>' : '<path d="M13.5 8l4 4M17.5 8l-4 4"/>') + '</svg>' + (on ? 'Sound on' : 'Sound off'); }

  // ── the course from the side ────────────────────────────────────────────────────────────────────────────────────
  var mapW = 1000; function XE() { return nc() ? 28.6 : 26; } function X(x) { return 24 + (Math.max(-0.5, Math.min(XE(), x)) + 0.5) / (XE() + 0.5) * (mapW - 48); }
  var NEWC = [[-0.5,0.0],[1.9,0.0],[1.92,0.03],[2.06,0.03],[2.08,0.0],[3.38,0.0],[3.4,0.078],[3.44,0.078],[3.46,0.133],[3.54,0.133],[3.56,0.078],[3.68,0.078],[3.7,0.133],[3.78,0.133],[3.8,0.078],[3.94,0.078],[3.96,0.133],[4.04,0.133],[4.06,0.078],[4.18,0.078],[4.2,0.133],[4.28,0.133],[4.3,0.078],[4.44,0.078],[4.46,0.133],[4.54,0.133],[4.56,0.078],[4.58,0.078],[4.6,0.0],[5.78,0.0],[5.8,0.12],[6.08,0.12],[6.1,0.24],[6.38,0.24],[6.4,0.36],[6.68,0.36],[6.7,0.48],[7.68,0.48],[7.7,0.36],[7.98,0.36],[8.0,0.24],[8.28,0.24],[8.3,0.12],[8.58,0.12],[8.6,0.0],[9.68,0.006],[11.08,0.299],[12.02,0.104],[12.96,0.3],[13.94,0.3],[13.96,0.0],[14.86,0.0],[14.92,0.05],[15.0,0.07],[15.08,0.05],[15.14,0.0],[15.96,0.0],[15.98,0.1],[16.36,0.1],[16.38,0.0],[16.62,0.0],[16.64,0.1],[17.02,0.1],[17.04,0.0],[17.26,0.0],[17.28,0.1],[17.66,0.1],[17.68,0.0],[17.92,0.0],[17.94,0.1],[18.32,0.1],[18.34,0.0],[18.56,0.0],[18.58,0.1],[18.96,0.1],[18.98,0.0],[19.22,0.0],[19.24,0.1],[19.62,0.1],[19.64,0.0],[20.24,0.0],[20.26,0.15],[20.54,0.15],[20.56,0.3],[20.84,0.3],[20.86,0.45],[21.14,0.45],[21.16,0.6],[23.24,0.6],[23.26,0.45],[23.54,0.45],[23.56,0.3],[23.84,0.3],[23.86,0.15],[24.14,0.15],[24.16,0.0],[25.18,0.0],[25.2,0.25],[27.18,0.25],[27.2,0.0],[28.6,0]];
  function prof() {
    if (mg() && GM()) {
      if (prof.g && prof.k === GM()) return prof.g; prof.k = GM(); var Q = [[-0.5, 0]];
      GM().parts.slice().sort(function (a, b) { return a.x - b.x; }).forEach(function (p) { if (p.kind === 'rampup') Q.push([p.x, 0], [p.x + p.length * 0.98, p.top]); else if (p.kind === 'rampdn') Q.push([p.x - p.length * 0.98, p.top], [p.x, 0]); else { var a = p.x - p.length / 2, l = Q[Q.length - 1]; if (l[0] < a - 0.05) Q.push([l[0], 0], [a, 0]); Q.push([a, p.top], [p.x + p.length / 2, p.top]); } });
      Q.push([Q[Q.length - 1][0], 0], [26, 0]); return (prof.g = Q);
    }
    if (nc()) return NEWC;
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
  var NM = [['Speed bump', 1.8], ['Rough tiles', 3.6], ['Ramp bridge', 7.3], ['Hurdle', 10.5], ['Stairs', 13.2], ['Kerb', 16.6], ['Stepping stones', 19], ['Step pyramid', 23]], NMN = [['Doorway', 2], ['Pallet', 4], ['Step pyramid', 7.2], ['Wave ramp', 11.8], ['Speed bump', 15], ['Stepping stones', 17.8], ['Stairs', 22.2], ['Platform', 26.2]];
  function map() {
    var s = $('.map'); mapW = Math.max(320, s.clientWidth || 1000); s.setAttribute('viewBox', '0 0 ' + mapW + ' 128');
    var p = prof().map(function (q) { return X(q[0]).toFixed(1) + ',' + (102 - q[1] * 45).toFixed(1); }).join(' ');
    var h = '<polygon points="' + X(-0.5) + ',108 ' + p + ' ' + X(XE()) + ',108" fill="var(--mut)" fill-opacity=".38"/><line x1="' + X(fin()) + '" x2="' + X(fin()) + '" y1="30" y2="108" stroke="var(--ink)" stroke-dasharray="3 3"/>';
    var gm = mg() && GM(), N2 = gm ? gm.sections.map(function (q) { return [q.title, (q.from + q.to) / 2]; }) : nc() ? NMN : NM;
    N2.forEach(function (n, i) { var sm = mapW < 760; if (sm && (i % 2 || gm)) h += ''; else h += '<text x="' + X(n[1]) + '" y="123" text-anchor="middle">' + n[0] + '</text>'; h += '<rect class="hit" x="' + X(n[1] - 1.4) + '" width="' + (X(2.8) - X(0)) + '" y="0" height="128" data-x="' + n[1] + '"><title>Go to ' + n[0].toLowerCase() + '</title></rect>'; });
    ON.forEach(function (id, k) { h += '<g class="m-' + id + '" style="display:none;pointer-events:none"><path d="M0 4L-7 -9H7Z" fill="' + M[id].c + '"/><text y="' + (-13 - 12 * (ON.length - 1 - k)) + '" text-anchor="middle" style="fill:' + M[id].c + ';font-weight:650">' + M[id].name + '</text></g>'; });
    s.innerHTML = h;
    $$('.map .hit').forEach(function (r) { r.onclick = function () { if (st.mode === 'try') { T.start(+r.dataset.x); return; } var x = +r.dataset.x - 1.2, best = null; ON.forEach(function (id) { var c = clipOf(id); if (!c) return; for (var i = 0; i < c.frames.length; i++) if (c.frames[i][0] >= x) { var t = i / c.fps; if (best == null || t < best) best = t; break; } }); if (best != null) PL.t = best; }; });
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
    var all4 = IDS.filter(function (i) { return rows(i).length || sc(i); }), S = (all4.length ? all4 : ['supermimic', 'ppo']).map(function (i) { return { rows: rows(i), c: M[i].c, n: M[i].name }; }), t = st.x === 'minutes';
    plot('.p1', S, { x: st.x, y: 'distance_m', y0: 0, y1: 25, ticks: [0, 5, 10, 15, 20, 25], u: ' m', log: !t, xl: t ? 'minutes of learning' : 'million steps in MuJoCo (log scale)', xu: t ? 'min' : 'M steps', minx: 1, h: 270 });
    plot('.p2', S, { x: 'minutes', y: 'speed_match', y0: 0, y1: 100, ticks: [0, 25, 50, 75, 100], u: '%', xl: 'minutes of learning', xu: 'min', minx: 1 });
    $$('.key').forEach(function (e, k) { e.innerHTML = (k && D.stress ? IDS.filter(function (i) { return D.stress.methods[i]; }) : all4.length ? all4 : ['supermimic', 'ppo']).map(function (i) { return '<span style="--mc:' + M[i].c + '">' + M[i].name + '</span>'; }).join(''); });
    plot('.p3', ['supermimic', 'csupermimic'].map(function (i) { return { rows: rows(i).filter(function (r) { return r.wm_fit != null; }).map(function (r) { return { minutes: r.minutes, f: r.wm_fit * 100 }; }), c: M[i].c, n: M[i].name + ', explained' }; }), { x: 'minutes', y: 'f', y0: 0, y1: 100, ticks: [0, 25, 50, 75, 100], u: '%', xl: 'minutes of learning', xu: 'min', minx: 1, none: 'Only the SuperMimic methods have one' });
  }

  // ── numbers and words ───────────────────────────────────────────────────────────────────────────────────────────
  function sc(id) { return D.res && D.res.methods[id] && D.res.methods[id].scores; }
  function inf(id) { return (D.res && D.res.methods[id] && D.res.methods[id].info) || {}; }
  function last(id) { var r = rows(id); return r[r.length - 1]; }
  function at90(id) { var r = rows(id); for (var i = 0; i < r.length; i++) if (r[i].finish_pct >= 90) return r[i]; return null; }
  function list(a) { return a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1]; }
  function best(ids, f, up) { var V = ids.map(function (i) { return [i, f(i)]; }).filter(function (q) { return q[1] != null && isFinite(q[1]); }).sort(function (a, b) { return up ? b[1] - a[1] : a[1] - b[1]; }); return V; }
  function words() {
    var ex = IDS.filter(sc), lv = IDS.filter(last), v = $('.verdict'), t, X = D.stress && D.stress.methods, sx = X ? IDS.filter(function (i) { return X[i]; }) : [];
    if (ex.length) {
      var F = best(ex, function (i) { return sc(i).finish_pct; }, true), q9 = best(ex, function (i) { var r = at90(i); return r && r.minutes; }, false);
      t = ex.length < 2 ? M[ex[0]].name + ' finishes ' + F[0][1] + '% of ' + sc(ex[0]).attempts + ' exam walks.' : F[0][1] - F[F.length - 1][1] < 3 ? (F[F.length - 1][1] >= 85 ? 'All master the course: ' : 'Level on the course: ') + list(F.map(function (q) { return M[q[0]].name + ' finishes ' + q[1] + '%'; })) + ' of ' + sc(ex[0]).attempts + ' exam walks.' : M[F[0][0]].name + ' does best on the course: ' + list(F.map(function (q) { return M[q[0]].name + ' finishes ' + q[1] + '%'; })) + ' of ' + sc(ex[0]).attempts + ' exam walks.';
      if (q9.length > 1) t += ' First to pass 90%: ' + list(q9.map(function (q) { return M[q[0]].name + ' after ' + Math.round(q[1]) + ' minutes'; })) + '.';
    } else if (ctx.run && ctx.run.active && !sx.length) t = lv.length ? 'Learning now. ' + list(lv.map(function (i) { return M[i].name + '’s test robots get ' + last(i).distance_m.toFixed(1) + ' m along the course'; })) + '.' : 'The robots are being set up on the GPU.';
    else if (sx.length) {
      var J = best(sx, function (i) { return X[i].shots.J50; }, true), g = function (i) { var q = X[i].moving_ground; return q && q.levels[q.levels.length - 1].finish_pct; }, Gd = best(sx, g, true);
      t = 'The hit that topples half of the robots: ' + list(J.map(function (q) { return M[q[0]].name + ' ' + Math.round(q[1]) + ' N·s'; })) + '.';
      if (Gd.length) t += ' On ground that moves the most, ' + list(Gd.map(function (q) { return M[q[0]].name + ' finishes ' + Math.round(q[1]) + '%'; })) + ' of walks.';
    }
    else if (st.mode === 'try') t = 'The trained policies, walking in a physics simulation inside this page. Choose a track and which robots walk it, change the conditions while they walk, or throw something at them.';
    else if (lv.length) t = 'How far each got while it learned: ' + list(lv.map(function (i) { return M[i].name + ' ' + last(i).distance_m.toFixed(1) + ' m'; })) + '.';
    else t = D.loading ? 'Loading the results.' : 'Copies of the same robot, different ways of learning. Run the flow to see which gets further.';
    var only = (!!D.stress || st.mode === 'try') && !ex.length && !lv.length; $('.kp').hidden = only; [].slice.call($$('.two'), 0, 2).forEach(function (e) { e.hidden = only; });
    v.textContent = t;
    var K = [['Finishes the course', function (s) { return s.finish_pct; }, function (x) { return x + '%'; }, 1], ['Time to finish', function (s) { return s.finish_time_s; }, function (x) { return x.toFixed(1) + ' s'; }, -1], ['Off the speed asked', function (s) { return s.speed_error_mps; }, function (x) { return x.toFixed(2) + ' m/s'; }, -1], ['Motor energy per metre', function (s) { return s.energy_j_per_m; }, function (x) { return Math.round(x) + ' J'; }, -1], ['Training to reach 90%', function (s, i) { var r = at90(i); return r && r.minutes; }, function (x) { return Math.round(x) + ' min'; }, -1], ['Steps to reach 90%', function (s, i) { var r = at90(i); return r && r.env_steps_m; }, function (x) { return Math.round(x) + ' M'; }, -1]];
    var show = IDS.filter(function (i) { return sc(i) || last(i); }); if (!show.length) show = ['supermimic', 'ppo'];
    $('.kp').innerHTML = K.map(function (k) {
      var V = show.map(function (i) { var s = sc(i); if (s) return k[1](s, i); var l = last(i); if (!l) return null; return k[0] === 'Finishes the course' ? l.finish_pct : /^Training|^Steps/.test(k[0]) ? k[1](null, i) : null; });
      return card(k, V, show, ex.length > 1);
    }).join('');
    var ob = $('.ob');
    if (ex.length) { ob.innerHTML = sc(ex[0]).obstacles.map(function (o, i) { return '<div>' + esc(o.title) + '</div><div class="b">' + ex.map(function (id) { var s = sc(id), q = s.obstacles[i], p = q ? q.overall_pct : 0; return '<div class="t" style="--mc:' + M[id].c + '" title="' + M[id].name + (q ? ': ' + q.passed + ' of ' + s.attempts + ' attempts; ' + q.reached + ' got to it' : '') + '"><u style="width:' + p + '%"></u></div><div class="n">' + (q ? Math.round(p) + '%' : '–') + '</div>'; }).join('') + '</div>'; }).join(''); }
    else ob.innerHTML = '<span class="mut" style="grid-column:1/-1">Every robot sits the same exam after training: hundreds of walks from the start line, with noisy sensors, uneven motors and one shove.</span>';
    var act = ctx.run && ctx.run.active, seen = D.order || [], S = seen.map(function (id, k) { var l = (D.live[id] || [])[(D.live[id] || []).length - 1], end = !act || k < seen.length - 1 || D.fin[id] || (l && l.minutes >= l.of_minutes - 0.3); return [M[id].name, end, !end, M[id].c, l]; });
    if (D.res || D.fin.exam) S.push(['Final exam', !!ex.length && !act, act && D.fin.exam, 'var(--ink)']);
    $('.steps').hidden = st.mode === 'try'; $('.steps').innerHTML = S.map(function (s) { return '<span class="stp ' + (s[1] ? 'ok' : s[2] ? 'on' : '') + '" style="--mc:' + s[3] + '"><i></i>' + s[0] + (s[4] && s[4].seed != null ? ' · seed ' + s[4].seed : '') + (s[2] && s[4] ? ' · ' + s[4].minutes.toFixed(0) + ' of ' + Math.round(s[4].of_minutes) + ' min' : '') + '</span>'; }).join('');
    var I = ex.filter(function (i) { return inf(i).device; });
    $('.foot').textContent = (I.length ? 'Trained on ' + inf(I[0]).device + ': ' + list(I.map(function (i) { return M[i].name + ' with ' + inf(i).robots + ' robots for ' + Math.round(inf(i).minutes || 0) + ' minutes'; })) + '. ' : '') + 'One training of each method is shown at a time, so small differences may be luck. All are paid by the same reward; PPO and FastSAC also start on flat ground and get the marketplace walking recipe’s bonus for standing on one foot at a time. Only C-SuperMimic is asked to save energy. SuperMimic (Liao et al., arXiv 2610.28480) and FastSAC (Seo et al., arXiv 2512.01996) are re-implementations for walking over obstacles. Robot, motors and objects come from the EsaSim marketplace.';
  }
  function card(k, V, ids, mark) {          // one figure for every method; a dot marks the best
    var B = mark ? V.filter(function (x) { return x != null && isFinite(x); }) : [], top = B.length > 1 ? (k[3] > 0 ? Math.max : Math.min).apply(null, B) : null; if (top != null && B.every(function (x) { return x === top; })) top = null;
    return '<div class="k"><span>' + k[0] + '</span>' + ids.map(function (i, n) { return '<div style="--mc:' + M[i].c + '" class="' + (top != null && V[n] === top ? 'win' : '') + '"><em>' + M[i].name + '</em><strong>' + (V[n] == null ? '–' : k[2](V[n])) + '</strong></div>'; }).join('') + '</div>';
  }
  D.fin = {};
  // files and streams written before C-SuperMimic had a name of its own call it supermimic: its live rows carry a price, its test results a much lower energy
  function rename(j) {
    if (!j || !j.methods || !j.methods.supermimic || j.format !== 'g1race.stress/1') return j; var w = j.methods.supermimic.sweeps, e = w && w.lag && w.lag.rows[0]; if (!e || !(e.mech_j_m + e.copper_j_m < 650)) return j;
    j.methods.csupermimic = j.methods.supermimic; delete j.methods.supermimic; var c = {}; Object.keys(j.cross || {}).forEach(function (k) { c[k.replace(/supermimic/g, 'csupermimic')] = j.cross[k]; }); j.cross = c; return j;
  }
  function ingest() {
    var inp = ctx.input('live') || {}, L = {}, as = {}, order = []; D.fin = {};
    (inp.stream || []).forEach(function (s) {
      var d = s.data; if (!d) return; var id = d.method;
      if (s.channel === 'race' && M[id]) { if (id === 'supermimic' && d.price != null) id = 'csupermimic'; as[d.method] = id; var had = L[id] = L[id] || [], l = had[had.length - 1]; if (l && ((d.seed != null && l.seed !== d.seed) || d.minutes < l.minutes - 1)) had.length = 0; if (order[order.length - 1] !== id) { order = order.filter(function (o) { return o !== id; }); order.push(id); } had.push(d); }
      else if (s.channel === 'clip' && M[id]) { id = as[id] || id; var o = D.clips[id]; if (!o || d.minutes >= o.minutes || d.minutes < 1) D.next = D.next || {}, D.next[id] = d; }
      else if (s.channel === 'stage') D.fin[d.done] = true, D.fin.exam = D.fin.exam || d.exam;
    });
    D.live = L; D.order = order;
    if (D.next && (!PL.dur || st.mode !== 'live' || PL.t >= PL.dur || !Object.keys(D.clips).length)) { Object.assign(D.clips, D.next); D.next = null; }
    var fs = ((ctx.input('results') || {}).files || []).filter(function (x) { return /\.json$/.test(x.name); }), key = fs.map(function (f) { return (f.id || f.name) + ':' + (f.size || 0); }).join('|');
    if (fs.length && key !== D.resKey) {
      D.resKey = key; D.loading = true; words();
      Promise.all(fs.map(function (f) { return ctx.files.json(f).catch(function () { return null; }); })).then(function (L) {
        D.loading = false; var had = D.res && Object.keys(D.res.methods).length || 0, hadS = !!D.stress;
        L.forEach(function (j) { if (!j) return; if (rename(j).format === 'g1race.stress/1') { if (!D.stress) D.stress = j; else { Object.assign(D.stress.methods, j.methods); Object.assign(D.stress.cross, j.cross); } } else if (j.methods) { if (!D.res) D.res = { methods: {} }; Object.assign(D.res.methods, j.methods); D.res.course = j.course; } });
        if (st.mode === 'try' && !D.auto) ; else if (D.res && Object.keys(D.res.methods).length > had) { st.mode = 'race'; PL.t = 0; } else if (D.stress && !hadS && !D.res) st.mode = 'fire';
        pick(); map(); all();
      });
    }
    pick();
  }
  function stress() {
    var X = D.stress, el = $('.stress'); el.hidden = !X; if (!X) return;
    var ids = IDS.filter(function (i) { return X.methods[i]; }), Q = function (i) { return X.methods[i]; }, f1 = function (x) { return x == null ? '–' : x.toFixed(1); };
    var K = [['Random hit half survive', function (q) { return q.shots.J50; }, function (x) { return f1(x) + ' N·s'; }, 1], ['Hit 80% survive', function (q) { return q.shots.J80; }, function (x) { return f1(x) + ' N·s'; }, 1], ['Steady again after a hit', function (q) { return q.shots.recovery_s; }, function (x) { return x.toFixed(2) + ' s'; }, -1], ['Course walked, conditions off', function (q) { return q.robustness; }, function (x) { return f1(x) + '%'; }, 1], ['Finishes the new course', function (q) { return q.new_course.finish_pct; }, function (x) { return x + '%'; }, 1]];
    $('.sk').innerHTML = K.map(function (k) { return card(k, ids.map(function (i) { return k[1](Q(i)); }), ids, true); }).join('');
    var O = best(ids, function (i) { return Q(i).robustness; }, true), apart = O.length > 1 && Q(O[0][0]).robustness_ci[0] > Q(O[1][0]).robustness_ci[1];
    $('.sp').textContent = 'The trained policies, unchanged, in conditions they never met. They cannot see the projectiles, so this shows how they take a hit, not how they dodge.' + (O.length > 1 ? (apart ? ' ' + M[O[0][0]].name + ' keeps the most of its ability overall.' : ' Overall, ' + M[O[0][0]].name + ' and ' + M[O[1][0]].name + ' are too close to call.') : '');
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
    var cell = function (a, m) { var c = (X.cross || {})[a + '>' + m]; return '<td style="color:' + M[m].c + '">' + (c ? f1(c.J50) + '<small>' + (c.J50_ci || []).join(' to ') + '</small>' : '–') + '</td>'; };
    $('.cx2').innerHTML = '<tr><th></th>' + ids.map(function (m) { return '<th>fired at ' + M[m].name + '</th>'; }).join('') + '</tr><tr><th>Random hits</th>' + ids.map(function (m) { var q = Q(m).shots; return '<td style="color:' + M[m].c + '">' + f1(q.J50) + '<small>' + (q.J50_ci || []).join(' to ') + '</small></td>'; }).join('') + '</tr>' + ids.map(function (a) { return '<tr><th>Learned on ' + M[a].name + '</th>' + ids.map(function (m) { return cell(a, m); }).join('') + '</tr>'; }).join('');
    var N = Q(ids[0]).new_course;
    $('.nc').innerHTML = N.obstacles.map(function (o, i) { return '<div>' + esc(o.title) + (o.seen ? '' : ' <span class="mut">(new)</span>') + '</div><div class="b">' + ids.map(function (id) { var q = Q(id).new_course, p = Math.round(100 * q.obstacles[i].passed / q.attempts); return '<div class="t" style="--mc:' + M[id].c + '"><u style="width:' + p + '%"></u></div><div class="n">' + p + '%</div>'; }).join('') + '</div>'; }).join('');
  }
  function moving() {
    var X = D.stress, el = $('.mv'); el.hidden = !(X && X.moving_ground); if (el.hidden) return;
    var ids = IDS.filter(function (i) { return X.methods[i] && X.methods[i].moving_ground; });
    plot('.s2', ids.map(function (i) { return { rows: X.methods[i].moving_ground.levels, c: M[i].c, n: M[i].name }; }), { x: 'level', y: 'finish_pct', y0: 0, y1: 100, ticks: [0, 25, 50, 75, 100], u: '%', xl: 'level', xu: '', minx: 4, h: 240 });
    var e = function (q) { return Math.round(q.mech_j_m + q.copper_j_m); };
    if (X.missions) $('.ms').innerHTML = '<tr><th></th>' + ids.map(function (i) { return '<th>' + M[i].name + '</th>'; }).join('') + '</tr>' + X.missions.map(function (m) { return '<tr><th>' + esc(m.title) + '</th>' + ids.map(function (i) { var q = X.methods[i].missions[m.key]; return '<td style="color:' + M[i].c + '">' + Math.round(q.finish_pct) + '%<small>' + e(q) + ' J/m at the motors</small></td>'; }).join('') + '</tr>'; }).join('');
  }
  function all() { words(); charts(); stress(); moving(); press(); }
  function press() {
    [['.spd', String(st.speed)], ['.cam', st.cam], ['.mode', st.mode], ['.xax', st.x], ['.lvl', String(st.lvl || 3)], ['.tw', T.set.where === 'ground' ? 'g' + T.set.level : T.set.where === 'newc' ? 'n' : 'c'], ['.ts', String(T.seed)]].forEach(function (q) { $$(q[0] + ' button').forEach(function (b) { b.setAttribute('aria-pressed', b.dataset.v === q[1]); }); });
    $('.play').textContent = PL.on ? 'Pause' : 'Play';
  }
  $$('.spd button').forEach(function (b) { b.onclick = function () { st.speed = +b.dataset.v; press(); save(); }; });
  $$('.cam button').forEach(function (b) { b.onclick = function () { st.cam = b.dataset.v; orb = { az: 0, el: 0, k: 1 }; press(); save(); }; });
  $$('.mode button').forEach(function (b) { b.onclick = function () { st.mode = b.dataset.v; D.auto = false; PL.t = 0; PL.on = true; if (st.mode === 'try') T.fresh(); pick(); save(); }; });
  $$('.lvl button').forEach(function (b) { b.onclick = function () { st.lvl = +b.dataset.v; PL.t = 0; pick(); }; });
  $$('.xax button').forEach(function (b) { b.onclick = function () { st.x = b.dataset.v; charts(); press(); save(); }; });
  $('.eye').setAttribute('aria-pressed', !!st.dots); $('.eye').onclick = function () { st.dots = !st.dots; $('.eye').setAttribute('aria-pressed', st.dots); save(); };
  $('.aud').onclick = function () { st.sound = !st.sound; if (st.sound) audio(); else if (AU) AU.c.suspend(); sound(); save(); };
  if (st.sound) ctx.el.addEventListener('pointerdown', function () { if (st.sound) audio(); }, { once: true });          // (browsers play sound only after a click)
  sound(); if (ctx.debug) ctx.debug.T = T, ctx.debug.ev = function () { return IDS.map(function (i) { var c = clipOf(i); return c && events(i, c); }); };
  $('.play').onclick = function () { PL.on = !PL.on; if (st.mode !== 'try' && PL.on && PL.t >= PL.dur) PL.t = 0; press(); };
  $('.bar input[type=range]').oninput = function () { PL.t = this.value / 1000 * PL.dur; PL.on = false; press(); };
  try { start3d(); } catch (e) { say('This browser cannot draw 3D here: ' + e.message); }
  ingest(); map(); all(); requestAnimationFrame(frame);
  var tm = null; ctx.on('update', function () { if (tm) return; tm = setTimeout(function () { tm = null; ingest(); all(); }, 400); });
  ctx.on('run', function () { ingest(); all(); });
  ctx.on('resize', function () { map(); charts(); stress(); moving(); });
}
