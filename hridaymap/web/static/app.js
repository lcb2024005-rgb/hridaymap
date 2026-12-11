import * as THREE from "./viewer-lib.js";
const { OrbitControls, GLTFLoader } = THREE;

const $ = (id) => document.getElementById(id);
const state = { job: null, results: null, viewer: null, sel: null, samples: [], arteryMesh: null,
  hotspots: [], mode: "narrowing", layers: { narrowing: [], risk: [] }, meshes: {} };
window.hridaymap = state;  // handy for debugging from the browser console

// ---------------------------------------------------------------- progress panel
let STAGES = ["Load and crop", "Segment arteries", "Vessel tree", "Measure narrowing", "Plaque", "Present"];

function resetStages() {
  const ol = $("stages");
  ol.replaceChildren();
  STAGES.forEach((name, i) => {
    const li = document.createElement("li");
    li.id = `stage-${i}`;
    li.innerHTML = `<span class="dot"></span><span><span class="name"></span><span class="msg"></span></span><span class="sec"></span>`;
    li.querySelector(".name").textContent = `${i + 1}. ${name}`;
    ol.appendChild(li);
  });
  $("job-error").hidden = true;
}

function onEvent(e) {
  if (e.type === "stage") {
    const li = $(`stage-${e.index}`);
    if (!li) return;
    li.className = e.status;
    if (e.message) li.querySelector(".msg").textContent = e.message;
    if (e.seconds !== undefined) li.querySelector(".sec").textContent = `${e.seconds.toFixed(1)} s`;
  } else if (e.type === "error") {
    $("job-error").textContent = e.message;
    $("job-error").hidden = false;
  }
}

let generation = 0;
let socket;
let maxUpload = Infinity;
let uploadsAvailable = false;
function setBusy(busy) {
  $("upload-btn").disabled = busy || !uploadsAvailable;
  $("file").disabled = busy || !uploadsAvailable;
  $("demo-btn").disabled = busy;
}

function fail(message, run) {
  if (generation !== run) return;
  setBusy(false);
  onEvent({ type: "error", message });
}

async function getJSON(url, options) {
  const response = await fetch(url, { signal: AbortSignal.timeout(120000), ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed");
  return data;
}

function clearJob() {
  ++generation;
  socket?.close();
  socket = null;
  resetStages();
  world.traverse(o => {
    o.geometry?.dispose();
    const materials = Array.isArray(o.material) ? o.material : [o.material];
    for (const material of materials) material?.dispose();
  });
  world.clear();
  marker.visible = false;
  Object.assign(state, { job: null, viewer: null, results: null, sel: null, samples: [],
    arteryMesh: null, meshes: {}, hotspots: [], layers: { narrowing: [], risk: [] } });
  setMode("narrowing");
  for (const id of ["summary", "risk", "reliability", "cpr-marker", "cpr", "xsec"]) $(id).hidden = true;
  for (const id of ["artery-rows", "markers", "sel-info", "sel-flags"]) $(id).replaceChildren();
  for (const id of ["cpr", "xsec"]) {
    $(id).onload = null;
    $(id).removeAttribute("src");
  }
  $("report-link").removeAttribute("href");
  $("sel-title").textContent = "Straightened artery";
  $("empty").textContent = "Waiting for analysis…";
  $("empty").hidden = false;
  return generation;
}

async function finish(job, run) {
  if (run !== generation) return;
  if (job.status === "failed") return fail(job.error || "Analysis failed", run);
  try {
    await loadJob(job, run);
  } catch (err) {
    fail("Could not display the results. " + err.message, run);
  } finally {
    if (run === generation) setBusy(false);
  }
}

// HTTP also recovers missed events when a proxy or network closes the socket.
async function poll(jobId, run) {
  let errors = 0;
  while (run === generation) {
    try {
      const job = await getJSON("/api/jobs/" + jobId);
      if (run !== generation) return;
      errors = 0;
      job.events.forEach(onEvent);
      if (["done", "failed"].includes(job.status)) return finish(job, run);
    } catch (err) {
      if (++errors >= 3) return fail("Could not retrieve this job. " + err.message, run);
    }
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}

function watch(jobId, run) {
  if (run !== generation) return;
  state.job = jobId;
  history.replaceState(null, "", "#job=" + jobId);
  const proto = location.protocol === "https:" ? "wss" : "ws";
  let recovered = false;
  const recover = () => {
    if (recovered || run !== generation) return;
    recovered = true;
    socket?.close();
    poll(jobId, run);
  };
  try {
    socket = new WebSocket(proto + "://" + location.host + "/ws/jobs/" + jobId);
    socket.onmessage = m => {
      if (run !== generation || recovered) return;
      try {
        const event = JSON.parse(m.data);
        if (event.type === "status") recover();
        else onEvent(event);
      } catch { recover(); }
    };
    socket.onerror = socket.onclose = recover;
  } catch { recover(); }
}

async function start(url, body) {
  const run = clearJob();
  history.replaceState(null, "", location.pathname + location.search);
  setBusy(true);
  try {
    const data = await getJSON(url, { method: "POST", body });
    watch(data.id, run);
  } catch (err) {
    $("empty").textContent = "Analysis could not start.";
    fail(err.message, run);
  }
}

$("file").addEventListener("change", () => {
  const f = $("file").files[0];
  $("file-name").textContent = f ? f.name : "Choose a CCTA file (NIfTI / MHA / NRRD)";
});
$("upload-form").addEventListener("submit", ev => {
  ev.preventDefault();
  if ($("upload-btn").disabled) return;
  const f = $("file").files[0];
  if (!f) { $("upload-hint").textContent = "Pick a file first."; return; }
  if (f.size > maxUpload) { $("upload-hint").textContent = "The scan exceeds the upload limit."; return; }
  const body = new FormData();
  body.append("file", f);
  start("/api/jobs", body);
});
$("demo-btn").addEventListener("click", () => {
  const q = new URLSearchParams({ seed: String(Math.floor(Math.random() * 1000)),
    rotate: $("demo-rotate").checked, segmenter: $("demo-seg").value });
  start("/api/demo?" + q);
});

// ---------------------------------------------------------------- 3D view
const container = $("three");
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.appendChild(renderer.domElement);
} catch {
  $("empty").textContent = "3D unavailable. Reports and artery views still work.";
}
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.5, 5000);
const controls = renderer && new OrbitControls(camera, renderer.domElement);
if (controls) controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.8);
camera.add(sun);
sun.position.set(0.5, 1, 1);
scene.add(camera);
const world = new THREE.Group();
scene.add(world);
state.camera = camera;
const marker = new THREE.Mesh(new THREE.SphereGeometry(1.0, 20, 16),
  new THREE.MeshBasicMaterial({ color: 0xffd43b, depthTest: false }));
marker.renderOrder = 10;
marker.visible = false;
scene.add(marker);

// keep the drawing buffer and camera in step with the container (checked every frame:
// layout changes do not always reach a ResizeObserver, e.g. under viewport emulation)
function fit() {
  const w = container.clientWidth, h = container.clientHeight;
  if (!w || !h) return;
  const size = renderer.getSize(new THREE.Vector2());
  if (size.x !== w || size.y !== h) {
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
}

(function animate() {
  if (!renderer) return;
  requestAnimationFrame(animate);
  fit();
  controls.update();
  renderer.render(scene, camera);
})();

const fileUrl = (p) => `/api/jobs/${state.job}/file/${p}`;

async function loadMeshes(viewer, run) {
  world.clear();
  state.hotspots = [];
  state.layers = { narrowing: [], risk: [] };
  const loader = new GLTFLoader();
  const load = (p) => p ? new Promise((ok, bad) => loader.load(fileUrl(p), (g) => ok(g.scene), undefined, bad))
    : Promise.resolve(null);
  const [arteries, aorta, heart, arteriesRisk] = await Promise.all([viewer.meshes.arteries,
    viewer.meshes.aorta, viewer.meshes.heart, viewer.meshes.arteries_risk].map(load));
  if (run !== generation) return;
  for (const root of [arteries, aorta, heart, arteriesRisk]) if (root) root.traverse((o) => {
    if (o.isMesh && !o.geometry.attributes.normal) o.geometry.computeVertexNormals();
  });
  const vesselMaterial = () => new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.45, metalness: 0.05 });
  arteries.traverse((o) => { if (o.isMesh) { o.material = vesselMaterial(); state.meshes.narrowing = o; } });
  if (arteriesRisk) {
    arteriesRisk.traverse((o) => { if (o.isMesh) { o.material = vesselMaterial(); state.meshes.risk = o; } });
    world.add(arteriesRisk);
    state.layers.risk.push(arteriesRisk);
  }
  state.layers.narrowing.push(arteries);
  state.arteryMesh = state.meshes.narrowing;
  aorta?.traverse((o) => { if (o.isMesh) o.material = new THREE.MeshStandardMaterial({
    color: 0xc75050, transparent: true, opacity: 0.35, depthWrite: false }); });
  heart?.traverse((o) => { if (o.isMesh) o.material = new THREE.MeshStandardMaterial({
    color: 0xd0a090, transparent: true, opacity: 0.10, depthWrite: false, side: THREE.DoubleSide }); });
  world.add(...[heart, aorta, arteries].filter(Boolean));

  const hotspot = (pos, color, artery, index, layer) => {
    const s = new THREE.Mesh(new THREE.SphereGeometry(1.4, 16, 12),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85 }));
    s.position.fromArray(pos);
    s.userData = { artery, index };
    world.add(s);
    state.hotspots.push(s);
    state.layers[layer].push(s);
  };
  for (const a of viewer.arteries) {
    for (const les of a.lesions) if (les.stenosis_pct >= 25 && les.graded !== false)
      hotspot(les.position_xyz, les.stenosis_pct >= 50 ? 0xff3b3b : 0xffa94d, a.name, les.min_idx, "narrowing");
    for (const p of a.plaques || []) if (p.high_risk && p.scored !== false)
      hotspot(a.points_xyz[p.centre_idx], 0xc77dff, a.name, p.centre_idx, "risk");
  }
  // pericoronary fat region: a see-through sleeve, red where the fat looks inflamed
  for (const sl of (viewer.risk && viewer.risk.sleeves) || []) {
    if (sl.points_xyz.length < 4) continue;
    const curve = new THREE.CatmullRomCurve3(sl.points_xyz.map((p) => new THREE.Vector3(...p)));
    const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(sl.points_xyz.length, 8), sl.radius_mm, 20, false),
      new THREE.MeshStandardMaterial({ color: !sl.reliable ? 0x868e96 : sl.high ? 0xff6b6b : 0x4dabf7, transparent: true,
        opacity: 0.22, depthWrite: false, side: THREE.DoubleSide }));
    tube.userData.noPick = true;
    world.add(tube);
    state.layers.risk.push(tube);
  }
  setMode(state.mode);
  const box = new THREE.Box3().setFromObject(arteries);
  const centre = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  controls.target.copy(centre);
  camera.position.copy(centre).add(new THREE.Vector3(0.2, -0.6, 1).normalize().multiplyScalar(size * 1.1));
  camera.near = size / 100; camera.far = size * 20;
  camera.updateProjectionMatrix();
}

// click vs drag
let down = null;
renderer?.domElement.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
renderer?.domElement.addEventListener("pointerup", (e) => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5 || !state.viewer) return;
  const r = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  const ray = new THREE.Raycaster();
  ray.setFromCamera(ndc, camera);
  const hot = ray.intersectObjects(state.hotspots.filter((h) => h.visible))[0];
  if (hot) { select(hot.object.userData.artery, hot.object.userData.index); return; }
  const hit = state.arteryMesh && ray.intersectObject(state.arteryMesh)[0];
  if (hit) { const n = nearestSample(hit.point); if (n) select(n.artery, n.index); }
});

function setMode(mode) {
  if (mode === "risk" && !state.meshes.risk) mode = "narrowing";
  document.querySelector('[data-mode="risk"]').disabled = !state.meshes.risk;
  state.mode = mode;
  for (const [m, objs] of Object.entries(state.layers)) for (const o of objs) o.visible = m === mode;
  state.arteryMesh = state.meshes[mode] || state.meshes.narrowing;
  document.querySelectorAll(".view-toggle button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  $("legend-narrowing").hidden = mode !== "narrowing";
  $("legend-risk").hidden = mode !== "risk";
}
document.querySelectorAll(".view-toggle button").forEach((b) =>
  b.addEventListener("click", () => setMode(b.dataset.mode)));

function nearestSample(p) {
  let best = null, bestD = Infinity;
  for (const s of state.samples) {
    const d = s.p.distanceToSquared(p);
    if (d < bestD) { bestD = d; best = s; }
  }
  return best;
}

// ---------------------------------------------------------------- results
async function loadJob(job, run) {
  state.results = job.results;
  renderSummary();
  const viewer = await getJSON(fileUrl("stage6/viewer.json"));
  if (run !== generation) return;
  state.viewer = viewer;
  if (!viewer.arteries.length) {
    $("empty").textContent = "No artery tree was recovered. See the reliability checks and report.";
    return;
  }
  for (const a of viewer.arteries)
    a.points_xyz.forEach((p, i) => state.samples.push({ artery: a.name, index: i, p: new THREE.Vector3(...p) }));
  const worst = state.results.lesions.filter(l => l.graded !== false)
    .sort((a, b) => b.stenosis_pct - a.stenosis_pct)[0];
  if (worst) select(worst.artery, worst.min_idx);
  else select(viewer.arteries[0].name, 0);
  if (renderer && viewer.meshes.arteries) {
    try {
      await loadMeshes(viewer, run);
      if (run === generation) $("empty").hidden = true;
      return;
    } catch { /* keep the report and linked 2D views */ }
  }
  if (run === generation) $("empty").textContent = "3D unavailable. Select an artery to inspect its images.";
}

function renderSummary() {
  const tbody = $("artery-rows");
  tbody.replaceChildren();
  for (const a of state.results.arteries) {
    const tr = document.createElement("tr");
    tr.dataset.artery = a.name;
    const worst = a.worst ? a.worst.stenosis_pct : 0;
    const cat = a.worst ? a.worst.cadrads : 0;
    const flagged = state.results.segments.some((s) => s.artery === a.name && s.flags.length);
    tr.innerHTML = `<td></td><td class="pct sev-${cat}"></td><td class="flag-dot"></td>`;
    tr.children[0].textContent = a.parent ? `${a.name} (${a.parent})` : a.name;
    tr.children[1].textContent = a.incomplete && !a.worst ? "N/A" : `${worst.toFixed(1)}%`;
    tr.children[2].textContent = flagged ? "⚠" : "";
    tr.children[2].title = flagged ? "Has low-confidence segments" : "";
    tr.addEventListener("click", () => {
      const w = a.worst;
      select(a.name, w ? w.min_idx : 0);
    });
    tbody.appendChild(tr);
  }
  $("report-link").href = fileUrl("report.html");
  $("summary").hidden = false;
  renderRisk(state.results.risk);
}

function renderRisk(risk) {
  if (!risk) { $("risk").hidden = true; return; }
  const rel = state.results.reliability;
  const box = $("reliability");
  if (rel) {
    const text = { usable: "Result usable", limited: "Result limited: check before relying on it",
                   unreliable: "Result NOT reliable: CAD-RADS and risk markers withheld" }[rel.verdict];
    box.className = `reliability ${rel.verdict}`;
    box.replaceChildren();
    const b = document.createElement("b");
    b.textContent = text;
    box.appendChild(b);
    for (const r of [...rel.reasons, ...(state.results.warnings || [])]) {
      const d = document.createElement("div");
      d.textContent = r;
      box.appendChild(d);
    }
    box.hidden = false;
  } else {
    box.hidden = true;
  }
  $("cadrads").textContent = risk.cadrads;
  $("risk-summary").textContent = risk.summary;
  $("risk-disclaimer").textContent = risk.disclaimer;
  const ul = $("markers");
  ul.replaceChildren();
  const label = { present: "present", absent: "absent", not_assessed: "not assessed", experimental: "experimental" };
  for (const m of risk.markers) {
    const li = document.createElement("li");
    li.className = m.status;
    li.innerHTML = `<span class="dot"></span><span><span class="nm"></span><span class="src"></span></span><span class="val"></span>`;
    li.querySelector(".nm").textContent = m.name;
    li.querySelector(".src").textContent = `${label[m.status]}; threshold ${m.threshold}` +
      (m.note ? `; ${m.note}` : "");
    li.querySelector(".val").textContent = m.display;
    li.title = m.source;
    ul.appendChild(li);
  }
  $("risk").hidden = false;
}

function select(arteryName, index) {
  const a = state.viewer.arteries.find((x) => x.name === arteryName);
  if (!a) return;
  index = Math.max(0, Math.min(a.points_xyz.length - 1, index));
  state.sel = { artery: arteryName, index };
  marker.position.fromArray(a.points_xyz[index]);
  marker.visible = true;
  document.querySelectorAll("#artery-rows tr").forEach((tr) =>
    tr.classList.toggle("active", tr.dataset.artery === arteryName));

  $("sel-title").textContent = `${arteryName}: straightened view`;
  const img = $("cpr");
  img.hidden = false;
  if (img.getAttribute("src") !== fileUrl(a.cpr.file)) {
    $("cpr-marker").hidden = true;
    img.onload = () => { if (state.sel?.artery === a.name) placeMarker(a, state.sel.index); };
    img.src = fileUrl(a.cpr.file);
  } else if (img.complete && img.naturalWidth) placeMarker(a, index);
  $("xsec").hidden = false;
  $("xsec").src = "/api/jobs/" + state.job + "/xsec/" + encodeURIComponent(arteryName) + "/" + index + ".png";

  const s = a.s[index];
  const seg = a.segment_at ? state.results.segments.find(x => x.name === a.segment_at[index]) :
    state.results.segments.find(x => x.artery === arteryName && s >= x.s0 && s <= x.s1)
    || (arteryName === "LCX" && state.results.segments.find(x => x.name === "LM" && s <= x.s1));
  const les = a.lesions.find((l) => Math.abs(l.min_idx - index) <= 2);
  const rows = [
    ["Segment", seg ? seg.name : "-"],
    [a.kind === "side" ? "From branch origin" : "From ostium", `${s.toFixed(1)} mm`],
    ["Diameter", `${a.diam[index].toFixed(2)} mm`],
    ["Reference", `${a.ref[index].toFixed(2)} mm`],
    ["Narrowing", `${a.pct[index].toFixed(1)}%`],
  ];
  if (seg && seg.nondiagnostic) rows.push(["Segment status", "non-diagnostic: not graded"]);
  if (les) rows.push(["Lesion", `${les.stenosis_pct.toFixed(1)}% (${les.band})` +
    (les.graded === false ? ", " + (les.ungraded_reason || "one-sided reference") + ", not graded" : "")]);
  if (seg && seg.plaque) rows.push(["Plaque", `${(seg.plaque.noncalcified + seg.plaque.low_attenuation).toFixed(1)} soft / ${seg.plaque.calcified.toFixed(1)} calc mm³`]);
  const pl = (a.plaques || []).find((p) => index >= p.start_idx - 1 && index <= p.end_idx + 1);
  if (pl && pl.scored !== false && state.results.risk?.reportable !== false) {
    const f = pl.features;
    const yes = [f.low_attenuation && "low-attenuation core",
      f.positive_remodelling && `positive remodelling (index ${pl.remodelling_index.toFixed(2)})`,
      f.spotty_calcium && "spotty calcium"].filter(Boolean);
    rows.push(["High-risk features", yes.length ? yes.join(", ") : "none"]);
    rows.push(["Plaque type", pl.scored === false ? `not scored (${pl.unscored_reason || "non-diagnostic"})`
      : pl.high_risk ? "high-risk features (experimental, not validated)" : pl.composition]);
  }
  const dl = $("sel-info");
  dl.replaceChildren();
  for (const [k, v] of rows) {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    dl.append(dt, dd);
  }
  const flags = $("sel-flags");
  flags.replaceChildren();
  for (const f of (seg ? seg.flags : [])) {
    const div = document.createElement("div");
    div.className = "flag";
    const b = document.createElement("b"); b.textContent = f.check;
    div.append(b, document.createTextNode(f.message));
    flags.appendChild(div);
  }
  if (les && les.at_bridged_gap) {
    const div = document.createElement("div");
    div.className = "flag";
    div.textContent = "This narrowing sits on a bridged gap in the tree: it may be an artefact.";
    flags.appendChild(div);
  }
}

function placeMarker(a, index) {
  const img = $("cpr");
  const y = (index + 0.5) * img.clientHeight / a.points_xyz.length;
  const m = $("cpr-marker");
  m.style.top = `${y}px`;
  m.hidden = false;
}

$("cpr-wrap").addEventListener("click", (e) => {
  if (!state.sel) return;
  const a = state.viewer.arteries.find((x) => x.name === state.sel.artery);
  const img = $("cpr");
  const y = e.clientY - img.getBoundingClientRect().top;
  if (img.complete && img.naturalHeight && img.clientHeight)
    select(a.name, Math.floor(y * a.points_xyz.length / img.clientHeight));
});

document.addEventListener("keydown", (e) => {
  if (!state.sel || ["INPUT", "SELECT"].includes(document.activeElement.tagName)) return;
  const step = e.shiftKey ? 10 : 1;
  if (e.key === "ArrowDown") { select(state.sel.artery, state.sel.index + step); e.preventDefault(); }
  if (e.key === "ArrowUp") { select(state.sel.artery, state.sel.index - step); e.preventDefault(); }
});

// ---------------------------------------------------------------- boot
(async () => {
  setBusy(true);
  try {
    const info = await getJSON("/api/info");
    uploadsAvailable = !!info.totalsegmentator;
    STAGES = info.stages;
    maxUpload = info.max_upload_bytes || Infinity;
    if (info.checkpoint) $("demo-seg").add(new Option("Configured U-Net", "unet"));
    if (!info.totalsegmentator)
      $("upload-hint").textContent = "Real uploads require TotalSegmentator on the server. The demo works without it.";
    else if (!info.checkpoint)
      $("upload-hint").textContent = "No trained model configured. Uploads use the experimental intensity baseline.";
  } catch {
    $("upload-hint").textContent = "Could not check upload support. Reload the page to retry.";
  }
  resetStages();
  const m = location.hash.match(/^#job=([0-9a-f]{32})$/);
  if (m) watch(m[1], clearJob());
  else setBusy(false);
})();
