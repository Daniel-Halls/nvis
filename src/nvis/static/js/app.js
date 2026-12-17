/**
 * nVIS — Full-Featured NIfTI, CIFTI, GIfTI & Atlas Lookup WebGL2 Controller
 */

const COLORMAPS = [
  "gray",
  "warm",
  "cool",
  "red",
  "blue",
  "green",
  "viridis",
  "plasma",
  "magma",
  "inferno",
  "jet",
  "hot",
  "winter",
  "redyell",
  "bluegrn",
  "freesurfer",
  "roi_i256"
];

const CIFTI_EXTS = [
  ".dscalar.nii",
  ".dtseries.nii",
  ".dlabel.nii",
  ".dconn.nii",
  ".pscalar.nii",
  ".ptseries.nii",
  ".pconn.nii",
  ".pdconn.nii",
  ".dpconn.nii",
  ".sdseries.nii",
  ".func.gii",
  ".shape.gii",
  ".label.gii",
  ".curv",
  ".sulc",
  ".thickness",
  ".annot"
];

const SURFACE_EXTS = [
  ".surf.gii",
  ".gii",
  ".mz3",
  ".vtk",
  ".vtp",
  ".stl",
  ".obj",
  ".ply",
  ".pial",
  ".white",
  ".inflated",
  ".sphere",
  ".midthickness",
  ".srf"
];

const TRACT_EXTS = [".tck", ".trk", ".trx", ".fib", ".tt.gz"];

const IMAGE_EXTS = [".png"];

const DEFAULT_SURFACE_TEMPLATES = {
  L: "https://niivue.github.io/niivue-demo-images/lh.pial",
  R: "https://niivue.github.io/niivue-demo-images/rh.pial",
  icbm: "https://niivue.github.io/niivue-demo-images/BrainMesh_ICBM152.lh.mz3"
};

let nv = null;
let currentSceneId = null;
let lastBackendSceneId = null;
let suppressedBackendSceneId = null;

// Workspace & File Explorer State
let currentHost = "localhost";
let availableHosts = ["localhost"];
let hostPaths = {};
let currentFsPath = "";
let parentFsPath = null;
let homeFsPath = "";
let workspaceFsPath = "";
let rawFsEntries = [];
let selectedFsEntry = null;
let explorerOpenMode = "replace";

// Coordinate, Lookup & Header State
let latestCoords = [-24, -2, -20];
let latestLookupResult = null;
let liveLookupTimer = null;
let loadedHeaders = [];
let loadedMeshesMeta = [];
let loadedImages = [];
let activeImageIdx = -1;
let referenceVolume = null;
let compareMode = "blend";
let comparedVolume = null;
let flickerTimer = null;
let toastTimer = null;
let latestSearchResults = [];
const imageView = { x: 0, y: 0, scale: 1, fitted: true };
let play4DTimer = null;
let current4DFrame = 0;
let max4DFrames = 1;
let isRadiological = false;
let isNearestInterp = false;
let isColorbarVisible = true;
let builtInThemes = [];

// ---------------------------------------------------------------------------
// Classification & URL Utilities
// ---------------------------------------------------------------------------
function classifyFileName(fileName) {
  const lower = (fileName || "").toLowerCase();
  if (CIFTI_EXTS.some((ext) => lower.endsWith(ext))) return "cifti";
  if (TRACT_EXTS.some((ext) => lower.endsWith(ext))) return "tractography";
  if (SURFACE_EXTS.some((ext) => lower.endsWith(ext))) return "surface";
  if (IMAGE_EXTS.some((ext) => lower.endsWith(ext))) return "image";
  return "volume";
}

function isMeshOrCiftiName(fileName) {
  const kind = classifyFileName(fileName);
  return kind === "surface" || kind === "cifti" || kind === "tractography";
}

function toAbsoluteUrl(urlOrPath) {
  if (!urlOrPath) return "";
  if (/^(https?:|blob:|data:)/i.test(urlOrPath)) {
    return urlOrPath;
  }
  return new URL(urlOrPath, window.location.origin).href;
}

function makeFileApiUrl(uriOrPath, fileName) {
  if (/^(https?:|blob:|data:)/i.test(uriOrPath)) {
    return uriOrPath;
  }
  const cleanName = fileName || uriOrPath.split("/").pop().split("\\").pop() || "volume.nii.gz";
  return toAbsoluteUrl(`/api/file/${encodeURIComponent(cleanName)}?uri=${encodeURIComponent(uriOrPath)}`);
}

function setElementText(elementId, textValue) {
  const el = document.getElementById(elementId);
  if (el) el.innerText = textValue;
}

function escapeHtml(text) {
  return String(text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showCiftiBanner(message) {
  const banner = document.getElementById("cifti-banner");
  const msg = document.getElementById("cifti-banner-msg");
  if (msg) msg.textContent = message;
  if (banner) banner.style.display = "flex";
}

function hideCiftiBanner() {
  const banner = document.getElementById("cifti-banner");
  if (banner) banner.style.display = "none";
}

// ---------------------------------------------------------------------------
// NiiVue Initialization & Location Feedback
// ---------------------------------------------------------------------------
async function initNiiVue() {
  if (typeof niivue === "undefined") {
    setElementText("scene-title", "Error: NiiVue WebGL2 library not loaded.");
    return;
  }

  nv = new niivue.Niivue({
    backColor: [0.047, 0.067, 0.082, 1.0],
    show3Dcrosshair: true,
    isColorbar: isColorbarVisible,
    isRadiologicalConvention: isRadiological,
    isNearestInterpolation: isNearestInterp,
    loadingText: "Loading neuroimaging data...",
    onLocationChange: handleLocationChange
  });

  await nv.attachTo("gl");
  setViewMode("multi");
  setupDragAndDrop();
  setupImageViewer();
  renderAssistantPane();

  await Promise.allSettled([
    loadAvailableHosts(),
    loadAtlasCatalog(),
    loadThemes()
  ]);

  await pollScene();
  setInterval(pollScene, 2000);
}

function handleLocationChange(data) {
  if (!data) return;
  if (data.mm && data.mm.length >= 3) {
    latestCoords = [
      Math.round(data.mm[0]),
      Math.round(data.mm[1]),
      Math.round(data.mm[2])
    ];
    setElementText(
      "coords-mni",
      `MNI: (${data.mm[0].toFixed(1)}, ${data.mm[1].toFixed(1)}, ${data.mm[2].toFixed(1)})`
    );
    const ix = document.getElementById("input-mni-x");
    const iy = document.getElementById("input-mni-y");
    const iz = document.getElementById("input-mni-z");
    if (ix) ix.value = latestCoords[0];
    if (iy) iy.value = latestCoords[1];
    if (iz) iz.value = latestCoords[2];

    scheduleLiveFSLLookup(latestCoords);
    reportSelectionToServer(data.mm, data.values);
  }

  if (data.values && data.values.length > 0) {
    const rawVal = data.values[0].value !== undefined ? data.values[0].value : data.values[0];
    const displayVal = typeof rawVal === "number" ? rawVal.toFixed(2) : rawVal;
    setElementText("intensity-val", `Val: ${displayVal}`);
  }
}

function scheduleLiveFSLLookup(coords) {
  const liveBox = document.getElementById("live-lookup-checkbox");
  if (!liveBox || !liveBox.checked) return;
  if (liveLookupTimer) clearTimeout(liveLookupTimer);
  liveLookupTimer = setTimeout(() => {
    queryFSLOnlyLive(coords[0], coords[1], coords[2]);
  }, 180);
}

async function reportSelectionToServer(mm, values) {
  try {
    await fetch("/api/scene/selection", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mni: [Number(mm[0].toFixed(2)), Number(mm[1].toFixed(2)), Number(mm[2].toFixed(2))],
        values: values || []
      })
    });
  } catch (_) {
    // Non-blocking feedback
  }
}

async function queryFSLOnlyLive(x, y, z) {
  try {
    const minProb = document.getElementById("min-prob-select")?.value || "5";
    const atlasKey = document.getElementById("atlas-filter-select")?.value || "";
    let url = `/api/fsl-atlas?x=${x}&y=${y}&z=${z}&min_prob=${encodeURIComponent(minProb)}`;
    if (atlasKey) url += `&atlas=${encodeURIComponent(atlasKey)}`;
    const resp = await fetch(url);
    if (!resp.ok) return;
    const fslData = await resp.json();
    const hits = fslData.hits || [];
    renderFSLTable(hits);

    if (hits.length > 0) {
      const topHit = hits[0];
      const probTxt = topHit.atlas_type === "Probabilistic"
        ? ` (${Math.round(topHit.probability)}%)`
        : "";
      setElementText("hud-anatomy", `${topHit.region_name}${probTxt} — ${topHit.atlas_key}`);
    } else {
      setElementText("hud-anatomy", `MNI (${x}, ${y}, ${z}) — No FSL atlas hit`);
    }
  } catch (_) {
    // Ignore transient live errors
  }
}

// ---------------------------------------------------------------------------
// View Modes, Display Toggles & Themes
// ---------------------------------------------------------------------------
function normalizeViewKey(mode) {
  if (typeof mode === "number") {
    const axialVal = nv?.sliceTypeAxial ?? niivue?.SLICE_TYPE?.AXIAL ?? 0;
    const coronalVal = nv?.sliceTypeCoronal ?? niivue?.SLICE_TYPE?.CORONAL ?? 1;
    const sagittalVal = nv?.sliceTypeSagittal ?? niivue?.SLICE_TYPE?.SAGITTAL ?? 2;
    const multiVal = nv?.sliceTypeMultiplanar ?? niivue?.SLICE_TYPE?.MULTIPLANAR ?? 3;
    const renderVal = nv?.sliceTypeRender ?? niivue?.SLICE_TYPE?.RENDER ?? 4;
    if (mode === axialVal) return "axial";
    if (mode === coronalVal) return "coronal";
    if (mode === sagittalVal) return "sagittal";
    if (mode === renderVal) return "render3d";
    if (mode === multiVal) return "multi";
    return "multi";
  }
  const key = String(mode || "multi").toLowerCase().trim();
  if (key === "multiplanar" || key === "multi") return "multi";
  if (key === "render3d" || key === "render" || key === "3d") return "render3d";
  if (key === "mosaic") return "mosaic";
  if (key === "axial" || key === "coronal" || key === "sagittal") return key;
  return "multi";
}

function resolveSliceType(modeKey) {
  const sliceEnum = (typeof niivue !== "undefined" && niivue.SLICE_TYPE) ? niivue.SLICE_TYPE : null;
  const map = {
    multi: nv?.sliceTypeMultiplanar ?? sliceEnum?.MULTIPLANAR ?? 3,
    axial: nv?.sliceTypeAxial ?? sliceEnum?.AXIAL ?? 0,
    coronal: nv?.sliceTypeCoronal ?? sliceEnum?.CORONAL ?? 1,
    sagittal: nv?.sliceTypeSagittal ?? sliceEnum?.SAGITTAL ?? 2,
    render3d: nv?.sliceTypeRender ?? sliceEnum?.RENDER ?? 4
  };
  return map[modeKey] !== undefined ? map[modeKey] : map.multi;
}

function setViewMode(mode) {
  if (!nv) return;
  const viewKey = normalizeViewKey(mode);
  if (viewKey === "mosaic") {
    if (typeof nv.setSliceMosaicString === "function") {
      nv.setSliceMosaicString("A -40 -25 -10 5 20 35; C -60 -35 -10 15 40; S -45 -20 0 20 45");
    }
    nv.setSliceType(resolveSliceType("multi"));
  } else {
    if (typeof nv.setSliceMosaicString === "function") {
      nv.setSliceMosaicString("");
    }
    nv.setSliceType(resolveSliceType(viewKey));
  }

  const viewButtons = {
    multi: "btn-multi",
    axial: "btn-axial",
    coronal: "btn-coronal",
    sagittal: "btn-sagittal",
    render3d: "btn-3d",
    mosaic: "btn-mosaic"
  };
  Object.entries(viewButtons).forEach(([key, id]) => {
    const btn = document.getElementById(id);
    if (btn) btn.classList.toggle("active", key === viewKey);
  });
}

function toggleRadiological() {
  if (!nv) return;
  isRadiological = !isRadiological;
  if (typeof nv.setRadiologicalConvention === "function") {
    nv.setRadiologicalConvention(isRadiological);
  } else if (nv.opts) {
    nv.opts.isRadiologicalConvention = isRadiological;
    if (typeof nv.drawScene === "function") nv.drawScene();
  }
  const btn = document.getElementById("btn-toggle-rad");
  if (btn) {
    btn.textContent = isRadiological ? "Radio" : "Neuro";
    btn.classList.toggle("active", isRadiological);
  }
}

function toggleInterpolation() {
  if (!nv) return;
  isNearestInterp = !isNearestInterp;
  if (typeof nv.setInterpolation === "function") {
    nv.setInterpolation(isNearestInterp);
  } else if (nv.opts) {
    nv.opts.isNearestInterpolation = isNearestInterp;
    if (typeof nv.updateGLVolume === "function") nv.updateGLVolume();
  }
  const btn = document.getElementById("btn-toggle-interp");
  if (btn) {
    btn.textContent = isNearestInterp ? "Nearest" : "Linear";
    btn.classList.toggle("active", isNearestInterp);
  }
}

function toggleColorbar() {
  if (!nv) return;
  isColorbarVisible = !isColorbarVisible;
  if (nv.opts) nv.opts.isColorbar = isColorbarVisible;
  if (typeof nv.drawScene === "function") nv.drawScene();
  const btn = document.getElementById("btn-toggle-cbar");
  if (btn) btn.classList.toggle("active", isColorbarVisible);
}

async function saveViewImage() {
  const hasLayers = nv && ((nv.volumes || []).length > 0 || (nv.meshes || []).length > 0);
  if (activeImageIdx >= 0 || !hasLayers) {
    showToast(activeImageIdx >= 0 ? "This is already a PNG file" : "Open a file first");
    return;
  }
  const canvas = document.getElementById("gl");
  const first = (nv.volumes || [])[0] || nv.meshes[0];
  const title = [first.name, compareMode === "blend" ? "" : compareMode].filter(Boolean).join("_");
  try {
    // Draw and capture in one task: WebGL clears its buffer once it is presented
    nv.drawScene();
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    const res = await fetch(`/api/snapshot?name=${encodeURIComponent(title)}`, { method: "POST", body: blob });
    if (!res.ok) throw new Error(res.statusText || `HTTP ${res.status}`);
    showToast(`Saved ${(await res.json()).path}`);
  } catch (err) {
    showToast(`Could not save image: ${err.message || err}`);
  }
}

function showToast(message) {
  const toast = document.getElementById("toast");
  if (!toast) return;
  toast.textContent = message;
  toast.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.style.display = "none"; }, 5000);
}

// ---------------------------------------------------------------------------
// Compare Two Volumes
// ---------------------------------------------------------------------------
function startCompare() {
  if (referenceVolume) {
    openFileExplorerModal("compare");
    return;
  }
  openFileExplorerModal("replace");
  showExplorerError("Open the reference volume first, then press Compare again to choose the second one.");
}

function setCompareMode(mode) {
  if (!nv || !nv.volumes || nv.volumes.length < 2) return;
  restoreComparedVolume();
  const vol = nv.volumes[nv.volumes.length - 1];
  if (mode === "edges" && (vol.hdr.datatypeCode === 128 || vol.hdr.datatypeCode === 2304)) {
    showToast("Edges need a greyscale volume");
    mode = "blend";
  }
  compareMode = mode;

  if (mode !== "blend") {
    const { img, cal_min, cal_max, opacity, colormap } = vol;
    const { datatypeCode, scl_slope, scl_inter } = vol.hdr;
    comparedVolume = {
      vol,
      props: { img, cal_min, cal_max, opacity, colormap },
      hdr: { datatypeCode, scl_slope, scl_inter }
    };
    vol.opacity = 1;
  }
  if (mode === "edges") {
    const { edges, threshold } = computeEdges(vol);
    vol.img = edges;
    Object.assign(vol.hdr, { datatypeCode: 16, scl_slope: 1, scl_inter: 0 });
    vol.cal_min = threshold;
    vol.cal_max = threshold * 1.01;
  } else if (mode === "flicker") {
    // Alternating grey with grey makes movement, not colour, stand out
    if (vol.colormap === "red") vol.colormap = "gray";
    let visible = true;
    flickerTimer = setInterval(() => {
      visible = !visible;
      vol.opacity = visible ? 1 : 0;
      nv.updateGLVolume();
    }, 600);
  }
  nv.updateGLVolume();
  updateLayerUI();
}

function computeEdges(vol) {
  // Gradient magnitude per mm on the volume's own grid, for the current frame
  const [, nx, ny, nz] = vol.hdr.dims;
  const [, dx, dy, dz] = vol.hdr.pixDims.map((d) => Math.abs(d) || 1);
  const nxy = nx * ny;
  const count = nxy * nz;
  const offset = (vol.frame4D || 0) * count;
  const src = vol.img;
  const edges = new Float32Array(src.length);
  for (let z = 1; z < nz - 1; z++) {
    for (let y = 1; y < ny - 1; y++) {
      for (let x = 1, i = offset + z * nxy + y * nx + 1; x < nx - 1; x++, i++) {
        edges[i] = Math.hypot(
          (src[i + 1] - src[i - 1]) / dx,
          (src[i + nx] - src[i - nx]) / dy,
          (src[i + nxy] - src[i - nxy]) / dz
        );
      }
    }
  }
  // Keep the strongest 15% of non-flat voxels, estimated from a sample
  const step = Math.max(1, Math.floor(count / 200000));
  const sample = [];
  for (let i = offset; i < offset + count; i += step) {
    if (edges[i] > 0) sample.push(edges[i]);
  }
  sample.sort((a, b) => a - b);
  return { edges, threshold: sample[Math.floor(sample.length * 0.85)] || 1 };
}

function restoreComparedVolume() {
  clearInterval(flickerTimer);
  flickerTimer = null;
  compareMode = "blend";
  if (!comparedVolume) return;
  const { vol, props, hdr } = comparedVolume;
  comparedVolume = null;
  Object.assign(vol, props);
  Object.assign(vol.hdr, hdr);
  if (nv.volumes.includes(vol)) nv.updateGLVolume();
}

function updateComparePanel() {
  const count = (nv && nv.volumes) ? nv.volumes.length : 0;
  if (count < 2) restoreComparedVolume();
  const section = document.getElementById("compare-section");
  if (section) section.style.display = count < 2 ? "none" : "flex";
  ["blend", "edges", "flicker"].forEach((mode) => {
    const btn = document.getElementById(`btn-compare-${mode}`);
    if (btn) btn.classList.toggle("active", mode === compareMode);
  });
}

function onCrosshairWidthChange(val) {
  if (!nv) return;
  const w = parseFloat(val);
  if (typeof nv.setCrosshairWidth === "function") {
    nv.setCrosshairWidth(w);
  } else if (nv.opts) {
    nv.opts.crosshairWidth = w;
    if (typeof nv.drawScene === "function") nv.drawScene();
  }
}

function onClipDepthChange(val) {
  if (!nv) return;
  const depth = parseFloat(val);
  if (typeof nv.setClipPlane === "function") {
    nv.setClipPlane([depth, 270, 0]);
  }
}

function onGlobalMeshShaderChange(shaderName) {
  if (!nv || !nv.meshes) return;
  nv.meshes.forEach((mesh, idx) => {
    if (typeof nv.setMeshShader === "function") {
      try {
        nv.setMeshShader(mesh.id !== undefined ? mesh.id : idx, shaderName);
      } catch (_) {
        // Fallback ignore
      }
    }
  });
}

function resetCamera() {
  if (!nv) return;
  if (typeof nv.setRenderAzimuthElevation === "function") {
    nv.setRenderAzimuthElevation(110, 15);
  }
  if (typeof nv.setClipPlane === "function") {
    nv.setClipPlane([2, 270, 0]);
  }
  const slider = document.getElementById("clip-depth-slider");
  if (slider) slider.value = "2";
}

function toggleSidebar(side) {
  const el = document.getElementById(side === "left" ? "sidebar-left" : "sidebar-right");
  const btn = document.getElementById(side === "left" ? "btn-toggle-layers" : "btn-toggle-lookup");
  if (!el) return;
  const isCollapsed = el.classList.toggle("collapsed");
  if (btn) btn.classList.toggle("active", !isCollapsed);
  setTimeout(() => {
    if (nv && typeof nv.resizeListener === "function") nv.resizeListener();
  }, 50);
}

function switchRightTab(tabName) {
  ["lookup", "search", "header", "assistant"].forEach((t) => {
    const btn = document.getElementById(`rtab-${t}`);
    const pane = document.getElementById(`pane-${t}`);
    if (btn) btn.classList.toggle("active", t === tabName);
    if (pane) pane.classList.toggle("active", t === tabName);
  });
}

function switchLocationSubtab(tabName) {
  const btnFsl = document.getElementById("tab-btn-fsl");
  const btnNs = document.getElementById("tab-btn-neurosynth");
  const fslCont = document.getElementById("fsl-table-container");
  const nsCont = document.getElementById("neurosynth-table-container");
  if (btnFsl) btnFsl.classList.toggle("active", tabName === "fsl");
  if (btnNs) btnNs.classList.toggle("active", tabName === "neurosynth");
  if (fslCont) fslCont.style.display = tabName === "fsl" ? "block" : "none";
  if (nsCont) nsCont.style.display = tabName === "neurosynth" ? "block" : "none";
}

async function loadThemes() {
  try {
    const resp = await fetch("/api/themes");
    if (!resp.ok) return;
    const data = await resp.json();
    builtInThemes = data.themes || [];
  } catch (_) {
    builtInThemes = [];
  }
}

function applyThemeByName(themeName) {
  const theme = builtInThemes.find((t) => t.name === themeName);
  if (!theme) return;
  const root = document.documentElement;
  Object.entries(theme.css_variables || {}).forEach(([k, v]) => {
    root.style.setProperty(k, v);
  });
  if (nv && Array.isArray(theme.canvas_bg) && nv.opts) {
    nv.opts.backColor = theme.canvas_bg;
    if (typeof nv.drawScene === "function") nv.drawScene();
  }
}

// ---------------------------------------------------------------------------
// Volume, Surface, CIFTI & Tractography Loading Engine
// ---------------------------------------------------------------------------
async function loadSingleBufferFallback(buffer, entry) {
  const fileName = entry.name || "volume.nii.gz";
  const fileObj = new File([buffer], fileName);
  if (typeof nv.loadFromArrayBuffer === "function") {
    try {
      await nv.loadFromArrayBuffer(buffer, fileName);
      return;
    } catch (bufErr) {
      console.warn("loadFromArrayBuffer failed:", bufErr);
    }
  }
  if (typeof nv.loadFromFile === "function") {
    try {
      await nv.loadFromFile(fileObj);
      return;
    } catch (fileErr) {
      console.warn("loadFromFile failed:", fileErr);
    }
  }
  const blobUrl = URL.createObjectURL(fileObj);
  try {
    await nv.loadVolumes([{ ...entry, url: blobUrl, name: fileName }]);
  } finally {
    URL.revokeObjectURL(blobUrl);
  }
}

async function loadEntriesIntoNiiVue(entries, mode = "replace") {
  if (!nv || !entries || entries.length === 0) return;

  const normalized = entries.map((item) => ({
    ...item,
    url: toAbsoluteUrl(item.url),
    name: item.name || "volume.nii.gz",
    colormap: item.colormap || "gray",
    opacity: item.opacity !== undefined ? item.opacity : 1.0
  }));

  const volumeItems = [];
  const meshItems = [];
  const ciftiItems = [];
  const imageItems = [];

  normalized.forEach((item) => {
    const kind = item.asset_kind || classifyFileName(item.name);
    if (kind === "surface" || kind === "tractography") {
      meshItems.push(item);
    } else if (kind === "cifti") {
      ciftiItems.push(item);
    } else if (kind === "image") {
      imageItems.push(item);
    } else {
      volumeItems.push(item);
    }
  });

  restoreComparedVolume();

  // 0. Show 2D images; an image-only scene replaces whatever was on the canvas
  if (mode === "overlay") {
    if (imageItems.length > 0) setImages([...loadedImages, ...imageItems], loadedImages.length);
    else hideImageViewer();
  } else {
    setImages(imageItems);
    if (imageItems.length === normalized.length) await clearCanvasLayers();
  }

  // 1. Load Volumetric Layers (NIfTI / MGZ / NRRD / DICOM)
  if (volumeItems.length > 0) {
    if (mode === "overlay" && nv.volumes && nv.volumes.length > 0 && typeof nv.addVolumeFromUrl === "function") {
      for (const vol of volumeItems) {
        await nv.addVolumeFromUrl(vol);
      }
    } else {
      try {
        await nv.loadVolumes(volumeItems);
      } catch (directErr) {
        console.warn("Direct NiiVue loadVolumes failed, falling back to fetch buffer:", directErr);
        for (const entry of volumeItems) {
          const resp = await fetch(entry.url);
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          const buffer = await resp.arrayBuffer();
          await loadSingleBufferFallback(buffer, entry);
        }
      }
    }
  }

  // 2. Load Surfaces & Tractography Meshes
  if (meshItems.length > 0) {
    const formattedMeshes = meshItems.map((m) => ({
      url: m.url,
      name: m.name,
      opacity: m.opacity !== undefined ? m.opacity : 1.0,
      layers: (m.layers || []).map((ly) => ({
        url: toAbsoluteUrl(ly.url),
        name: ly.name,
        colormap: ly.colormap || "warm",
        opacity: ly.opacity !== undefined ? ly.opacity : 1.0,
        cal_min: ly.cal_min,
        cal_max: ly.cal_max,
        frame4D: ly.frame_4d || 0
      }))
    }));

    if (mode === "overlay" && nv.meshes && nv.meshes.length > 0 && typeof nv.addMeshFromUrl === "function") {
      for (const mObj of formattedMeshes) {
        await nv.addMeshFromUrl(mObj);
        loadedMeshesMeta.push(mObj);
      }
    } else if (typeof nv.loadMeshes === "function") {
      await nv.loadMeshes(formattedMeshes);
      loadedMeshesMeta = [...formattedMeshes];
    } else if (typeof nv.loadImages === "function") {
      await nv.loadImages(formattedMeshes);
      loadedMeshesMeta = [...formattedMeshes];
    }
  }

  // 3. Load Standalone CIFTI / GIfTI Overlays onto active or template surface
  if (ciftiItems.length > 0) {
    await attachCiftiOverlays(ciftiItems);
  }

  updateLayerUI();
  update4DScrubberState();
}

async function attachCiftiOverlays(ciftiItems) {
  if (!nv) return;
  const formattedOverlays = ciftiItems.map((c) => ({
    url: toAbsoluteUrl(c.url),
    name: c.name,
    colormap: c.colormap || "warm",
    opacity: c.opacity !== undefined ? c.opacity : 1.0,
    cal_min: c.cal_min,
    cal_max: c.cal_max,
    frame4D: c.frame_4d || 0
  }));

  if (loadedMeshesMeta.length > 0 && typeof nv.loadMeshes === "function") {
    loadedMeshesMeta = loadedMeshesMeta.map((m) => ({
      ...m,
      layers: [...(m.layers || []), ...formattedOverlays]
    }));
    await nv.loadMeshes(loadedMeshesMeta);
    hideCiftiBanner();
    return;
  }

  // No surface loaded yet: pair with default template cortical surface
  const firstName = ciftiItems[0].name || "";
  const isRightOnly = /(^|[._-])(hemi-r|rh|right|r)(?=[._-]|$)/i.test(firstName);
  const surfUrl = isRightOnly ? DEFAULT_SURFACE_TEMPLATES.R : DEFAULT_SURFACE_TEMPLATES.icbm;
  const surfName = isRightOnly ? "rh.pial (template)" : "BrainMesh_ICBM152.lh.mz3 (template)";

  const templateMesh = {
    url: surfUrl,
    name: surfName,
    opacity: 1.0,
    layers: formattedOverlays
  };

  if (typeof nv.loadMeshes === "function") {
    try {
      await nv.loadMeshes([templateMesh]);
      loadedMeshesMeta = [templateMesh];
      setViewMode("render3d");
      showCiftiBanner(`Paired CIFTI/overlay "${firstName}" onto template surface (${surfName}).`);
      return;
    } catch (meshErr) {
      console.warn("Template surface pairing failed, attempting direct load:", meshErr);
    }
  }

  if (typeof nv.loadImages === "function") {
    await nv.loadImages(formattedOverlays);
  }
}

async function clearCanvasLayers() {
  try {
    if (typeof nv.loadVolumes === "function") await nv.loadVolumes([]);
    if (typeof nv.loadMeshes === "function") await nv.loadMeshes([]);
  } catch (_) {
    // Ignore clear exceptions
  }
  loadedMeshesMeta = [];
  hideCiftiBanner();
}

async function clearScene() {
  if (!nv) return;
  await clearCanvasLayers();
  setImages([]);
  referenceVolume = null;
  loadedHeaders = [];
  suppressedBackendSceneId = lastBackendSceneId;
  currentSceneId = "cleared_" + Date.now();
  setElementText("scene-title", "Scene cleared — Open NIfTI, CIFTI, or GIfTI");
  updateLayerUI();
  update4DScrubberState();
  renderHeaderInspector();
}

// ---------------------------------------------------------------------------
// 2D Image Viewer (PNG)
// ---------------------------------------------------------------------------
function setImages(images, showIdx = 0) {
  const keptUrls = new Set(images.map((im) => im.url));
  loadedImages.forEach((im) => {
    if (im.url.startsWith("blob:") && !keptUrls.has(im.url)) URL.revokeObjectURL(im.url);
  });
  loadedImages = images;
  if (images.length > 0) showImage(showIdx);
  else hideImageViewer();
}

function showImage(idx) {
  const image = loadedImages[idx];
  const viewer = document.getElementById("image-viewer");
  const img = document.getElementById("image-viewer-img");
  if (!image || !viewer || !img) return;
  activeImageIdx = idx;

  const errorBox = document.getElementById("image-viewer-error");
  if (errorBox) errorBox.style.display = "none";
  img.style.visibility = "hidden";
  img.onload = () => {
    img.style.visibility = "visible";
    fitImage();
  };
  img.onerror = () => {
    setElementText("image-viewer-info", "");
    if (errorBox) {
      errorBox.textContent = `Could not display "${image.name}". It may be incomplete or not a valid PNG.`;
      errorBox.style.display = "block";
    }
  };
  img.src = image.url;

  setElementText("image-viewer-name", image.name);
  setElementText("image-viewer-count", `${idx + 1} / ${loadedImages.length}`);
  const nav = document.getElementById("image-viewer-nav");
  if (nav) nav.style.display = loadedImages.length > 1 ? "flex" : "none";
  viewer.style.display = "block";
  const container = document.getElementById("canvas-container");
  if (container) container.classList.add("showing-image");
}

function hideImageViewer() {
  activeImageIdx = -1;
  const viewer = document.getElementById("image-viewer");
  if (viewer) viewer.style.display = "none";
  const container = document.getElementById("canvas-container");
  if (container) container.classList.remove("showing-image");
}

function stepImage(delta) {
  const count = loadedImages.length;
  if (activeImageIdx < 0 || count < 2) return;
  showImage((activeImageIdx + delta + count) % count);
}

function removeImage(idx) {
  const wasHidden = activeImageIdx < 0;
  const remaining = loadedImages.filter((_, i) => i !== idx);
  const nextIdx = activeImageIdx > idx ? activeImageIdx - 1 : activeImageIdx;
  setImages(remaining, Math.max(0, Math.min(nextIdx, remaining.length - 1)));
  if (wasHidden) hideImageViewer();
  updateLayerUI();
}

function applyImageTransform() {
  const img = document.getElementById("image-viewer-img");
  if (!img) return;
  const { x, y, scale } = imageView;
  img.style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
  setElementText(
    "image-viewer-info",
    `${img.naturalWidth} × ${img.naturalHeight} px • ${Math.round(scale * 100)}%`
  );
}

function centreImageAtScale(scale) {
  const stage = document.getElementById("image-viewer-stage");
  const img = document.getElementById("image-viewer-img");
  if (!stage || !img || !img.naturalWidth) return;
  imageView.scale = scale;
  imageView.x = (stage.clientWidth - img.naturalWidth * scale) / 2;
  imageView.y = (stage.clientHeight - img.naturalHeight * scale) / 2;
  applyImageTransform();
}

function fitImage() {
  const stage = document.getElementById("image-viewer-stage");
  const img = document.getElementById("image-viewer-img");
  if (!stage || !stage.clientWidth || !img || !img.naturalWidth) return;
  imageView.fitted = true;
  centreImageAtScale(Math.min(
    stage.clientWidth / img.naturalWidth,
    stage.clientHeight / img.naturalHeight
  ));
}

function showImageActualSize() {
  imageView.fitted = false;
  centreImageAtScale(1);
}

function zoomImageAt(px, py, factor) {
  const next = Math.min(40, Math.max(0.02, imageView.scale * factor));
  const ratio = next / imageView.scale;
  imageView.x = px - (px - imageView.x) * ratio;
  imageView.y = py - (py - imageView.y) * ratio;
  imageView.scale = next;
  imageView.fitted = false;
  applyImageTransform();
}

function zoomImageBy(factor) {
  const stage = document.getElementById("image-viewer-stage");
  if (stage) zoomImageAt(stage.clientWidth / 2, stage.clientHeight / 2, factor);
}

function handleImageViewerKey(e) {
  if (activeImageIdx < 0 || e.metaKey || e.ctrlKey || e.altKey) return;
  if (/^(INPUT|SELECT|TEXTAREA)$/.test(e.target?.tagName || "")) return;
  if (e.key === "ArrowLeft") stepImage(-1);
  else if (e.key === "ArrowRight") stepImage(1);
  else if (e.key === "+" || e.key === "=") zoomImageBy(1.25);
  else if (e.key === "-") zoomImageBy(0.8);
  else if (e.key === "0") fitImage();
}

function setupImageViewer() {
  const stage = document.getElementById("image-viewer-stage");
  if (!stage) return;
  let drag = null;
  stage.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = stage.getBoundingClientRect();
    // Chromium reports a trackpad pinch as ctrl+wheel with much smaller deltas
    const speed = e.ctrlKey ? 0.01 : 0.002;
    zoomImageAt(e.clientX - rect.left, e.clientY - rect.top, Math.exp(-e.deltaY * speed));
  }, { passive: false });
  // WebKit (the macOS desktop window) reports a pinch as gesture events instead
  let lastGestureScale = 1;
  stage.addEventListener("gesturestart", (e) => {
    e.preventDefault();
    lastGestureScale = 1;
  });
  stage.addEventListener("gesturechange", (e) => {
    e.preventDefault();
    const rect = stage.getBoundingClientRect();
    zoomImageAt(e.clientX - rect.left, e.clientY - rect.top, e.scale / lastGestureScale);
    lastGestureScale = e.scale;
  });
  stage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    drag = { x: e.clientX - imageView.x, y: e.clientY - imageView.y };
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!drag) return;
    imageView.x = e.clientX - drag.x;
    imageView.y = e.clientY - drag.y;
    imageView.fitted = false;
    applyImageTransform();
  });
  const endDrag = () => { drag = null; };
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);
  stage.addEventListener("dblclick", fitImage);
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => { if (imageView.fitted) fitImage(); }).observe(stage);
  }
}

// ---------------------------------------------------------------------------
// Built-In Demo Presets (MNI152 Volume + Cortical Surface Overlay)
// ---------------------------------------------------------------------------
async function loadDemoVolume() {
  if (!nv) return;
  try {
    hideCiftiBanner();
    setElementText("scene-title", "Loading MNI152 template...");
    loadedMeshesMeta = [];
    if (typeof nv.loadMeshes === "function") {
      try { await nv.loadMeshes([]); } catch (_) {}
    }
    await loadEntriesIntoNiiVue([{
      url: "https://niivue.github.io/niivue-demo-images/mni152.nii.gz",
      name: "mni152.nii.gz",
      asset_kind: "volume",
      colormap: "gray",
      opacity: 1.0
    }], "replace");
    suppressedBackendSceneId = lastBackendSceneId;
    currentSceneId = "demo_mni152";
    referenceVolume = { artifact_uri: nv.volumes[0].url, name: "mni152.nii.gz" };
    setElementText("scene-title", "nVIS: MNI152 Standard Template");
    setViewMode("multi");
  } catch (err) {
    setElementText("scene-title", `Error: ${err.message || err}`);
  }
}

async function loadDemoSurface() {
  if (!nv) return;
  try {
    hideCiftiBanner();
    setElementText("scene-title", "Loading cortical surface & overlay demo...");
    if (typeof nv.loadVolumes === "function") {
      try { await nv.loadVolumes([]); } catch (_) {}
    }
    const demoMesh = {
      url: "https://niivue.github.io/niivue-demo-images/BrainMesh_ICBM152.lh.mz3",
      name: "BrainMesh_ICBM152.lh.mz3",
      asset_kind: "surface",
      opacity: 1.0,
      layers: [{
        url: "https://niivue.github.io/niivue-demo-images/BrainMesh_ICBM152.lh.motor.mz3",
        name: "motor_overlay.mz3",
        colormap: "warm",
        opacity: 0.9,
        cal_min: 0.5,
        cal_max: 5.5
      }]
    };
    await loadEntriesIntoNiiVue([demoMesh], "replace");
    suppressedBackendSceneId = lastBackendSceneId;
    currentSceneId = "demo_surface";
    referenceVolume = null;
    setElementText("scene-title", "nVIS: ICBM152 Cortical Surface + Motor Overlay");
    setViewMode("render3d");
  } catch (err) {
    setElementText("scene-title", `Error: ${err.message || err}`);
  }
}

// ---------------------------------------------------------------------------
// Layer Sidebar Rendering & Interactive Controls
// ---------------------------------------------------------------------------
function updateLayerUI() {
  const container = document.getElementById("layers-list");
  if (!container) return;

  const vols = (nv && nv.volumes) ? nv.volumes : [];
  const meshes = (nv && nv.meshes) ? nv.meshes : [];
  const totalLayers = vols.length + meshes.length + loadedImages.length;
  setElementText("hud-layers", totalLayers);
  updateComparePanel();

  if (totalLayers === 0) {
    container.innerHTML = `
      <div class="empty-panel-hint">
        No files loaded yet.<br>
        Open a <strong>NIfTI</strong>, <strong>CIFTI</strong> (<code>.dscalar.nii</code>, <code>.dtseries.nii</code>, <code>.dlabel.nii</code>), <strong>GIfTI</strong> (<code>.surf.gii</code>), <strong>PNG</strong>, or drag &amp; drop files onto the canvas.
      </div>`;
    return;
  }

  container.innerHTML = "";

  // Render 2D Image Cards
  loadedImages.forEach((image, idx) => {
    const card = document.createElement("div");
    card.className = "layer-card";
    card.innerHTML = `
      <div class="layer-card-header">
        <span class="layer-badge badge-image">PNG</span>
        <span class="layer-name" title="${escapeHtml(image.name)}">${escapeHtml(image.name)}</span>
        <button class="mini-btn" onclick="showImage(${idx})" title="Show image">Show</button>
        <button class="mini-btn" onclick="removeImage(${idx})" title="Remove image">&times;</button>
      </div>
    `;
    container.appendChild(card);
  });

  // Render Volume Layer Cards
  vols.forEach((vol, idx) => {
    const card = document.createElement("div");
    card.className = "layer-card";
    const name = vol.name || `Volume ${idx + 1}`;
    const curCmap = vol.colormap || "gray";
    const curOp = vol.opacity !== undefined ? Math.round(vol.opacity * 100) : 100;
    const calMin = vol.cal_min !== undefined ? Number(vol.cal_min).toFixed(2) : "";
    const calMax = vol.cal_max !== undefined ? Number(vol.cal_max).toFixed(2) : "";

    const cmapOptions = COLORMAPS.map((cm) =>
      `<option value="${cm}" ${cm === curCmap ? "selected" : ""}>${cm}</option>`
    ).join("");

    card.innerHTML = `
      <div class="layer-card-header">
        <span class="layer-badge badge-vol">VOL</span>
        <span class="layer-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>
        <button class="mini-btn" onclick="removeVolumeLayer(${idx})" title="Remove volume">&times;</button>
      </div>
      <div class="layer-row">
        <span>CMap</span>
        <select class="compact-select" onchange="setVolumeColormap(${idx}, this.value)">${cmapOptions}</select>
      </div>
      <div class="layer-row">
        <span>Opacity</span>
        <input type="range" min="0" max="100" value="${curOp}" oninput="setVolumeOpacity(${idx}, this.value)">
        <span class="mono-badge" id="vol-op-val-${idx}">${curOp}%</span>
      </div>
      <div class="layer-row">
        <span>Min/Max</span>
        <input type="number" step="any" value="${calMin}" placeholder="min" onchange="setVolumeCalRange(${idx}, this.value, null)">
        <input type="number" step="any" value="${calMax}" placeholder="max" onchange="setVolumeCalRange(${idx}, null, this.value)">
      </div>
    `;
    container.appendChild(card);
  });

  // Render Mesh / Surface / CIFTI / Tractography Layer Cards
  meshes.forEach((mesh, mIdx) => {
    const card = document.createElement("div");
    card.className = "layer-card";
    const name = mesh.name || `Mesh ${mIdx + 1}`;
    const kind = classifyFileName(name);
    const badgeClass = kind === "tractography" ? "badge-tract" : "badge-surf";
    const badgeText = kind === "tractography" ? "TRACT" : "SURF";
    const curOp = mesh.opacity !== undefined ? Math.round(mesh.opacity * 100) : 100;

    let subOverlaysHtml = "";
    const meshLayers = mesh.layers || [];
    meshLayers.forEach((ly, lIdx) => {
      const lyName = ly.name || `Overlay ${lIdx + 1}`;
      const lyCmap = ly.colormap || "warm";
      const lyOp = ly.opacity !== undefined ? Math.round(ly.opacity * 100) : 100;
      const lyOpts = COLORMAPS.map((cm) =>
        `<option value="${cm}" ${cm === lyCmap ? "selected" : ""}>${cm}</option>`
      ).join("");
      subOverlaysHtml += `
        <div class="sub-overlay-block">
          <div class="layer-card-header">
            <span class="layer-badge badge-cifti">CIFTI</span>
            <span class="layer-name" title="${escapeHtml(lyName)}">${escapeHtml(lyName)}</span>
          </div>
          <div class="layer-row">
            <span>CMap</span>
            <select class="compact-select" onchange="setMeshLayerColormap(${mIdx}, ${lIdx}, this.value)">${lyOpts}</select>
          </div>
          <div class="layer-row">
            <span>Opacity</span>
            <input type="range" min="0" max="100" value="${lyOp}" oninput="setMeshLayerOpacity(${mIdx}, ${lIdx}, this.value)">
            <span class="mono-badge">${lyOp}%</span>
          </div>
        </div>
      `;
    });

    card.innerHTML = `
      <div class="layer-card-header">
        <span class="layer-badge ${badgeClass}">${badgeText}</span>
        <span class="layer-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>
        <button class="mini-btn" onclick="removeMeshLayer(${mIdx})" title="Remove mesh">&times;</button>
      </div>
      <div class="layer-row">
        <span>Opacity</span>
        <input type="range" min="0" max="100" value="${curOp}" oninput="setMeshOpacity(${mIdx}, this.value)">
        <span class="mono-badge" id="mesh-op-val-${mIdx}">${curOp}%</span>
      </div>
      ${subOverlaysHtml}
    `;
    container.appendChild(card);
  });
}

function setVolumeColormap(volIdx, cmapName) {
  if (!nv || !nv.volumes || !nv.volumes[volIdx]) return;
  const vol = nv.volumes[volIdx];
  nv.setColorMap(vol.id, cmapName);
  nv.updateGLVolume();
}

function setVolumeOpacity(volIdx, pctVal) {
  if (!nv || !nv.volumes || !nv.volumes[volIdx]) return;
  const opacity = parseFloat(pctVal) / 100.0;
  nv.setOpacity(volIdx, opacity);
  setElementText(`vol-op-val-${volIdx}`, `${Math.round(opacity * 100)}%`);
}

function setVolumeCalRange(volIdx, minStr, maxStr) {
  if (!nv || !nv.volumes || !nv.volumes[volIdx]) return;
  const vol = nv.volumes[volIdx];
  if (minStr !== null && minStr !== "") vol.cal_min = parseFloat(minStr);
  if (maxStr !== null && maxStr !== "") vol.cal_max = parseFloat(maxStr);
  nv.updateGLVolume();
}

function removeVolumeLayer(volIdx) {
  if (!nv || !nv.volumes || !nv.volumes[volIdx]) return;
  if (typeof nv.removeVolumeByIndex === "function") {
    nv.removeVolumeByIndex(volIdx);
  } else if (typeof nv.removeVolume === "function") {
    nv.removeVolume(nv.volumes[volIdx]);
  }
  updateLayerUI();
  update4DScrubberState();
}

function setMeshOpacity(meshIdx, pctVal) {
  if (!nv || !nv.meshes || !nv.meshes[meshIdx]) return;
  const opacity = parseFloat(pctVal) / 100.0;
  const mesh = nv.meshes[meshIdx];
  if (typeof nv.setMeshProperty === "function") {
    nv.setMeshProperty(mesh.id, "opacity", opacity);
  } else {
    mesh.opacity = opacity;
    if (typeof nv.drawScene === "function") nv.drawScene();
  }
  setElementText(`mesh-op-val-${meshIdx}`, `${Math.round(opacity * 100)}%`);
}

function setMeshLayerColormap(meshIdx, layerIdx, cmapName) {
  if (!nv || !nv.meshes || !nv.meshes[meshIdx]) return;
  const mesh = nv.meshes[meshIdx];
  if (typeof nv.setMeshLayerProperty === "function") {
    try {
      nv.setMeshLayerProperty(mesh.id, layerIdx, "colormap", cmapName);
    } catch (_) {
      nv.setMeshLayerProperty(meshIdx, layerIdx, { colormap: cmapName });
    }
  }
}

function setMeshLayerOpacity(meshIdx, layerIdx, pctVal) {
  if (!nv || !nv.meshes || !nv.meshes[meshIdx]) return;
  const mesh = nv.meshes[meshIdx];
  const opacity = parseFloat(pctVal) / 100.0;
  if (typeof nv.setMeshLayerProperty === "function") {
    try {
      nv.setMeshLayerProperty(mesh.id, layerIdx, "opacity", opacity);
    } catch (_) {
      nv.setMeshLayerProperty(meshIdx, layerIdx, { opacity });
    }
  }
}

function removeMeshLayer(meshIdx) {
  if (!nv || !nv.meshes || !nv.meshes[meshIdx]) return;
  if (typeof nv.removeMesh === "function") {
    nv.removeMesh(nv.meshes[meshIdx]);
  }
  loadedMeshesMeta.splice(meshIdx, 1);
  updateLayerUI();
  update4DScrubberState();
}

// ---------------------------------------------------------------------------
// 4D Time-Series & Multi-Map Scrubber (fMRI NIfTI + CIFTI dtseries/dscalar)
// ---------------------------------------------------------------------------
function update4DScrubberState() {
  const sec = document.getElementById("scrubber-section");
  const slider = document.getElementById("frame-slider");
  if (!sec || !slider || !nv) return;

  let detectedFrames = 1;
  if (nv.volumes && nv.volumes.length > 0) {
    const v0 = nv.volumes[0];
    if (v0.nFrame4D && v0.nFrame4D > 1) detectedFrames = v0.nFrame4D;
    else if (v0.dims && v0.dims[4] > 1) detectedFrames = v0.dims[4];
  }
  if (nv.meshes && nv.meshes.length > 0) {
    nv.meshes.forEach((m) => {
      (m.layers || []).forEach((ly) => {
        if (ly.nFrame4D && ly.nFrame4D > detectedFrames) {
          detectedFrames = ly.nFrame4D;
        }
      });
    });
  }

  max4DFrames = detectedFrames;
  if (max4DFrames > 1) {
    sec.style.display = "flex";
    slider.max = String(max4DFrames - 1);
    current4DFrame = Math.min(current4DFrame, max4DFrames - 1);
    slider.value = String(current4DFrame);
    setElementText("frame-counter", `${current4DFrame + 1} / ${max4DFrames}`);
  } else {
    sec.style.display = "none";
    stopPlay4D();
  }
}

function setFrame4DIndex(frameIdx) {
  if (!nv || max4DFrames <= 1) return;
  current4DFrame = Math.max(0, Math.min(max4DFrames - 1, frameIdx));
  const slider = document.getElementById("frame-slider");
  if (slider) slider.value = String(current4DFrame);
  setElementText("frame-counter", `${current4DFrame + 1} / ${max4DFrames}`);

  if (nv.volumes && nv.volumes.length > 0 && typeof nv.setFrame4D === "function") {
    nv.setFrame4D(nv.volumes[0].id, current4DFrame);
  }
  if (nv.meshes && nv.meshes.length > 0 && typeof nv.setMeshLayerProperty === "function") {
    nv.meshes.forEach((m, mIdx) => {
      (m.layers || []).forEach((ly, lIdx) => {
        if (ly.nFrame4D && ly.nFrame4D > 1) {
          try {
            nv.setMeshLayerProperty(m.id, lIdx, "frame4D", current4DFrame);
          } catch (_) {
            nv.setMeshLayerProperty(mIdx, lIdx, { frame4D: current4DFrame });
          }
        }
      });
    });
  }
}

function stepFrame4D(delta) {
  if (max4DFrames <= 1) return;
  const next = (current4DFrame + delta + max4DFrames) % max4DFrames;
  setFrame4DIndex(next);
}

function togglePlay4D() {
  const btn = document.getElementById("btn-play-4d");
  if (play4DTimer) {
    stopPlay4D();
    return;
  }
  if (btn) btn.textContent = "Pause";
  play4DTimer = setInterval(() => stepFrame4D(1), 250);
}

function stopPlay4D() {
  if (play4DTimer) {
    clearInterval(play4DTimer);
    play4DTimer = null;
  }
  const btn = document.getElementById("btn-play-4d");
  if (btn) btn.textContent = "Play";
}

// ---------------------------------------------------------------------------
// Scene Polling & Declarative Scene Sync
// ---------------------------------------------------------------------------
async function pollScene() {
  try {
    const res = await fetch("/api/scene");
    if (!res.ok) return;
    const scene = await res.json();
    if (!scene || !scene.scene_id) return;
    lastBackendSceneId = scene.scene_id;
    if (scene.scene_id === currentSceneId || scene.scene_id === suppressedBackendSceneId) {
      return;
    }
    suppressedBackendSceneId = null;
    currentSceneId = scene.scene_id;
    await applySceneSpec(scene);
  } catch (err) {
    console.warn("Scene poll failed:", err);
  }
}

async function applySceneSpec(scene) {
  setElementText("scene-title", scene.title || "nVIS Scene");
  loadedHeaders = [];
  const firstVolume = (scene.volumes || [])[0];
  referenceVolume = firstVolume ? { artifact_uri: firstVolume.artifact_uri, name: firstVolume.name } : null;

  const entries = [];
  const headerUris = [];

  (scene.volumes || []).forEach((v) => {
    const fName = v.name || v.artifact_uri.split("/").pop().split("\\").pop() || "volume.nii.gz";
    entries.push({
      url: makeFileApiUrl(v.artifact_uri, fName),
      name: fName,
      asset_kind: "volume",
      colormap: v.colormap || "gray",
      opacity: v.opacity !== undefined ? v.opacity : 1.0,
      cal_min: v.cal_min,
      cal_max: v.cal_max,
      frame_4d: v.frame_4d || 0
    });
    if (!/^https?:\/\//i.test(v.artifact_uri)) headerUris.push(v.artifact_uri);
  });

  (scene.meshes || []).forEach((m) => {
    const fName = m.name || m.artifact_uri.split("/").pop().split("\\").pop() || "surface.surf.gii";
    const mKind = classifyFileName(fName);
    const layers = (m.layers || []).map((ly) => {
      const lyName = ly.name || ly.artifact_uri.split("/").pop().split("\\").pop() || "overlay.dscalar.nii";
      if (!/^https?:\/\//i.test(ly.artifact_uri)) headerUris.push(ly.artifact_uri);
      return {
        url: makeFileApiUrl(ly.artifact_uri, lyName),
        name: lyName,
        colormap: ly.colormap || "warm",
        opacity: ly.opacity !== undefined ? ly.opacity : 1.0,
        cal_min: ly.cal_min,
        cal_max: ly.cal_max,
        frame_4d: ly.frame_4d || 0
      };
    });
    entries.push({
      url: makeFileApiUrl(m.artifact_uri, fName),
      name: fName,
      asset_kind: mKind,
      colormap: m.colormap || "gray",
      opacity: m.opacity !== undefined ? m.opacity : 1.0,
      layers
    });
    if (!/^https?:\/\//i.test(m.artifact_uri)) headerUris.push(m.artifact_uri);
  });

  (scene.tractography_uris || []).forEach((tUri) => {
    const fName = tUri.split("/").pop().split("\\").pop() || "tracts.tck";
    entries.push({
      url: makeFileApiUrl(tUri, fName),
      name: fName,
      asset_kind: "tractography",
      opacity: 1.0
    });
  });

  (scene.images || []).forEach((im) => {
    const fName = im.name || im.artifact_uri.split("/").pop().split("\\").pop() || "image.png";
    const isRemoteUrl = /^https?:\/\//i.test(im.artifact_uri);
    // Version local URLs by scene so a regenerated PNG is never shown from cache
    const version = isRemoteUrl ? "" : `&v=${encodeURIComponent(scene.scene_id)}`;
    entries.push({
      url: makeFileApiUrl(im.artifact_uri, fName) + version,
      name: fName,
      asset_kind: "image"
    });
    if (!isRemoteUrl) headerUris.push(im.artifact_uri);
  });

  if (entries.length > 0) {
    await loadEntriesIntoNiiVue(entries, "replace");
  }

  if (scene.slice_type) {
    setViewMode(scene.slice_type);
  }

  if (scene.crosshair_mni && Array.isArray(scene.crosshair_mni) && scene.crosshair_mni.length === 3) {
    const [cx, cy, cz] = scene.crosshair_mni;
    if (cx !== 0 || cy !== 0 || cz !== 0) {
      jumpToMNI(cx, cy, cz, false);
    }
  }

  fetchHeadersForUris(headerUris);
}

// ---------------------------------------------------------------------------
// FSL Atlas & Neurosynth Lookup + Reverse Region Search + Jump-to-MNI
// ---------------------------------------------------------------------------
async function loadAtlasCatalog() {
  try {
    const resp = await fetch("/api/fsl-atlas/list");
    if (!resp.ok) return;
    const data = await resp.json();
    const atlases = data.atlases || [];
    ["atlas-filter-select", "search-atlas-select"].forEach((id) => {
      const sel = document.getElementById(id);
      if (!sel) return;
      sel.innerHTML = `<option value="">All ${data.count || 20} Atlases</option>`;
      atlases.forEach((a) => {
        const opt = document.createElement("option");
        opt.value = a.atlas_key;
        opt.textContent = a.short_name || a.atlas_key;
        sel.appendChild(opt);
      });
    });
    const tbody = document.getElementById("atlas-catalog-body");
    if (tbody) {
      tbody.innerHTML = atlases.map((a) => `
        <tr>
          <td>${escapeHtml(a.full_name)}</td>
          <td>${escapeHtml(a.atlas_type)}</td>
          <td class="num-col">${escapeHtml(a.num_labels)}</td>
        </tr>`).join("");
    }
  } catch (_) {
    // Ignore when offline
  }
}

function jumpToMNI(x, y, z, triggerDecode = true) {
  latestCoords = [Math.round(x), Math.round(y), Math.round(z)];
  const ix = document.getElementById("input-mni-x");
  const iy = document.getElementById("input-mni-y");
  const iz = document.getElementById("input-mni-z");
  if (ix) ix.value = latestCoords[0];
  if (iy) iy.value = latestCoords[1];
  if (iz) iz.value = latestCoords[2];
  setElementText("coords-mni", `MNI: (${Number(x).toFixed(1)}, ${Number(y).toFixed(1)}, ${Number(z).toFixed(1)})`);

  if (nv) {
    if (typeof nv.setCrosshairLocation === "function") {
      nv.setCrosshairLocation([x, y, z]);
    } else if (typeof nv.mm2frac === "function" && nv.scene) {
      nv.scene.crosshairPos = nv.mm2frac([x, y, z]);
      if (typeof nv.drawScene === "function") nv.drawScene();
    }
  }

  if (triggerDecode) {
    switchRightTab("lookup");
    queryCurrentCoordinates();
  }
}

function jumpToInputMNI() {
  const x = parseFloat(document.getElementById("input-mni-x")?.value || "0");
  const y = parseFloat(document.getElementById("input-mni-y")?.value || "0");
  const z = parseFloat(document.getElementById("input-mni-z")?.value || "0");
  if (Number.isNaN(x) || Number.isNaN(y) || Number.isNaN(z)) return;
  jumpToMNI(x, y, z, true);
}

async function queryCurrentCoordinates() {
  const x = parseFloat(document.getElementById("input-mni-x")?.value ?? latestCoords[0]);
  const y = parseFloat(document.getElementById("input-mni-y")?.value ?? latestCoords[1]);
  const z = parseFloat(document.getElementById("input-mni-z")?.value ?? latestCoords[2]);
  const minProb = document.getElementById("min-prob-select")?.value || "5";
  const atlasKey = document.getElementById("atlas-filter-select")?.value || "";

  const loadingDiv = document.getElementById("lookup-loading");
  const errorDiv = document.getElementById("lookup-error");
  const badge = document.getElementById("lookup-source-badge");

  if (loadingDiv) loadingDiv.style.display = "block";
  if (errorDiv) errorDiv.style.display = "none";

  try {
    const useNeurosynth = document.getElementById("neurosynth-checkbox")?.checked !== false;
    const radius = document.getElementById("neurosynth-radius-select")?.value || "6";
    const top = document.getElementById("neurosynth-top-select")?.value || "10";
    let url = useNeurosynth
      ? `/api/neurosynth?x=${x}&y=${y}&z=${z}&radius=${radius}&top=${top}&min_prob=${encodeURIComponent(minProb)}`
      : `/api/fsl-atlas?x=${x}&y=${y}&z=${z}&min_prob=${encodeURIComponent(minProb)}`;
    if (atlasKey) url += `&atlas=${encodeURIComponent(atlasKey)}`;

    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const payload = await resp.json();
    const data = useNeurosynth
      ? payload
      : { x, y, z, source: "offline fsl", associations: [], fsl_anatomy: payload };
    latestLookupResult = data;

    if (loadingDiv) loadingDiv.style.display = "none";

    const fslHits = (data.fsl_anatomy && data.fsl_anatomy.hits) ? data.fsl_anatomy.hits : [];
    const nsAssocs = data.associations || [];

    renderFSLTable(fslHits);
    renderNeurosynthTable(nsAssocs);

    if (badge) {
      badge.textContent = data.source || "offline fsl";
      badge.classList.toggle("fallback", String(data.source || "").includes("fallback"));
    }

    if (fslHits.length > 0) {
      setElementText("hud-anatomy", `${fslHits[0].region_name} — ${fslHits[0].atlas_key}`);
    }
  } catch (err) {
    if (loadingDiv) loadingDiv.style.display = "none";
    if (errorDiv) {
      errorDiv.textContent = `Lookup error: ${err.message || err}`;
      errorDiv.style.display = "block";
    }
  }
}

function renderFSLTable(hits) {
  const tbody = document.getElementById("fsl-table-body");
  const btn = document.getElementById("tab-btn-fsl");
  if (btn) btn.textContent = `FSL Anatomy (${hits.length})`;
  if (!tbody) return;

  tbody.innerHTML = "";
  if (hits.length === 0) {
    tbody.innerHTML = `<tr><td colspan="3" class="empty-cell">No FSL atlas region found at this coordinate.</td></tr>`;
    return;
  }

  hits.forEach((hit) => {
    const tr = document.createElement("tr");
    const isProb = hit.atlas_type === "Probabilistic";
    const pct = isProb ? Math.min(100, Math.max(0, Math.round(hit.probability))) : 100;
    tr.innerHTML = `
      <td style="font-size:0.69rem;color:var(--nvis-muted);">${escapeHtml(hit.atlas_key)}</td>
      <td style="color:var(--nvis-fg);font-weight:600;">${escapeHtml(hit.region_name)}</td>
      <td class="num-col">
        ${isProb ? `
          <div class="prob-bar-wrap">
            <div class="prob-track"><div class="prob-fill" style="width:${pct}%;"></div></div>
            <span>${pct}%</span>
          </div>
        ` : `<span class="layer-badge badge-vol">Label</span>`}
      </td>
    `;
    tbody.appendChild(tr);
  });
}

function renderNeurosynthTable(assocs) {
  const tbody = document.getElementById("neurosynth-table-body");
  const btn = document.getElementById("tab-btn-neurosynth");
  if (btn) btn.textContent = `Neurosynth (${assocs.length})`;
  if (!tbody) return;

  tbody.innerHTML = "";
  if (assocs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">No significant Neurosynth terms found.</td></tr>`;
    return;
  }

  assocs.forEach((item, idx) => {
    const tr = document.createElement("tr");
    const zVal = typeof item.z_score === "number" ? item.z_score.toFixed(2) : item.z_score;
    const pVal = typeof item.posterior_prob === "number" ? item.posterior_prob.toFixed(2) : "0.00";
    const pct = Math.min(100, Math.max(0, Math.round(parseFloat(pVal) * 100)));
    tr.innerHTML = `
      <td style="color:var(--nvis-muted);">${idx + 1}</td>
      <td style="color:var(--nvis-fg);font-weight:600;">${escapeHtml(item.term)}</td>
      <td class="num-col" style="color:var(--nvis-primary);font-weight:700;">${zVal}</td>
      <td>
        <div class="prob-bar-wrap" style="justify-content:flex-start;">
          <div class="prob-track"><div class="prob-fill" style="width:${pct}%;"></div></div>
          <span class="num-col">${pVal}</span>
        </div>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

async function runRegionSearch() {
  const input = document.getElementById("region-search-input");
  const query = (input?.value || "").trim();
  const tbody = document.getElementById("region-search-body");
  const meta = document.getElementById("region-search-meta");
  if (!query || !tbody) return;

  if (meta) meta.textContent = `Searching for "${query}"...`;

  try {
    const atlasKey = document.getElementById("search-atlas-select")?.value || "";
    let url = `/api/fsl-atlas/search?q=${encodeURIComponent(query)}`;
    if (atlasKey) url += `&atlas=${encodeURIComponent(atlasKey)}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    const results = data.results || [];
    latestSearchResults = results;
    if (meta) meta.textContent = `Found ${results.length} matching structures. Click any row to jump.`;

    tbody.innerHTML = "";
    if (results.length === 0) {
      tbody.innerHTML = `<tr><td colspan="3" class="empty-cell">No structures matching "${escapeHtml(query)}".</td></tr>`;
      return;
    }

    results.slice(0, 120).forEach((item) => {
      const tr = document.createElement("tr");
      tr.className = "clickable-row";
      const [cx, cy, cz] = item.cog_mni || [0, 0, 0];
      tr.innerHTML = `
        <td style="color:var(--nvis-fg);font-weight:600;">${escapeHtml(item.region_name)}</td>
        <td style="font-size:0.69rem;color:var(--nvis-muted);">${escapeHtml(item.atlas_key)}</td>
        <td class="num-col" style="color:var(--nvis-primary);">${cx.toFixed(0)}, ${cy.toFixed(0)}, ${cz.toFixed(0)}</td>
      `;
      tr.onclick = () => jumpToMNI(cx, cy, cz, true);
      tbody.appendChild(tr);
    });
  } catch (err) {
    if (meta) meta.textContent = `Search failed: ${err.message || err}`;
  }
}

function copyCurrentMNI() {
  const txt = `MNI [${latestCoords.join(", ")}]`;
  if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {});
}

function copyWithFeedback(btn, text) {
  if (!navigator.clipboard) return;
  navigator.clipboard.writeText(text).then(() => {
    const label = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = label; }, 1400);
  }).catch(() => showToast("Could not copy to the clipboard"));
}

function copyLookupMarkdown(btn) {
  if (!latestLookupResult) return;
  const r = latestLookupResult;
  const lines = [
    `### nVIS Location Query — MNI [${r.x}, ${r.y}, ${r.z}]`,
    "",
    "| Atlas | Region / Tract | Probability |",
    "| :--- | :--- | :---: |"
  ];
  const fslHits = (r.fsl_anatomy && r.fsl_anatomy.hits) ? r.fsl_anatomy.hits : [];
  fslHits.forEach((h) => {
    const p = h.atlas_type === "Probabilistic" ? `${Math.round(h.probability)}%` : "Discrete";
    lines.push(`| ${h.atlas_name} | ${h.region_name} | ${p} |`);
  });
  if ((r.associations || []).length > 0) {
    lines.push("", `Neurosynth (${r.source})`, "", "| Term | Z | P(T\\|A) |", "| :--- | :---: | :---: |");
    r.associations.forEach((a) => lines.push(`| ${a.term} | ${a.z_score} | ${a.posterior_prob} |`));
  }
  copyWithFeedback(btn, lines.join("\n"));
}

function copyLookupJSON(btn) {
  if (latestLookupResult) copyWithFeedback(btn, JSON.stringify(latestLookupResult, null, 2));
}

function copySearchMarkdown(btn) {
  if (latestSearchResults.length === 0) return;
  const rows = latestSearchResults.map((r) =>
    `| ${r.region_name} | ${r.atlas_name} | ${r.cog_mni.map((v) => v.toFixed(1)).join(", ")} |`
  );
  copyWithFeedback(btn, ["| Region / Tract | Atlas | MNI CoG (x, y, z) |", "| :--- | :--- | :---: |", ...rows].join("\n"));
}

function copySearchJSON(btn) {
  if (latestSearchResults.length > 0) copyWithFeedback(btn, JSON.stringify(latestSearchResults, null, 2));
}

function copyHeadersJSON(btn) {
  if (loadedHeaders.length > 0) copyWithFeedback(btn, JSON.stringify(loadedHeaders, null, 2));
}

// ---------------------------------------------------------------------------
// AI Assistant (MCP) Connection
// ---------------------------------------------------------------------------
function renderAssistantPane() {
  const url = `${window.location.origin}/mcp`;
  setElementText("mcp-url", url);
  setElementText("mcp-command", `claude mcp add --transport http nvis ${url}`);
}

function copyElementText(btn, elementId) {
  const el = document.getElementById(elementId);
  if (el) copyWithFeedback(btn, el.innerText);
}

// ---------------------------------------------------------------------------
// Header Inspector
// ---------------------------------------------------------------------------
async function fetchHeadersForUris(uris) {
  const unique = [...new Set(uris.filter(Boolean))];
  if (unique.length === 0) return;
  const fetched = [];
  for (const uri of unique) {
    try {
      const resp = await fetch(`/api/header?uri=${encodeURIComponent(uri)}`);
      if (resp.ok) fetched.push(await resp.json());
    } catch (_) {
      // Ignore header fetch errors
    }
  }
  if (fetched.length > 0) {
    loadedHeaders = fetched;
    renderHeaderInspector();
  }
}

function renderHeaderInspector() {
  const container = document.getElementById("header-inspector-content");
  if (!container) return;
  if (!loadedHeaders || loadedHeaders.length === 0) {
    container.innerHTML = `<div class="empty-panel-hint">Open a local or remote file to inspect its NIfTI-1/2, CIFTI-2, or GIfTI header metadata.</div>`;
    return;
  }

  container.innerHTML = "";
  loadedHeaders.forEach((h) => {
    const card = document.createElement("div");
    card.className = "header-card";
    const rows = h.asset_kind === "image" ? [
      ["Format", h.file_format],
      ["Pixels", (h.shape && h.shape.length) ? h.shape.join(" × ") : "--"],
      ["Colour", h.datatype || "--"]
    ] : [
      ["Format", h.file_format],
      ["Asset Kind", h.asset_kind],
      ["Dimensions", (h.shape && h.shape.length) ? h.shape.join(" × ") : "--"],
      ["Voxel (mm)", (h.voxel_sizes_mm && h.voxel_sizes_mm.length) ? h.voxel_sizes_mm.join(" × ") : "--"],
      ["Datatype", h.datatype || "--"],
      ["Orientation", h.orientation || "--"],
      ["TR (sec)", h.tr_seconds !== null && h.tr_seconds !== undefined ? String(h.tr_seconds) : "--"],
      ["Hemisphere", h.hemisphere || "--"]
    ];
    if (h.cifti_subtype) rows.push(["CIFTI Type", h.cifti_subtype]);
    if (h.vertex_count) rows.push(["Vertices", String(h.vertex_count)]);
    if (h.triangle_count) rows.push(["Triangles", String(h.triangle_count)]);
    if (h.brain_structures && h.brain_structures.length) {
      rows.push(["Structures", h.brain_structures.slice(0, 6).join(", ")]);
    }
    if (h.map_names && h.map_names.length) {
      rows.push(["Maps", h.map_names.slice(0, 6).join(", ")]);
    }

    const kvHtml = rows.map(([k, v]) =>
      `<div class="kv-key">${escapeHtml(k)}</div><div class="kv-val">${escapeHtml(v)}</div>`
    ).join("");

    card.innerHTML = `<h3>${escapeHtml(h.filename)}</h3><div class="kv-grid">${kvHtml}</div>`;
    container.appendChild(card);
  });
}

// ---------------------------------------------------------------------------
// Local & Remote SSH File Explorer + Drag-and-Drop
// ---------------------------------------------------------------------------
async function loadAvailableHosts() {
  try {
    const res = await fetch("/api/hosts");
    if (!res.ok) return;
    const data = await res.json();
    if (Array.isArray(data.hosts) && data.hosts.length > 0) {
      availableHosts = data.hosts;
    }
    if (data.default_host && availableHosts.includes(data.default_host)) {
      currentHost = data.default_host;
    }
    renderHostSelectOptions();
    updateHostUI();
  } catch (_) {}
}

function renderHostSelectOptions() {
  [document.getElementById("host-select"), document.getElementById("modal-host-select")].forEach((sel) => {
    if (!sel) return;
    sel.innerHTML = "";
    availableHosts.forEach((h) => {
      const opt = document.createElement("option");
      opt.value = h;
      opt.textContent = h === "localhost" ? "localhost" : `${h} (SSH)`;
      if (h === currentHost) opt.selected = true;
      sel.appendChild(opt);
    });
    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = "+ Custom SSH Host...";
    sel.appendChild(customOpt);
  });
}

function onHostSelectChange(val) {
  if (val === "__custom__") {
    const customHost = prompt("Enter SSH host alias or user@hostname (e.g. hpc-cluster):");
    if (customHost && customHost.trim()) {
      const clean = customHost.trim();
      if (!availableHosts.includes(clean)) availableHosts.push(clean);
      currentHost = clean;
    }
  } else {
    currentHost = val || "localhost";
  }
  renderHostSelectOptions();
  updateHostUI();

  const modal = document.getElementById("file-explorer-modal");
  if (modal && modal.style.display !== "none") {
    loadDirectoryListing(hostPaths[currentHost] || null);
  }
}

function updateHostUI() {
  setElementText("hud-host", currentHost);
  const heading = document.getElementById("modal-explorer-heading");
  const subtitle = document.getElementById("modal-explorer-subtitle");
  const sysBtn = document.getElementById("btn-system-dialog");
  const modeLabel = {
    overlay: "Add Overlay / Surface / CIFTI",
    compare: `Compare with ${referenceVolume?.name}`
  }[explorerOpenMode] || "Open File";
  const isCompare = explorerOpenMode === "compare";
  const openBtn = document.getElementById("btn-confirm-open");
  const overlayBtn = document.getElementById("btn-confirm-overlay");
  if (openBtn) openBtn.textContent = isCompare ? "Compare" : "Open";
  if (overlayBtn) overlayBtn.style.display = isCompare ? "none" : "";

  if (currentHost === "localhost") {
    if (heading) heading.innerText = `${modeLabel} — localhost`;
    if (subtitle) subtitle.innerText = "Browse NIfTI volumes, CIFTI overlays, GIfTI surfaces, and tractography";
    if (sysBtn) sysBtn.style.display = "inline-flex";
  } else {
    if (heading) heading.innerText = `${modeLabel} — ${currentHost} (SSH)`;
    if (subtitle) subtitle.innerText = `Zero-daemon remote browsing over multiplexed SSH on ${currentHost}`;
    if (sysBtn) sysBtn.style.display = "none";
  }
}

function openFileExplorerModal(mode = "replace") {
  explorerOpenMode = mode;
  const modal = document.getElementById("file-explorer-modal");
  if (!modal) return;
  clearExplorerError();
  updateHostUI();
  modal.style.display = "flex";
  loadDirectoryListing(hostPaths[currentHost] || null);
}

function closeFileExplorerModal() {
  const modal = document.getElementById("file-explorer-modal");
  if (modal) modal.style.display = "none";
  clearExplorerError();
  selectedFsEntry = null;
  updateSelectedState();
}

function onModalBackdropClick(event) {
  if (event.target.id === "file-explorer-modal") closeFileExplorerModal();
}

function showExplorerError(message, showLocalhostSwitch = false) {
  const banner = document.getElementById("fs-error-banner");
  if (!banner) return;
  banner.innerHTML = "";
  const span = document.createElement("span");
  span.textContent = message;
  banner.appendChild(span);
  if (showLocalhostSwitch && currentHost !== "localhost") {
    const btn = document.createElement("button");
    btn.className = "secondary-btn";
    btn.textContent = "Switch to localhost";
    btn.onclick = () => onHostSelectChange("localhost");
    banner.appendChild(btn);
  }
  banner.style.display = "flex";
}

function clearExplorerError() {
  const banner = document.getElementById("fs-error-banner");
  if (banner) {
    banner.style.display = "none";
    banner.innerHTML = "";
  }
}

async function loadDirectoryListing(dirPath) {
  const tbody = document.getElementById("fs-entries-body");
  const emptyMsg = document.getElementById("fs-empty-msg");
  clearExplorerError();
  if (tbody) {
    tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">Loading directory on <strong>${escapeHtml(currentHost)}</strong>...</td></tr>`;
  }
  if (emptyMsg) emptyMsg.style.display = "none";

  try {
    let url = `/api/fs/list?host=${encodeURIComponent(currentHost)}`;
    if (dirPath) url += `&path=${encodeURIComponent(dirPath)}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    currentFsPath = data.current_path || "";
    parentFsPath = data.parent_path || null;
    homeFsPath = data.home_path || "";
    workspaceFsPath = data.workspace_path || "";
    rawFsEntries = data.entries || [];

    if (currentFsPath) hostPaths[currentHost] = currentFsPath;
    const pathInput = document.getElementById("fs-current-path-input");
    if (pathInput) pathInput.value = currentFsPath;
    const btnUp = document.getElementById("btn-nav-up");
    if (btnUp) btnUp.disabled = !parentFsPath;

    selectedFsEntry = null;
    updateSelectedState();

    if (data.error) {
      if (tbody) tbody.innerHTML = "";
      showExplorerError(data.error, currentHost !== "localhost");
      return;
    }
    renderFsEntries();
  } catch (err) {
    if (tbody) tbody.innerHTML = "";
    showExplorerError(`Error loading directory: ${err.message || err}`, currentHost !== "localhost");
  }
}

function renderFsEntries() {
  const tbody = document.getElementById("fs-entries-body");
  const emptyMsg = document.getElementById("fs-empty-msg");
  if (!tbody) return;

  const filterText = (document.getElementById("fs-filter-input")?.value || "").toLowerCase().trim();
  const kindFilter = document.getElementById("fs-kind-filter")?.value || "neuro";

  const filtered = rawFsEntries.filter((entry) => {
    if (!entry.is_dir) {
      const kind = entry.asset_kind || classifyFileName(entry.name);
      if (kindFilter === "neuro" && !entry.is_volume) return false;
      if (kindFilter !== "neuro" && kindFilter !== "all" && kind !== kindFilter) return false;
    }
    if (filterText) return entry.name.toLowerCase().includes(filterText);
    return true;
  });

  tbody.innerHTML = "";
  if (filtered.length === 0) {
    if (emptyMsg) emptyMsg.style.display = "block";
    return;
  }
  if (emptyMsg) emptyMsg.style.display = "none";

  filtered.forEach((entry) => {
    const tr = document.createElement("tr");
    tr.className = "fs-row";
    if (selectedFsEntry && selectedFsEntry.path === entry.path) tr.classList.add("selected");

    const kind = entry.is_dir ? "directory" : (entry.asset_kind || classifyFileName(entry.name));
    const badgeMap = {
      directory: `<span class="layer-badge badge-dir">DIR</span>`,
      volume: `<span class="layer-badge badge-vol">NIFTI</span>`,
      cifti: `<span class="layer-badge badge-cifti">CIFTI</span>`,
      surface: `<span class="layer-badge badge-surf">SURF</span>`,
      tractography: `<span class="layer-badge badge-tract">TRACT</span>`,
      image: `<span class="layer-badge badge-image">PNG</span>`,
      other: ""
    };

    tr.innerHTML = `
      <td>${escapeHtml(entry.name)}</td>
      <td>${badgeMap[kind] || "File"}</td>
      <td>${escapeHtml(entry.size_formatted || "--")}</td>
      <td>${escapeHtml(entry.modified || "--")}</td>
    `;
    tr.onclick = () => {
      if (entry.is_dir) {
        loadDirectoryListing(entry.path);
      } else {
        selectedFsEntry = entry;
        document.querySelectorAll(".fs-row").forEach((r) => r.classList.remove("selected"));
        tr.classList.add("selected");
        updateSelectedState();
      }
    };
    tr.ondblclick = async () => {
      if (entry.is_dir) {
        loadDirectoryListing(entry.path);
      } else {
        await openVolumePath(entry.path, currentHost, explorerOpenMode);
      }
    };
    tbody.appendChild(tr);
  });
}

function updateSelectedState() {
  const label = document.getElementById("selected-file-label");
  const btnOpen = document.getElementById("btn-confirm-open");
  const btnOverlay = document.getElementById("btn-confirm-overlay");
  const hasFile = Boolean(selectedFsEntry && !selectedFsEntry.is_dir);
  if (hasFile) {
    const sz = selectedFsEntry.size_formatted ? ` (${selectedFsEntry.size_formatted})` : "";
    if (label) label.innerHTML = `Selected: <strong>${escapeHtml(selectedFsEntry.name)}</strong>${escapeHtml(sz)}`;
  } else {
    if (label) label.innerHTML = `Selected: <em>None</em>`;
  }
  if (btnOpen) btnOpen.disabled = !hasFile;
  if (btnOverlay) btnOverlay.disabled = !hasFile;
}

async function confirmOpenSelectedFile(modeOverride) {
  if (!selectedFsEntry || !selectedFsEntry.path) return;
  await openVolumePath(selectedFsEntry.path, currentHost, explorerOpenMode === "compare" ? "compare" : (modeOverride || explorerOpenMode));
}

async function openVolumePath(filePath, hostOverride = null, mode = "replace") {
  const targetHost = hostOverride || currentHost || "localhost";
  clearExplorerError();
  try {
    const res = await fetch("/api/fs/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: filePath, host: targetHost, mode, reference: referenceVolume })
    });
    if (!res.ok) throw new Error(res.statusText || `HTTP ${res.status}`);
    const data = await res.json();
    if (data.status === "ok") {
      await applyOpenedResponse(data);
      closeFileExplorerModal();
    } else {
      showExplorerError(data.message || "Failed to open file");
    }
  } catch (err) {
    showExplorerError(`Could not open file: ${err.message || err}`);
  }
}

async function openSystemFileDialog() {
  const btn = document.getElementById("btn-system-dialog");
  if (btn) btn.disabled = true;
  clearExplorerError();
  try {
    const tauriOpen = window.__TAURI__?.dialog?.open;
    if (typeof tauriOpen === "function") {
      const selected = await tauriOpen({
        directory: false,
        multiple: false,
        title: "Select File (NIfTI, CIFTI, GIfTI, Tractography, PNG)",
        filters: [{
          name: "Neuroimaging Files",
          extensions: [
            "nii", "gz", "zst", "gii", "mz3", "mgh", "mgz",
            "dcm", "ima", "nrrd", "nhdr", "img", "hdr",
            "vtk", "vtp", "stl", "obj", "ply", "tck", "trk", "trx", "png"
          ]
        }]
      });
      if (selected && typeof selected === "string") {
        await openVolumePath(selected, "localhost", explorerOpenMode);
        return;
      }
      if (selected === null) return;
    }

    const res = await fetch("/api/open-dialog", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: explorerOpenMode, reference: referenceVolume })
    });
    if (!res.ok) throw new Error(res.statusText || `HTTP ${res.status}`);
    const data = await res.json();
    if (data.status === "ok") {
      await applyOpenedResponse(data);
      closeFileExplorerModal();
    } else if (data.status === "unsupported") {
      showExplorerError(data.message || "Native OS dialog unavailable. Use Local Upload.");
    }
  } catch (err) {
    showExplorerError(`System dialog failed: ${err.message || err}`);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function applyOpenedResponse(data) {
  if (data.header) {
    if (data.mode === "overlay") {
      loadedHeaders = [...loadedHeaders, data.header];
    } else {
      loadedHeaders = [data.header];
    }
    renderHeaderInspector();
  }
  if (data.scene && data.scene.scene_id) {
    lastBackendSceneId = data.scene.scene_id;
    suppressedBackendSceneId = null;
    currentSceneId = data.scene.scene_id;
    await applySceneSpec(data.scene);
    if (data.asset_kind === "image") showImage(loadedImages.length - 1);
    else hideImageViewer();
    if (data.asset_kind === "cifti" && data.companion_surfaces && data.companion_surfaces.length > 0) {
      const surfNames = data.companion_surfaces.map((s) => s.split("/").pop()).join(", ");
      showCiftiBanner(`Auto-paired CIFTI/overlay with local surface(s): ${surfNames}`);
    }
  }
}

function triggerBrowserFilePicker() {
  const input = document.getElementById("browser-file-picker");
  if (input) input.click();
}

async function handleBrowserFileSelected(event) {
  const files = Array.from(event.target.files || []);
  event.target.value = "";
  if (files.length === 0) return;
  await handleLocalFiles(files, explorerOpenMode);
  closeFileExplorerModal();
}

async function handleLocalFiles(files, mode = "replace") {
  if (!nv || !files || files.length === 0) return;
  const isCompare = mode === "compare";
  if (isCompare) mode = "overlay";
  if (mode === "replace") referenceVolume = null;
  const createdUrls = [];
  try {
    const entries = files.map((file, idx) => {
      const blobUrl = URL.createObjectURL(file);
      const kind = classifyFileName(file.name);
      // Image URLs stay live for the viewer; setImages revokes them when replaced
      if (kind !== "image") createdUrls.push(blobUrl);
      return {
        url: blobUrl,
        name: file.name,
        asset_kind: kind,
        colormap: isCompare ? "red" : (mode === "overlay" || idx > 0 || kind === "cifti") ? "warm" : "gray",
        opacity: isCompare ? 0.5 : (mode === "overlay" && kind === "volume") ? 0.65 : 1.0
      };
    });

    // If user dropped both a surface and a CIFTI together, pair them cleanly!
    const surfs = entries.filter((e) => e.asset_kind === "surface");
    const ciftis = entries.filter((e) => e.asset_kind === "cifti");
    const others = entries.filter((e) => e.asset_kind !== "surface" && e.asset_kind !== "cifti");

    const finalEntries = [...others];
    if (surfs.length > 0) {
      surfs.forEach((s) => {
        finalEntries.push({ ...s, layers: ciftis });
      });
    } else {
      finalEntries.push(...ciftis);
    }

    setElementText("scene-title", `Loading ${files.map((f) => f.name).join(" + ")}...`);
    await loadEntriesIntoNiiVue(finalEntries, mode);
    suppressedBackendSceneId = lastBackendSceneId;
    currentSceneId = "local_" + Date.now();
    setElementText("scene-title", `nVIS: ${files.map((f) => f.name).join(" + ")}`);
    setElementText("hud-host", "local-upload");
  } catch (err) {
    const msg = `Failed to load local file: ${err.message || err}`;
    setElementText("scene-title", msg);
    showExplorerError(msg);
  } finally {
    setTimeout(() => createdUrls.forEach((u) => URL.revokeObjectURL(u)), 5000);
  }
}

function setupDragAndDrop() {
  const dropTargets = [document.getElementById("canvas-container"), document.body].filter(Boolean);
  dropTargets.forEach((target) => {
    target.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
      const c = document.getElementById("canvas-container");
      if (c) c.classList.add("drag-hover");
    });
    target.addEventListener("dragleave", () => {
      const c = document.getElementById("canvas-container");
      if (c) c.classList.remove("drag-hover");
    });
    target.addEventListener("drop", async (e) => {
      e.preventDefault();
      e.stopPropagation();
      const c = document.getElementById("canvas-container");
      if (c) c.classList.remove("drag-hover");
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        closeFileExplorerModal();
        const dropMode = e.shiftKey ? "overlay" : "replace";
        await handleLocalFiles(Array.from(e.dataTransfer.files), dropMode);
      }
    });
  });
}

function navigateUp() {
  if (parentFsPath) loadDirectoryListing(parentFsPath);
}

function navigateDir(target) {
  if (target === "home" && homeFsPath) loadDirectoryListing(homeFsPath);
  else if (target === "workspace" && workspaceFsPath) loadDirectoryListing(workspaceFsPath);
}

function navigateToCustomPath(pathStr) {
  if (pathStr && pathStr.trim()) loadDirectoryListing(pathStr.trim());
}

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    const modal = document.getElementById("file-explorer-modal");
    if (modal && modal.style.display !== "none") closeFileExplorerModal();
  }
  handleImageViewerKey(e);
});

window.addEventListener("DOMContentLoaded", initNiiVue);
