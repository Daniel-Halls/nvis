"""Integration tests for nVIS HTTP server, REST APIs, and frontend SPA JS."""

import json
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from nvis.headless_qa import PurePNGWriter
from nvis.server import NVisServer
from tests.test_schemas_and_inspector import (
    create_synthetic_cifti2_bytes,
    create_synthetic_nifti1_bytes,
)


def test_nvis_server_endpoints_nifti_cifti_and_lookup(tmp_path: Path) -> None:
    """Verify end-to-end HTTP endpoints for SPA, files, CIFTI, headers, and lookup.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts static SPA, range streaming, CIFTI auto-pairing, header
            inspection, FSL atlas query, region search, and 403 security guard.
    """
    nii_file: Path = tmp_path / "sub-01_T1w.nii"
    nii_file.write_bytes(create_synthetic_nifti1_bytes(12, 12, 12))

    surf_file: Path = tmp_path / "sub-01.L.midthickness.surf.gii"
    surf_file.write_text("<GIFTI></GIFTI>", encoding="utf-8")

    cifti_file: Path = tmp_path / "sub-01.L.myelin.dscalar.nii"
    cifti_file.write_bytes(create_synthetic_cifti2_bytes())

    server: NVisServer = NVisServer(
        host="127.0.0.1", port=0, workspace_dir=tmp_path
    )
    base_url: str = server.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        # 1. Static SPA HTML, CSS, JS
        for static_path in ("/", "/css/nvis.css", "/js/app.js"):
            with opener.open(f"{base_url}{static_path}") as resp:
                assert resp.status == 200
                assert len(resp.read()) > 100

        # 2. Open NIfTI volume
        req_open = urllib.request.Request(
            f"{base_url}/api/fs/open",
            data=json.dumps({"path": str(nii_file), "host": "localhost"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req_open) as resp:
            open_data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert open_data["status"] == "ok"
            assert open_data["asset_kind"] == "volume"
            assert open_data["header"]["shape"] == [12, 12, 12]

        # 3. Open CIFTI file -> automatically discovers local L surface
        req_cifti = urllib.request.Request(
            f"{base_url}/api/fs/open",
            data=json.dumps({"path": str(cifti_file), "host": "localhost"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req_cifti) as resp:
            cifti_data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert cifti_data["asset_kind"] == "cifti"
            assert str(surf_file.resolve()) in cifti_data["companion_surfaces"]
            assert len(cifti_data["scene"]["meshes"]) == 1
            assert (
                cifti_data["scene"]["meshes"][0]["layers"][0]["artifact_uri"]
                == str(cifti_file.resolve())
            )

        # 4. Header inspection endpoint
        hdr_url: str = (
            f"{base_url}/api/header?uri={urllib.parse.quote(str(cifti_file))}"
        )
        with opener.open(hdr_url) as resp:
            hdr_data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert hdr_data["file_format"] == "CIFTI-2"
            assert hdr_data["map_names"] == ["MyelinMap", "SulcDepth"]

        # 5. Byte-range streaming (206 Partial Content) + HEAD
        stream_url: str = (
            f"{base_url}/api/file/{nii_file.name}?uri="
            f"{urllib.parse.quote(str(nii_file))}"
        )
        req_rng = urllib.request.Request(
            stream_url, headers={"Range": "bytes=0-3"}
        )
        with opener.open(req_rng) as resp:
            assert resp.status == 206
            assert len(resp.read()) == 4

        # 6. Sensitive credential directory guard (403)
        ssh_key: Path = Path.home() / ".ssh" / "id_rsa"
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(
                f"{base_url}/api/file/id_rsa?uri={urllib.parse.quote(str(ssh_key))}"
            )
        assert exc_info.value.code == 403

        # 7. Offline FSL Atlas lookup + Reverse Region Search + Atlas List
        with opener.open(f"{base_url}/api/fsl-atlas?x=-24&y=-2&z=-20") as resp:
            fsl_data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert fsl_data["x"] == -24.0
            assert "hits" in fsl_data

        with opener.open(
            f"{base_url}/api/fsl-atlas/search?q=Amygdala"
        ) as resp:
            search_data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert search_data["query"] == "Amygdala"
            assert search_data["count"] > 0

        with opener.open(f"{base_url}/api/fsl-atlas/list") as resp:
            list_data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert list_data["count"] == 20

        # 8. Selection roundtrip
        req_sel = urllib.request.Request(
            f"{base_url}/api/scene/selection",
            data=json.dumps({"mni": [-24.0, -2.0, -20.0]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req_sel) as resp:
            assert resp.status == 200
        with opener.open(f"{base_url}/api/scene/selection") as resp:
            sel_data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert sel_data["mni"] == [-24.0, -2.0, -20.0]

        # 9. Themes endpoint
        with opener.open(f"{base_url}/api/themes") as resp:
            themes_data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert len(themes_data["themes"]) >= 4
    finally:
        server.stop()


def test_open_png_locally_and_over_ssh(tmp_path: Path) -> None:
    """Verify PNGs open through the API from localhost and an SSH host.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts scene images, PNG header, MIME type, and overlay stacking.
    """
    nii_file: Path = tmp_path / "sub-01_T1w.nii"
    nii_file.write_bytes(create_synthetic_nifti1_bytes(4, 4, 4))
    png_file: Path = tmp_path / "sub-01_qc.png"
    PurePNGWriter().write_rgb_png(6, 4, bytes(6 * 4 * 3), png_file)

    server: NVisServer = NVisServer(
        host="127.0.0.1", port=0, workspace_dir=tmp_path
    )
    base_url: str = server.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def open_file(path: Path, host: str, mode: str) -> dict[str, Any]:
        """Open a file through the API and return the decoded response.

        Parameters
        ------------
        path: Path
            File path to open.
        host: str
            Source host.
        mode: str
            'replace' or 'overlay'.

        Returns
        --------
            dict[str, Any]: dictionary object
                Open response payload.
        """
        req = urllib.request.Request(
            f"{base_url}/api/fs/open",
            data=json.dumps(
                {"path": str(path), "host": host, "mode": mode}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req) as resp:
            payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        return payload

    try:
        open_file(nii_file, "localhost", "replace")
        local = open_file(png_file, "localhost", "overlay")
        assert local["asset_kind"] == "image"
        assert local["header"]["file_format"] == "PNG"
        assert local["header"]["shape"] == [6, 4]
        assert local["header"]["datatype"] == "8-bit RGB"
        assert len(local["scene"]["volumes"]) == 1
        assert [im["name"] for im in local["scene"]["images"]] == [png_file.name]

        with (
            patch(
                "nvis.file_explorer.SSHControlMasterPool.build_ssh_args",
                return_value=["sh", "-c"],
            ),
            patch(
                "nvis.file_explorer.tempfile.gettempdir",
                return_value=str(tmp_path / "staging"),
            ),
        ):
            remote = open_file(png_file, "hpc-node", "replace")
        assert remote["asset_kind"] == "image"
        assert remote["scene"]["volumes"] == []
        remote_image = remote["scene"]["images"][0]
        assert remote_image["name"] == png_file.name
        assert remote_image["artifact_uri"] != str(png_file)

        uri: str = urllib.parse.quote(remote_image["artifact_uri"])
        with opener.open(f"{base_url}/api/file/qc.png?uri={uri}&v=1") as resp:
            assert resp.headers["Content-Type"] == "image/png"
            assert resp.read() == png_file.read_bytes()
    finally:
        server.stop()


def test_frontend_js_view_modes_cifti_and_jump_in_node() -> None:
    """Verify frontend app.js view modes, CIFTI pairing, and jumpToMNI in Node.

    Parameters
    ------------
    None

    Returns
    --------
        None: NoneType object
            Executes app.js in Node VM with NiiVue mock and asserts behavior.
    """
    static_dir: Path = (
        Path(__file__).resolve().parent.parent / "src" / "nvis" / "static"
    )
    app_js: Path = static_dir / "js" / "app.js"
    index_html: Path = static_dir / "index.html"

    node_script: str = """
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const html = fs.readFileSync(process.argv[1], "utf8");
const jsCode = fs.readFileSync(process.argv[2], "utf8");

function makeElement(id) {
  const classes = new Set();
  return {
    id,
    innerText: "",
    textContent: "",
    innerHTML: "",
    value: "",
    checked: false,
    disabled: false,
    style: {},
    children: [],
    appendChild(c) { this.children.push(c); },
    addEventListener() {},
    classList: {
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      toggle(c, force) {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) classes.add(c);
        else classes.delete(c);
        return classes.has(c);
      },
      contains(c) { return classes.has(c); }
    }
  };
}

const elements = {};
for (const m of html.matchAll(/id=["']([^"']+)["']/g)) {
  elements[m[1]] = makeElement(m[1]);
}

const calls = { slice: [], volumes: [], meshes: [], crosshair: [], mosaic: [] };
const mockNv = {
  sliceTypeAxial: 0,
  sliceTypeCoronal: 1,
  sliceTypeSagittal: 2,
  sliceTypeMultiplanar: 3,
  sliceTypeRender: 4,
  volumes: [],
  meshes: [],
  opts: {},
  async attachTo() {},
  setSliceType(v) { calls.slice.push(v); },
  setSliceMosaicString(s) { calls.mosaic.push(s); },
  setCrosshairLocation(mni) { calls.crosshair.push(mni); },
  async loadVolumes(vols) { calls.volumes.push(vols); this.volumes = vols; },
  async loadMeshes(meshes) { calls.meshes.push(meshes); this.meshes = meshes; },
  drawScene() {}
};

const context = {
  console,
  URL,
  window: {
    location: { origin: "http://127.0.0.1:8421" },
    addEventListener() {}
  },
  document: {
    body: makeElement("body"),
    documentElement: { style: { setProperty() {} } },
    getElementById(id) { return elements[id] || null; },
    createElement(tag) { return makeElement(tag); },
    querySelectorAll() { return []; }
  },
  niivue: {
    SLICE_TYPE: { AXIAL: 0, CORONAL: 1, SAGITTAL: 2, MULTIPLANAR: 3, RENDER: 4 },
    Niivue: function() { return mockNv; }
  },
  fetch: async (url) => {
    const s = String(url);
    if (s.includes("/api/hosts")) {
      return {
        ok: true,
        json: async () => ({ hosts: ["localhost"], default_host: "localhost" })
      };
    }
    if (s.includes("/api/fsl-atlas/list")) {
      return { ok: true, json: async () => ({ count: 20, atlases: [] }) };
    }
    if (s.includes("/api/themes")) {
      return { ok: true, json: async () => ({ themes: [] }) };
    }
    if (s.includes("/api/neurosynth")) {
      return {
        ok: true,
        json: async () => ({
          x: -24, y: -2, z: -20, source: "cached",
          associations: [], fsl_anatomy: { hits: [] }
        })
      };
    }
    return { ok: true, json: async () => ({}) };
  },
  setInterval() { return 1; },
  clearInterval() {},
  setTimeout,
  clearTimeout
};

async function main() {
  vm.runInNewContext(jsCode, context);
  await context.initNiiVue();

  // Verify classification for NIfTI, CIFTI, GIfTI, and Tractography
  assert.strictEqual(context.classifyFileName("sub-01_T1w.nii.gz"), "volume");
  assert.strictEqual(context.classifyFileName("sub-01.dscalar.nii"), "cifti");
  assert.strictEqual(context.classifyFileName("sub-01.dtseries.nii"), "cifti");
  assert.strictEqual(context.classifyFileName("sub-01.L.surf.gii"), "surface");
  assert.strictEqual(context.classifyFileName("fibers.tck"), "tractography");
  assert.strictEqual(context.classifyFileName("sub-01_QC.png"), "image");

  // Verify all 6 view modes including Mosaic
  context.setViewMode("axial");
  assert.strictEqual(calls.slice.pop(), 0);
  context.setViewMode("coronal");
  assert.strictEqual(calls.slice.pop(), 1);
  context.setViewMode("sagittal");
  assert.strictEqual(calls.slice.pop(), 2);
  context.setViewMode("render3d");
  assert.strictEqual(calls.slice.pop(), 4);
  context.setViewMode("mosaic");
  assert(calls.mosaic[calls.mosaic.length - 1].includes("A "));

  // Verify standalone CIFTI auto-pairs onto template surface mesh
  await context.loadEntriesIntoNiiVue([{
    url: "/api/file/test.dscalar.nii?uri=/tmp/test.dscalar.nii",
    name: "test.dscalar.nii",
    asset_kind: "cifti"
  }], "replace");
  assert.strictEqual(calls.meshes.length, 1);
  assert.strictEqual(calls.meshes[0][0].layers.length, 1);
  assert.strictEqual(calls.meshes[0][0].layers[0].name, "test.dscalar.nii");

  // Verify an image-only scene clears the canvas and shows the first image
  const viewer = elements["image-viewer"];
  const img = elements["image-viewer-img"];
  await context.applySceneSpec({
    scene_id: "s1",
    images: [
      { artifact_uri: "/tmp/a.png", name: "a.png" },
      { artifact_uri: "/tmp/b.png", name: "b.png" }
    ]
  });
  assert.strictEqual(viewer.style.display, "block");
  assert(img.src.includes("a.png") && img.src.endsWith("&v=s1"));
  assert.strictEqual(mockNv.meshes.length, 0);

  // Verify zoom keys scale about the centre, 0 refits, and typing is ignored
  const stage = elements["image-viewer-stage"];
  Object.assign(stage, { clientWidth: 400, clientHeight: 200 });
  Object.assign(img, { naturalWidth: 800, naturalHeight: 400 });
  img.onload();
  assert.strictEqual(img.style.transform, "translate(0px, 0px) scale(0.5)");
  context.handleImageViewerKey({ key: "+", target: { tagName: "BODY" } });
  assert.strictEqual(img.style.transform, "translate(-50px, -25px) scale(0.625)");
  context.handleImageViewerKey({ key: "+", target: { tagName: "INPUT" } });
  assert(img.style.transform.endsWith("scale(0.625)"));
  context.handleImageViewerKey({ key: "0", target: { tagName: "BODY" } });
  assert(img.style.transform.endsWith("scale(0.5)"));

  context.stepImage(-1);
  assert(img.src.includes("b.png"));
  context.removeImage(1);
  assert(img.src.includes("a.png"));

  // Verify opening a volume afterwards hides the image
  await context.applySceneSpec({
    scene_id: "s2",
    volumes: [{ artifact_uri: "/tmp/t1.nii.gz", name: "t1.nii.gz" }]
  });
  assert.strictEqual(viewer.style.display, "none");
  assert.strictEqual(mockNv.volumes.length, 1);

  // Verify jumpToMNI moves crosshair
  context.jumpToMNI(-24, -2, -20, false);
  assert.deepStrictEqual(Array.from(calls.crosshair.pop()), [-24, -2, -20]);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        ["node", "-e", node_script, str(index_html), str(app_js)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Node frontend test failed:\n{proc.stderr}\n{proc.stdout}"
    )
