"""Embed an exported scene and Trimesh's bundled Three.js viewer in one HTML file."""

import argparse
import base64
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from trimesh.resources import get_bytes


TOOLBAR = """<style>
  html,body{background:#131820;color:#edf3fa;font-family:system-ui,sans-serif}
  canvas{display:block}
  .tools{position:fixed;z-index:1;top:16px;left:16px;right:16px;max-width:455px;padding:14px 16px;
    border:1px solid #7186a35e;border-radius:12px;background:#182435ec;box-shadow:0 7px 24px #080c1366}
  .title{margin:0 0 5px;font-weight:650;font-size:17px;letter-spacing:.01em}
  .hint{font-size:13px;color:#becfe4;margin:0 0 10px}
  .row{display:flex;align-items:center;flex-wrap:wrap;gap:12px;font-size:14px}
  button{background:#314561;color:#fff;border:1px solid #728bad;border-radius:7px;padding:7px 11px;cursor:pointer}
  button:hover{background:#405979}button:disabled{opacity:.45;cursor:default}
  input{accent-color:#75c9b4}label{display:inline-flex;gap:6px;align-items:center}
  .tools [hidden]{display:none}
  :focus-visible{outline:2px solid #a2efd6;outline-offset:3px}
  .error{color:#fbb4a2;margin:8px 0 0;font-size:13px}
  @media(max-width:550px){.tools{top:8px;left:8px;right:8px;padding:10px 12px}}
</style>
<section class="tools" aria-label="Scene controls">
  <p class="title">Single-image 3D scene</p>
  <p class="hint">Drag to rotate · Scroll to zoom · Right-drag to pan</p>
  <div class="row">
    <button id="reset-view" type="button" disabled>Reset camera</button>
    <label id="rear-control"><input id="rear-visible" type="checkbox" checked disabled> Estimated background</label>
    <label id="inpaint-control" hidden><input id="inpaint-visible" type="checkbox" checked disabled> Inpainted patches</label>
  </div>
  <p id="load-error" class="error" role="status" hidden></p>
</section>"""

INITIALIZE_CONTROLS = """controls.target.set(0,0,-(camera.userData.focus_distance||1.5));
controls.target0.copy(controls.target);
controls.update();
var resetButton=document.getElementById('reset-view');
resetButton.disabled=false;
resetButton.addEventListener('click',function(){controls.reset();render();});
var rearMeshes=[];
var inpaintMeshes=[];
gltf.scene.traverse(function(object){
    if(!object.isMesh) return;
    var name=object.name.toLowerCase();
    if(name.includes('estimated')) rearMeshes.push(object);
    if(name.includes('inpainted')) inpaintMeshes.push(object);
});
var rearControl=document.getElementById('rear-visible');
rearControl.disabled=!rearMeshes.length;
document.getElementById('rear-control').hidden=!rearMeshes.length;
rearControl.addEventListener('change',function(){
    rearMeshes.forEach(function(mesh){mesh.visible=rearControl.checked;});render();
});
var inpaintControl=document.getElementById('inpaint-visible');
inpaintControl.disabled=!inpaintMeshes.length;
document.getElementById('inpaint-control').hidden=!inpaintMeshes.length;
inpaintControl.addEventListener('change',function(){
    inpaintMeshes.forEach(function(mesh){mesh.visible=inpaintControl.checked;});render();
});
render()"""

RESIZE_VIEW = """function onWindowResize(){
  var w=window.innerWidth,h=window.innerHeight;
  renderer.setSize(w,h);
  var resolution=camera.userData.resolution;
  var aspect=resolution?resolution[0]/resolution[1]:w/h;
  var fitWidth=Math.min(w,h*aspect),fitHeight=fitWidth/aspect;
  renderer.setViewport((w-fitWidth)/2,(h-fitHeight)/2,fitWidth,fitHeight);
  camera.aspect=aspect;
  camera.updateProjectionMatrix();
  controls.handleResize();
  render();
}"""

DRAW_VIEW = """function render(){
  var lens=camera.userData,resolution=lens.resolution;
  if(resolution&&Number.isFinite(lens.fx)&&Number.isFinite(lens.fy)){
    var w=resolution[0],h=resolution[1],p=camera.projectionMatrix.elements;
    p[0]=2*lens.fx*camera.zoom/w;
    p[5]=2*lens.fy*camera.zoom/h;
    p[8]=1-2*(lens.cx+.5)/w;
    p[9]=2*(lens.cy+.5)/h-1;
    camera.projectionMatrixInverse.getInverse(camera.projectionMatrix);
  }
  tracklight.position.copy(camera.position);
  renderer.render(scene,camera);
}"""


def write_viewer(scene, output):
    with ZipFile(BytesIO(get_bytes("templates/viewer.zip"))) as archive:
        page = archive.read("viewer.html.template").decode("utf-8")
    page = page.replace("trimesh: threejs viewer", "Single-image 3D scene")
    page = page.replace("scene.background=new THREE.Color(0xffffff)", "scene.background=new THREE.Color(0x131820)")
    page = page.replace("renderer.setPixelRatio(window.devicePixelRatio)",
                        "renderer.outputEncoding=THREE.sRGBEncoding;renderer.setPixelRatio(Math.min(window.devicePixelRatio,2))")
    page = page.replace("centerControls(scene,camera,controls);render()",
                        INITIALIZE_CONTROLS)
    page = page.replace("function onWindowResize(){camera.aspect=window.innerWidth/window.innerHeight;"
                        "camera.updateProjectionMatrix();renderer.setSize(window.innerWidth,window.innerHeight);"
                        "controls.handleResize();render();}", RESIZE_VIEW)
    page = page.replace("function render(){tracklight.position.copy(camera.position);renderer.render(scene,camera);}",
                        DRAW_VIEW)
    page = page.replace("<div id=\"container\"></div>", TOOLBAR)
    page = page.replace("animate();onWindowResize();});}", """animate();onWindowResize();},undefined,function(){
        var error=document.getElementById('load-error');
        error.hidden=false;error.textContent='The scene could not be loaded.';
    });}""")
    license_dir = Path(__file__).with_name("licenses")
    notices = "\n\n".join((license_dir / file).read_text(encoding="utf-8")
                            for file in ("three-r115-MIT.txt", "trimesh-MIT.txt"))
    page = page.replace("<head>", f"<head>\n<!--\n{notices}\n-->", 1)
    page = page.replace("$B64GLTF", base64.b64encode(scene.read_bytes()).decode("ascii"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="GLB produced by reconstruct.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    write_viewer(args.scene, args.output)


if __name__ == "__main__":
    main()
