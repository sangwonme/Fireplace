"""창밖 눈 (루프). blender -b scene.blend -P render_snow.py -- OUT START STEP END"""
import bpy, sys, os, math, numpy as np, bmesh
a = sys.argv[sys.argv.index("--") + 1:]; out = a[0]; f0, st, f1 = map(int, a[1:4]); os.makedirs(out, exist_ok=True)
S = bpy.context.scene; D = bpy.data; r = S.render; N, FPS = 900, 60; TL = N / FPS
p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
for d in p.devices: d.use = d.type == "OPTIX"
c = S.cycles; c.device = "GPU"; c.samples = 32; c.use_adaptive_sampling = False; c.use_denoising = False; c.max_bounces = 0; r.film_transparent = True; r.use_persistent_data = True
next(n for n in S.world.node_tree.nodes if n.type == "BACKGROUND").inputs[1].default_value = 0
for n in ("OUT", "LIGHTS", "LOGS", "FIREBOX", "ROOM"):
    for o in D.collections[n].objects:
        if o.type == "CAMERA": continue
        if n in ("LIGHTS", "LOGS", "FIREBOX") or o.name.startswith("glass") or (n == "ROOM" and o.matrix_world.translation.x < -.3 and not o.name.startswith(("wall", "box"))): o.hide_render = True
        else: o.is_holdout = True
m = D.materials.new("FLAKE"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); e = t.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (.62, .78, 1, 1); e.inputs[1].default_value = .30; o = t.nodes.new("ShaderNodeOutputMaterial"); t.links.new(e.outputs[0], o.inputs[0])
rng = np.random.default_rng(11); n = 6500; H = 8.
y = .75 + 13 * rng.random(n) ** 1.3; hw = 1.2 + y * .55; x = 1.0 + (rng.random(n) * 2 - 1) * hw + y * .1; ph = rng.random((n, 6)); size = (.0032 + .0085 * rng.random(n) ** 3) * (1 + y * .035)
k = rng.integers(1, 3, n); k = np.where(y < 3, 2, k)              # 루프당 정수 회 낙하 → 이음매 없음
bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1); bv = np.array([v.co[:] for v in bm.verts]); bf = np.array([[v.index for v in q.verts] for q in bm.faces]); bm.free(); nv = len(bv)
def pos(f):
    T = f / N; z = -1 + H * ((ph[:, 0] - k * T) % 1); w = 2 * math.pi * T
    i1, i2 = 1 + (ph[:, 1] * 3).astype(int), 4 + (ph[:, 2] * 4).astype(int)
    return np.stack([x + .16 * np.sin(w * i1 + 6.28 * ph[:, 3]) + .035 * np.sin(w * i2 + 6.28 * ph[:, 4]), y + .06 * np.sin(w * i1 + 6.28 * ph[:, 5]), z], 1)
me = D.meshes.new("snowfall"); me.from_pydata(np.zeros((n * nv, 3)).tolist(), [], (bf[None] + np.arange(n)[:, None, None] * nv).reshape(-1, 3).tolist()); me.materials.append(m); ob = D.objects.new("snowfall", me); S.collection.objects.link(ob)
X0, X1, Y0, Y1 = 2780, 3720, 0, 860
r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = X0 / 5120, X1 / 5120, 1 - Y1 / 1440, 1 - Y0 / 1440
r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_depth = "16"; r.image_settings.exr_codec = "ZIP"; r.image_settings.color_mode = "RGB"
import time
for f in range(f0, f1, st):
    fn = f"{out}/{f:04d}.exr"
    if os.path.exists(fn): continue
    q = pos(f); d = pos(f + .5) - pos(f - .5); d[:, 2] = -k * H / N; V = bv[None] * size[:, None, None]; V = V + (bv[None, :, 2:3] * .5) * d[:, None] * .6 + q[:, None]      # 셔터 방향으로 늘림
    me.vertices.foreach_set("co", V.ravel()); me.update(); c.seed = f; r.filepath = fn; t1 = time.time(); bpy.ops.render.render(write_still=True); print("SNOW", f, f"{time.time()-t1:.2f}s", flush=True)
