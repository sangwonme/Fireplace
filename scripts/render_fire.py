"""불꽃 볼륨 + 불티를 화구 크롭으로 렌더 (Cycles). blender -b scene.blend -P render_fire.py -- OUT START STEP END [SPP]"""
import bpy, sys, os, math, time, numpy as np, openvdb as vdb
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "scripts")); from logs import SHEET_C, SHEET_W, INNER, FMAX
a = sys.argv[sys.argv.index("--") + 1:]; out = a[0]; f0, st, f1 = map(int, a[1:4]); spp = int(a[4]) if len(a) > 4 else 24
os.makedirs(out, exist_ok=True); S = bpy.context.scene; D = bpy.data; r = S.render
GAIN = 135; STEP = float(os.environ.get('STEP', .0025)); 
SIM = os.path.join(ROOT, "work", "sim"); N = 900; FPS = 60; CX, FY, HZ = -1.80, .27, .15
p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
for d in p.devices: d.use = d.type == "OPTIX"
c = S.cycles; c.device = "GPU"; c.samples = spp; c.use_adaptive_sampling = False; c.use_denoising = False; c.max_bounces = 0; c.volume_biased = True; c.volume_max_steps = 1024; c.transparent_max_bounces = 8
S.render.film_transparent = True; r.use_persistent_data = True
# 불만 보이게: 장작·석조는 홀드아웃, 나머지는 숨김
for n in ("OUT", "LIGHTS"):
    for o in D.collections[n].objects:
        if o.type != "CAMERA": o.hide_render = True
for o in D.collections["ROOM"].objects:
    near = o.name.startswith(("stone", "hearth", "corbel", "mantel", "box")) and abs(o.matrix_world.translation.x - CX) < 1.3
    o.hide_render = not near; o.is_holdout = near
# 가림용 지오메트리를 단색 메시 하나로 합쳐 프레임당 동기화 비용을 줄인다
plain = D.materials.new("HOLD"); vs, fs, nvt = [], [], 0; dg = bpy.context.evaluated_depsgraph_get(); src = [o for n in ("LOGS", "FIREBOX") for o in D.collections[n].objects] + [o for o in D.collections["ROOM"].objects if o.is_holdout]
for o in src:
    ev = o.evaluated_get(dg); me = ev.to_mesh(); me.calc_loop_triangles(); n_ = len(me.vertices); co = np.empty(n_ * 3, np.float32); me.vertices.foreach_get("co", co); M_ = np.array(o.matrix_world); vs.append(co.reshape(-1, 3) @ M_[:3, :3].T + M_[:3, 3])
    t_ = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", t_); fs.append(t_.reshape(-1, 3) + nvt); nvt += n_; ev.to_mesh_clear()
V = np.concatenate(vs); T3 = np.concatenate(fs); hm = D.meshes.new("HOLD"); hm.vertices.add(len(V)); hm.vertices.foreach_set("co", V.ravel().astype(np.float32)); hm.loops.add(T3.size); hm.loops.foreach_set("vertex_index", T3.ravel()); hm.polygons.add(len(T3)); hm.polygons.foreach_set("loop_start", np.arange(0, T3.size, 3)); hm.update(calc_edges=True); hm.materials.append(plain)
for n in ("ROOM", "LOGS", "FIREBOX", "OUT"):
    for o in list(D.collections[n].objects): D.objects.remove(o)
ho = D.objects.new("HOLD", hm); D.collections["LOGS"].objects.link(ho); ho.is_holdout = True
S.world.node_tree.nodes; next(n for n in S.world.node_tree.nodes if n.type == "BACKGROUND").inputs[1].default_value = 0
m = D.materials.new("FIREVOL"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); L = t.links.new
def nd(k, **kw):
    n = t.nodes.new(k)
    for q, v in kw.items(): setattr(n, q, v)
    return n
fa, ta = nd("ShaderNodeAttribute", attribute_name="fuel"), nd("ShaderNodeAttribute", attribute_name="temp")
def ma(op, a_, b_=None, c_=None, clamp=False):
    n = nd("ShaderNodeMath", operation=op, use_clamp=clamp)
    for i, q in enumerate((a_, b_, c_)):
        if q is None: continue
        if isinstance(q, (int, float)): n.inputs[i].default_value = q
        else: L(q, n.inputs[i])
    return n.outputs[0]
# 얇은 불꽃 막을 보간된 혼합분율에서 직접 계산 → 복셀보다 가는 선명한 막
Z = ma("MULTIPLY", fa.outputs["Fac"], FMAX); T_ = ta.outputs["Fac"]
u = ma("DIVIDE", ma("SUBTRACT", Z, SHEET_C), SHEET_W); sheet = ma("EXPONENT", ma("MULTIPLY", ma("MULTIPLY", u, u), -1)); inner = ma("MULTIPLY", ma("DIVIDE", ma("SUBTRACT", Z, SHEET_C), .2, clamp=True), INNER)
glow = ma("MULTIPLY", ma("MULTIPLY", ma("ADD", sheet, inner), ma("POWER", T_, 1.5)), ma("DIVIDE", Z, .05, clamp=True))
rp = nd("ShaderNodeValToRGB"); e = rp.color_ramp.elements
e[0].position = .35; e[0].color = (1, .095, .005, 1); e[1].position = .96; e[1].color = (1, .285, .036, 1); q = e.new(.74); q.color = (1, .185, .015, 1)
L(T_, rp.inputs[0]); em = nd("ShaderNodeEmission"); L(rp.outputs[0], em.inputs[0]); L(ma("MULTIPLY", glow, GAIN), em.inputs[1])
o = nd("ShaderNodeOutputMaterial"); L(em.outputs[0], o.inputs["Volume"])
# 불티: 루프 주기에 맞춘 궤적
rng = np.random.default_rng(5); sm = D.materials.new("SPARK"); sm.use_nodes = True; b = sm.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (0, 0, 0, 1); b.inputs["Emission Color"].default_value = (1, .24, .03, 1); oi = sm.node_tree.nodes.new("ShaderNodeObjectInfo"); sp = sm.node_tree.nodes.new("ShaderNodeSeparateColor"); sm.node_tree.links.new(oi.outputs["Color"], sp.inputs[0]); mm = sm.node_tree.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; mm.inputs[1].default_value = 16; sm.node_tree.links.new(sp.outputs[0], mm.inputs[0]); sm.node_tree.links.new(mm.outputs[0], b.inputs["Emission Strength"])
sparks = []
for i in range(46):
    me = D.meshes.get("sp_") or D.meshes.new("sp_")
    if not me.polygons: import bmesh; bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1); bm.to_mesh(me); me.materials.append(sm)
    ob = D.objects.new("spark", me); D.collections["LOGS"].objects.link(ob)
    # 터질 때 몰려서 나온다
    burst = rng.choice([1.3, 4.9, 6.2, 9.8, 12.7]); t0 = (burst + rng.exponential(.25)) if i < 30 else rng.uniform(0, 15)
    sparks.append((ob, t0, rng.uniform(.45, 1.25), rng.normal(0, .15), rng.normal(0, .05), rng.uniform(.10, .30), rng.uniform(.7, 1.5), rng.uniform(0, 6.3, 4), rng.uniform(.0009, .0019)))
def place(tm):
    for ob, t0, life, x, y, z, vz, ph, sz in sparks:
        s = (tm - t0) % (N / FPS); k = s / life
        if k >= 1: ob.scale = (0, 0, 0); ob.location = (CX, 3, -3); continue
        X = np.array([CX + x + .10 * s * math.sin(ph[0]) + .035 * math.sin(9 * s + ph[1]) * k + .015 * math.sin(23 * s + ph[2]), FY + y - .04 * s, HZ + z + vz * (s - .28 * s * s)])
        v = np.array([.10 * math.sin(ph[0]) + .3 * math.cos(9 * s + ph[1]) * k, 0, vz * (1 - .56 * s)]); d = v / np.linalg.norm(v)
        from mathutils import Vector
        ob.location = X; ob.rotation_mode = "QUATERNION"; ob.rotation_quaternion = Vector(d).to_track_quat("Z", "Y"); ob.scale = (sz, sz, sz + np.linalg.norm(v) / FPS * .35)   # 셔터 궤적
        fl = (1 - k) ** 1.2 * (.75 + .25 * math.sin(60 * s + ph[3])); ob.color = (fl, 0, 0, 1)
# 화구 크롭: 5120x1440 기준 픽셀
X0, X1, Y0, Y1 = 820, 1740, 540, 1240
r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = X0 / 5120, X1 / 5120, 1 - Y1 / 1440, 1 - Y0 / 1440
r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_depth = "16"; r.image_settings.exr_codec = "ZIP"; r.image_settings.color_mode = "RGB"
vol = None; tmp = f"{out}/_{f0}_{{}}.vdb"
for f in range(f0, f1, st):
    fn = f"{out}/{f:04d}.exr"
    if os.path.exists(fn): continue
    z = np.load(f"{SIM}/f{f:04d}.npz"); q = z["q"].astype(np.float32); org = z["org"]; n = z["n"]; dx = float(z["dx"]); G = []
    for nm, arr in (("fuel", q[0] / 255), ("temp", q[1] / 255)):
        g = vdb.FloatGrid(); g.copyFromArray(arr.transpose(2, 1, 0).copy(), ijk=(int(org[2]), int(org[1]), int(org[0])), tolerance=.003 if nm == "fuel" else .02); g.name = nm
        g.transform = vdb.createLinearTransform(dx); g.gridClass = vdb.GridClass.FOG_VOLUME; G.append(g)
    P = tmp.format(f); vdb.write(P, grids=G)
    if vol: ov = vol.data; D.objects.remove(vol); D.volumes.remove(ov)
    vd = D.volumes.new("fire"); vd.filepath = P; vd.materials.append(m); vol = D.objects.new("fire", vd); D.collections["LOGS"].objects.link(vol)
    vol.location = (CX - n[2] * dx / 2, FY - n[1] * dx / 2, HZ); vd.render.space = "WORLD"; vd.render.step_size = STEP
    place(f / FPS); c.seed = f; r.filepath = fn; t1 = time.time(); bpy.ops.render.render(write_still=True); os.remove(P); print("FIRE", f, f"{time.time()-t1:.2f}s", flush=True)
