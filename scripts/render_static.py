"""blender -b scene.blend -P render_static.py -- OUTDIR SCALE SPP pass[,pass..] | all | beauty"""
import bpy, sys, time, os
a = sys.argv[sys.argv.index("--") + 1:]; out, scale, spp, want = a[0], int(a[1]), int(a[2]), a[3]
S = bpy.context.scene; D = bpy.data; r = S.render; os.makedirs(out, exist_ok=True)
p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
for d in p.devices: d.use = d.type == "OPTIX"
S.cycles.device = "GPU"; S.cycles.samples = spp; S.cycles.use_adaptive_sampling = True; S.cycles.adaptive_threshold = .006 if spp > 200 else .02
S.cycles.use_denoising = True; S.cycles.denoiser = "OPENIMAGEDENOISE"; S.cycles.denoising_use_gpu = True; S.cycles.denoising_prefilter = "ACCURATE"
r.use_persistent_data = True; r.resolution_percentage = scale
if len(a) > 4:                                   # 확인용 크롭 x0,x1,y0,y1
    r.use_border = r.use_crop_to_border = True; r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = map(float, a[4].split(","))
r.image_settings.file_format = "OPEN_EXR"; r.image_settings.color_depth = "16"; r.image_settings.exr_codec = "ZIP"
ALL = ["cool", "candle", "lamp", "treeA", "treeB", "fire0", "fire1", "fire2", "fire3", "spill", "ember0", "ember1", "ember2"]
bg = next(n for n in S.world.node_tree.nodes if n.type == "BACKGROUND"); BG = bg.inputs[1].default_value
FL = {}
def flame(mat, g):
    m = D.materials.get(mat)
    if m:
        for n in m.node_tree.nodes:
            if n.type in ("EMISSION",): FL.setdefault(g, []).append((n.inputs["Strength"], n.inputs["Strength"].default_value))
            if n.type == "BSDF_PRINCIPLED": FL.setdefault(g, []).append((n.inputs["Emission Strength"], n.inputs["Emission Strength"].default_value))
for m in D.materials:
    if m.node_tree:
        for n in m.node_tree.nodes:
            if n.name.startswith("G_cool"): FL.setdefault("cool", []).append((n.inputs["Strength"], n.inputs["Strength"].default_value))
flame("brass_candleholders_flame", "candle"); flame("vintage_oil_lamp_flame", "lamp"); flame("F_fairyA", "treeA"); flame("F_fairyB", "treeB")
SILL = [o for o in D.collections["ROOM"].objects if o.name.startswith("sillsnow")]; SNOWM = SILL[0].data.materials[0].copy(); _e = SNOWM.node_tree.nodes["Principled BSDF"]; _e.inputs["Emission Color"].default_value = (.36, .50, .92, 1); _e.inputs["Emission Strength"].default_value = .26; BLACK = D.materials.new("BLACK"); BLACK.use_nodes = True; _b = BLACK.node_tree.nodes["Principled BSDF"]; _b.inputs["Base Color"].default_value = (0, 0, 0, 1); _b.inputs["Specular IOR Level"].default_value = 0
for o in SILL: o.material_slots[0].link = "OBJECT"
def setup(on):
    for o in D.collections["LIGHTS"].objects:
        if o.type == "LIGHT": o.hide_render = o["grp"] not in on
    for o in SILL: o.material_slots[0].material = SNOWM if "cool" in on else BLACK      # 창살에 쌓인 눈은 바깥빛만 받는다
    bg.inputs[1].default_value = BG if "cool" in on else 0
    for g, L in FL.items():
        for s, v in L: s.default_value = v if g in on else 0
    for m in D.materials:
        if m.name.startswith("F_") and m.node_tree:
            for i in range(3):
                n = m.node_tree.nodes.get(f"EMBER_{i}")
                if n: n.outputs[0].default_value = float(f"ember{i}" in on)
for g in (["beauty"] if want == "beauty" else ALL if want == "all" else want.split(",")):
    setup(set(ALL) if g == "beauty" else {g}); r.filepath = f"{out}/{g}.exr"; t = time.time()
    if g == "beauty": r.image_settings.color_management = "FOLLOW_SCENE"
    bpy.ops.render.render(write_still=True); print("PASS", g, f"{time.time()-t:.1f}s", flush=True)
    if g == "beauty":
        r.image_settings.file_format = "PNG"; bpy.data.images["Render Result"].save_render(f"{out}/beauty.png")
