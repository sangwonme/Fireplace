import bpy, bmesh, math, os, random, sys, numpy as np
from mathutils import Vector, Matrix, noise, Euler
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import importlib, logs; importlib.reload(logs)
R = random.Random(7); D = bpy.data
CX, HZ = -1.80, .15            # 벽난로 중심 x, 화구 바닥 높이
WALL = .40                     # 뒷벽 y (굴뚝 앞면은 y=0)

# ---------- 정리: 원본 에셋은 ASSETS 로, 씬은 매번 새로 ----------
def coll(n):
    c = D.collections.get(n)
    if not c: c = D.collections.new(n); bpy.context.scene.collection.children.link(c)
    return c
S = bpy.context.scene
for n in ("ROOM", "FIREBOX", "LOGS", "OUT", "LIGHTS"):
    c = D.collections.get(n)
    if c:
        for o in list(c.objects): D.objects.remove(o)
AS = coll("ASSETS")
mine = {D.collections[n] for n in ("ROOM", "FIREBOX", "LOGS", "OUT", "LIGHTS") if n in D.collections} | {AS}
for o in list(D.objects):
    if AS not in o.users_collection:
        for c in list(o.users_collection): c.objects.unlink(o)
        AS.objects.link(o)
_al = bpy.context.view_layer.layer_collection.children["ASSETS"]; _al.exclude = False; bpy.context.view_layer.update()      # 파일을 새로 열었을 때도 에셋의 matrix_world 를 갱신
_al.exclude = True
C = {n: coll(n) for n in ("ROOM", "FIREBOX", "LOGS", "OUT", "LIGHTS")}
for m in list(D.materials):
    if m.name.startswith("F_"): D.materials.remove(m)
for m in list(D.meshes):
    if m.users == 0: D.meshes.remove(m)

def link(o, c="ROOM"): C[c].objects.link(o); return o
def mesh(name, v, f, mat, c="ROOM", smooth=False):
    m = D.meshes.new(name); m.from_pydata(v, [], f); m.update()
    if smooth: m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
    if mat: m.materials.append(mat)
    return link(D.objects.new(name, m), c)

# ---------- 재질 ----------
def imgs(src):
    r = {}
    mt = D.materials.get(src)                      # 저장된 scene.blend 에는 원본 재질이 없고 이미지만 남아 있다
    for im in [n.image for n in mt.node_tree.nodes if n.type == "TEX_IMAGE" and n.image] if mt else [i for i in D.images if i.name.startswith(src + "_")]:
        if im:
            k = im.name.lower()
            for t, ks in (("diff", ("diff", "col")), ("nor", ("nor",)), ("rough", ("rough",)), ("disp", ("disp",)), ("arm", ("arm",))):
                if any(q in k.replace(src.lower(), "") for q in ks): r.setdefault(t, im)
    return r
class M:
    """박스 투영(월드/오브젝트 좌표) PBR 재질"""
    def __init__(s, name, src=None, scale=1., tint=(1, 1, 1), val=1., sat=1., rough=None, rmul=1., bump=.6, vary=0., coord="Object", rot=(0, 0, 0), spec=.5, disp=.02):
        s.m = D.materials.new("F_" + name); s.m.use_nodes = True; s.t = s.m.node_tree; s.n = s.t.nodes; s.l = s.t.links
        s.b = s.n["Principled BSDF"]; s.b.inputs["Specular IOR Level"].default_value = spec
        tc = s.n.new("ShaderNodeTexCoord"); mp = s.n.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (scale,) * 3; mp.inputs["Rotation"].default_value = rot
        s.info = s.n.new("ShaderNodeObjectInfo"); s.mp = mp; s.tc = tc
        if vary:
            a = s.n.new("ShaderNodeVectorMath"); a.operation = "SCALE"; a.inputs[0].default_value = (13.7, 7.3, 9.1); s.l.new(s.info.outputs["Random"], a.inputs["Scale"]); s.l.new(a.outputs[0], mp.inputs["Location"])
        s.l.new(tc.outputs[coord], mp.inputs[0])
        if rough is not None: s.b.inputs["Roughness"].default_value = rough
        s.col = None
        if src:
            I = imgs(src)
            def tex(k, cs):
                t = s.n.new("ShaderNodeTexImage"); t.image = I[k]
                if coord != "UV": t.projection = "BOX"; t.projection_blend = .25
                s.l.new(mp.outputs[0], t.inputs[0]); return t.outputs[0]
            h = s.n.new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = sat; h.inputs["Value"].default_value = val
            s.l.new(tex("diff", 0), h.inputs["Color"]); s.col = s.mix(h.outputs[0], tint, 1., "MULTIPLY")
            if vary:
                v = s.math("MULTIPLY_ADD", s.info.outputs["Random"], vary * 2, 1 - vary); h2 = s.n.new("ShaderNodeHueSaturation"); s.l.new(v, h2.inputs["Value"]); s.l.new(s.col, h2.inputs["Color"]); s.col = h2.outputs[0]
            s.l.new(s.col, s.b.inputs["Base Color"])
            if rough is None:
                if "rough" in I: r = tex("rough", 1)
                elif "arm" in I:
                    sp = s.n.new("ShaderNodeSeparateColor"); s.l.new(tex("arm", 1), sp.inputs[0]); r = sp.outputs[1]
                else: r = None
                if r: s.l.new(s.math("MULTIPLY", r, rmul), s.b.inputs["Roughness"])
            if "disp" in I and bump:
                bp = s.n.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = bump; bp.inputs["Distance"].default_value = disp
                s.l.new(tex("disp", 1), bp.inputs["Height"]); s.l.new(bp.outputs[0], s.b.inputs["Normal"]); s.bp = bp
        else: s.b.inputs["Base Color"].default_value = (*tint, 1)
    def math(s, op, a, b=None, c=None):
        n = s.n.new("ShaderNodeMath"); n.operation = op
        for i, q in enumerate((a, b, c)):
            if q is None: continue
            if isinstance(q, (int, float)): n.inputs[i].default_value = q
            else: s.l.new(q, n.inputs[i])
        return n.outputs[0]
    def mix(s, a, b, f, mode="MIX"):
        n = s.n.new("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = mode
        for q, i in ((f, 0), (a, 6), (b, 7)):
            if isinstance(q, (int, float)): n.inputs[i].default_value = q
            elif isinstance(q, tuple): n.inputs[i].default_value = (*q, 1)
            else: s.l.new(q, n.inputs[i])
        return n.outputs[2]
    def noise(s, scale, detail=4, coord="Object", rough=.55, out="Fac"):
        n = s.n.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = rough
        s.l.new(s.tc.outputs[coord], n.inputs["Vector"]); return n.outputs[0 if out == "Fac" else 1]
    def ramp(s, f, a, b): 
        n = s.n.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP"; s.l.new(f, n.inputs[0]); n.inputs[1].default_value = a; n.inputs[2].default_value = b; return n.outputs[0]
    def pos(s, ax):
        g = s.n.new("ShaderNodeNewGeometry"); x = s.n.new("ShaderNodeSeparateXYZ"); s.l.new(g.outputs["Position"], x.inputs[0]); return x.outputs[ax]
    def base(s, c): s.col = c; s.l.new(c, s.b.inputs["Base Color"])

# 불씨(열 3개 기저) 값 노드: 패스 스크립트가 EMBER_K 를 바꿔 기저별로 렌더
def ember(m, mask, strength):
    n = m.noise(9, 1, "Object", out="Color"); sp = m.n.new("ShaderNodeSeparateColor"); m.l.new(n, sp.inputs[0])
    tot = None
    for i in range(3):
        v = m.n.new("ShaderNodeValue"); v.name = v.label = f"EMBER_{i}"; v.outputs[0].default_value = 1
        q = m.math("MULTIPLY", m.ramp(sp.outputs[i], .38, .66), v.outputs[0]); tot = q if tot is None else m.math("ADD", tot, q)
    e = m.math("MULTIPLY", tot, mask); hot = m.math("POWER", mask, 1.5)
    m.l.new(m.mix((1., .085, .004), (1., .30, .03), hot), m.b.inputs["Emission Color"]); m.l.new(m.math("MULTIPLY", e, strength), m.b.inputs["Emission Strength"])

stone = M("stone", "rock_boulder_dry", .9, (.80, .68, .55), .62, .9, vary=.30, bump=.9, disp=.012, rmul=1.05)
# 돌마다 색조 차이 + 화구 주변 그을음
warm = stone.mix(stone.col, (.50, .36, .25), stone.math("MULTIPLY", stone.math("FRACT", stone.math("MULTIPLY", stone.info.outputs["Random"], 17.3)), .55), "MULTIPLY")
sx = stone.math("ABSOLUTE", stone.math("SUBTRACT", stone.pos(0), CX)); sz = stone.pos(2)
soot = stone.math("MULTIPLY", stone.math("SUBTRACT", 1, stone.ramp(sx, .30, .85)), stone.math("MULTIPLY", stone.ramp(sz, .75, .97), stone.math("SUBTRACT", 1, stone.ramp(sz, 1.0, 1.32))))
stone.base(stone.mix(warm, (.018, .014, .012), stone.math("MULTIPLY", soot, stone.ramp(stone.noise(7, 5, "Generated"), .1, .75))))
mortar = M("mortar", "rock_boulder_dry", 2.5, (.42, .35, .28), .5, .8, bump=1.2)
hearth = M("hearth", "rock_face_03", 1.1, (.55, .50, .48), .6, .35, vary=.18, bump=.7, disp=.008, rmul=.75)
brick = M("brick", "castle_brick_07", .85, (.60, .47, .41), .13, .6, bump=1.4, disp=.02, spec=.08)
bz = brick.pos(2); by = brick.pos(1)
s1 = brick.math("MULTIPLY", brick.ramp(brick.math("ADD", bz, brick.math("MULTIPLY", brick.noise(4, 5, "Object"), .5)), .16, .66), .95)
brick.base(brick.mix(brick.col, (.012, .010, .009), s1))
beam = M("beam", "wood_table_worn", 1.0, (.80, .62, .48), .55, 1., bump=.8, disp=.006, rot=(0, 0, math.pi / 2), rmul=1.05)
panel = M("panel", "wood_table_worn", .9, (.62, .50, .42), .42, .9, vary=.12, bump=.5, disp=.004, rot=(0, math.pi / 2, 0))
trim = M("trim", "wood_table_worn", 1.1, (.62, .50, .42), .40, .9, bump=.5, disp=.004, rot=(0, 0, math.pi / 2))
wall = M("wall", "painted_plaster_wall", .8, (.20, .27, .235), .75, .8, bump=.7, disp=.006)
floor = M("floor", "dark_wooden_planks", .62, (.88, .60, .42), .62, 1.1, bump=.7, disp=.006, rmul=.62)
rug = M("rug", "poly_wool_herringbone", 3, (.50, .10, .075), 1.2, 1., bump=1., disp=.01, rough=.95)
curt = M("curtain", "quatrefoil_jacquard_fabric", 2.2, (.62, .50, .50), .62, .9, bump=.4, disp=.003, coord="UV", rough=.8)
curt.b.inputs["Sheen Weight"].default_value = .4
iron = M("iron", None, tint=(.022, .021, .020), rough=.52); iron.b.inputs["Metallic"].default_value = .85
paint = M("winpaint", "wood_table_worn", 1.2, (.55, .43, .34), .5, .9, bump=.4, disp=.003)
bark = M("bark", "pine_bark", 3.2, (.9, .78, .66), .85, .8, vary=.2, bump=1.2, disp=.01, rough=.92)
# 타는 장작: 숯 + 재 + 갈라진 틈 불씨
char = M("char", "pine_bark", 3.6, (.17, .125, .10), .30, .45, bump=1.5, disp=.014, rough=.9)
geo = char.n.new("ShaderNodeNewGeometry"); nx = char.n.new("ShaderNodeSeparateXYZ"); char.l.new(geo.outputs["Normal"], nx.inputs[0])
ashm = char.math("MULTIPLY", char.ramp(nx.outputs[2], .25, .95), char.ramp(char.noise(16, 6), .44, .64))
char.base(char.mix(char.col, (.26, .24, .22), char.math("MULTIPLY", ashm, .22)))
ca = char.n.new("ShaderNodeAttribute"); ca.attribute_name = "crack"; crack = char.math("POWER", ca.outputs["Fac"], 3.2)
char.base(char.mix(char.col, (.004, .0035, .003), char.math("MULTIPLY", ca.outputs["Fac"], .8)))
under = char.math("SUBTRACT", 1, char.ramp(nx.outputs[2], -.80, .30))
ember(char, char.math("MULTIPLY", crack, char.math("MULTIPLY", char.math("ADD", char.math("MULTIPLY", under, .97), .03), char.ramp(char.noise(7, 5, rough=.7), .47, .70))), 5)
coal = M("coal", None, tint=(.02, .018, .017), rough=.95, vary=.01)
aon = coal.n.new("ShaderNodeAmbientOcclusion"); aon.inputs["Distance"].default_value = .035; aon.samples = 8
occ = coal.math("SUBTRACT", 1, aon.outputs["AO"]); cm = coal.math("MULTIPLY", coal.ramp(occ, .12, .80), coal.math("ADD", .30, coal.ramp(coal.noise(42, 4, rough=.7), .36, .64)))
coal.base(coal.mix((.016, .014, .013), (.26, .245, .23), coal.math("MULTIPLY", coal.ramp(coal.noise(24, 5), .48, .68), coal.ramp(aon.outputs["AO"], .4, .9))))
cr = coal.math("SUBTRACT", 1, coal.ramp(coal.math("ABSOLUTE", coal.math("SUBTRACT", coal.pos(0), CX)), .20, .46)); rnd = coal.math("ADD", .12, coal.math("POWER", coal.info.outputs["Random"], 1.4))
ember(coal, coal.math("MINIMUM", 1, coal.math("MULTIPLY", cm, coal.math("MULTIPLY", cr, rnd))), 5.5)
ash = M("ash", "rock_boulder_dry", 3, (.42, .40, .38), .55, .2, bump=1., disp=.01, rough=1.)
endg = M("endgrain", None, rough=.88); ox = endg.n.new("ShaderNodeSeparateXYZ"); endg.l.new(endg.tc.outputs["Object"], ox.inputs[0]); R1 = endg.info.outputs["Random"]
ex = endg.math("ADD", ox.outputs[0], endg.math("MULTIPLY", endg.math("SUBTRACT", R1, .5), .030)); ez = endg.math("ADD", ox.outputs[2], endg.math("MULTIPLY", endg.math("SUBTRACT", endg.math("FRACT", endg.math("MULTIPLY", R1, 7.3)), .5), .030))
er = endg.math("SQRT", endg.math("ADD", endg.math("MULTIPLY", ex, ex), endg.math("MULTIPLY", ez, ez))); en = endg.math("ADD", er, endg.math("MULTIPLY", endg.noise(22, 3), .016))
ring = endg.math("MULTIPLY_ADD", endg.math("SINE", endg.math("MULTIPLY", en, 1550)), .5, .5); wide = endg.math("MULTIPLY_ADD", endg.math("SINE", endg.math("MULTIPLY", en, 410)), .5, .5)
an = endg.n.new("ShaderNodeCombineXYZ"); endg.l.new(endg.math("MULTIPLY", endg.math("ARCTAN2", ez, ex), 3.2), an.inputs[0]); endg.l.new(endg.math("MULTIPLY", er, 7), an.inputs[1]); endg.l.new(endg.math("MULTIPLY", R1, 50), an.inputs[2])
nc = endg.n.new("ShaderNodeTexNoise"); nc.inputs["Scale"].default_value = 1.6; nc.inputs["Detail"].default_value = 3; endg.l.new(an.outputs[0], nc.inputs["Vector"]); crk = endg.ramp(nc.outputs[0], .60, .665)
cw = endg.mix((.27, .15, .075), (.50, .335, .19), endg.ramp(er, .012, .062)); cw = endg.mix(cw, (.62, .52, .42), endg.math("MULTIPLY", ring, .55), "MULTIPLY"); cw = endg.mix(cw, (.70, .62, .55), endg.math("MULTIPLY", wide, .5), "MULTIPLY")
cw = endg.mix(cw, (.45, .40, .36), endg.math("MULTIPLY", endg.ramp(endg.noise(11, 6, rough=.65), .42, .70), .75), "MULTIPLY"); endg.base(endg.mix(cw, (.035, .022, .014), endg.math("MULTIPLY", crk, .9)))
ebp = endg.n.new("ShaderNodeBump"); ebp.inputs["Distance"].default_value = .004; ebp.inputs["Strength"].default_value = .7; endg.l.new(endg.math("SUBTRACT", endg.math("MULTIPLY", ring, .15), crk), ebp.inputs["Height"]); endg.l.new(ebp.outputs[0], endg.b.inputs["Normal"])
splitw = M("splitwood", "wood_table_worn", 2.6, (1., .80, .58), 1.25, .75, vary=.18, bump=1., disp=.006, rough=.85)
snow = M("snow", "snow_02", .35, (.86, .92, 1.), 1., .6, bump=.6, disp=.03, rough=.75)

# ---------- 지오메트리 도우미 ----------
def rock(size, loc, mat, c="ROOM", cuts=16, r=.022, amp=.010, name="stone", freq=7., seed=None):
    b = Vector(size) / 2; bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=cuts, use_grid_fill=True)
    off = Vector((R.uniform(-90, 90), R.uniform(-90, 90), R.uniform(-90, 90))); r = min(r, *[q * .8 for q in b])
    sk = [R.uniform(-.012, .012) for _ in range(4)]
    for v in bm.verts:
        p = Vector([math.copysign(abs(v.co[i] * 2) ** .8, v.co[i]) * b[i] for i in range(3)])     # 모서리에 분할 집중
        q = Vector([max(-(b[i] - r), min(b[i] - r, p[i])) for i in range(3)]); d = p - q
        n = d.normalized() if d.length > 1e-7 else Vector((0, 0, 1))
        p = q + n * r
        p += n * (noise.fractal((p + off) * freq, 1., 2., 5) * amp + noise.fractal((p + off) * freq * 4, 1., 2., 3) * amp * .25)
        p.x += sk[0] * p.z / b.z * min(1, b.z * 8) + sk[2] * .3; p.z += sk[1] * p.x / max(b.x, .1) * .5
        v.co = p
    m = D.meshes.new(name); bm.to_mesh(m); bm.free(); m.polygons.foreach_set("use_smooth", [True] * len(m.polygons)); m.materials.append(mat)
    o = link(D.objects.new(name, m), c); o.location = loc; return o
def box(lo, hi, mat, c="ROOM", bev=.004, name="box"):
    lo, hi = Vector(lo), Vector(hi); bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.)
    for v in bm.verts: v.co = Vector([v.co[i] * (hi[i] - lo[i]) for i in range(3)])
    if bev: bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bev, segments=3, profile=.6, affect="EDGES")
    m = D.meshes.new(name); bm.to_mesh(m); bm.free(); m.materials.append(mat)
    o = link(D.objects.new(name, m), c); o.location = (lo + hi) / 2; return o
def grid(name, fn, nu, nv, mat, c="ROOM", uv=None, smooth=True):
    v = [fn(i / nu, j / nv) for j in range(nv + 1) for i in range(nu + 1)]
    f = [(j * (nu + 1) + i, j * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i + 1, (j + 1) * (nu + 1) + i) for j in range(nv) for i in range(nu)]
    o = mesh(name, v, f, mat, c, smooth)
    if uv:
        L = o.data.uv_layers.new(); idx = np.empty(len(o.data.loops), int); o.data.loops.foreach_get("vertex_index", idx)
        U = np.array([uv(i / nu, j / nv) for j in range(nv + 1) for i in range(nu + 1)])[idx]; L.data.foreach_set("uv", U.ravel())
    return o
def log(p0, p1, r, mat, end, c, seed, nseg=96, nr=72, amp=.12, name="log", split=(), inner=None, charred=False):
    """축=로컬 Y 통나무. split=[(각도, 중심거리/r)] 이면 쪼갠 면, charred 면 숯 특유의 블록 균열을 지오메트리로 판다."""
    p0, p1 = Vector(p0), Vector(p1); L = (p1 - p0).length; off = Vector((seed * 3.1, seed * 1.7, seed * 5.3)); v, f, mi, ck, sp_ = [], [], [], [], []
    for j in range(nseg + 1):
        t = j / nseg; y = (t - .5) * L; bend = Vector((noise.noise(off + Vector((0, t * 2.5, 0))) * r * .4, 0, noise.noise(off + Vector((9, t * 2.5, 0))) * r * .3)); taper = 1 - .10 * abs(2 * t - 1) ** 6 if charred else 1
        for i in range(nr):
            a = 2 * math.pi * i / nr; d = Vector((math.cos(a), 0, math.sin(a))); q = d * r + Vector((0, y, 0))
            rr = r * taper * (1 + amp * noise.fractal((q + off) * 9, 1., 2., 4) + amp * .5 * noise.fractal(Vector((q.x * 60, q.y * 12, q.z * 60)) + off, 1., 2., 4)); k = 0.
            if charred:
                w = noise.noise_vector((q + off) * 22) * .35; ds, _ = noise.voronoi(Vector((q.x * 46, q.y * 25, q.z * 46)) + off + w); e = ds[1] - ds[0]
                k = max(0., 1 - e / .20); k = k * k * (3 - 2 * k); rr *= 1 - .115 * k + .03 * (1 - ds[0])
            flag = 0
            for n_, (a0, dist) in enumerate(split):
                cs = math.cos(a - a0)
                if cs > .02:
                    lim = dist * r / cs * (1 + .035 * noise.fractal(Vector((q.x * 55, q.y * 4, q.z * 55)) + off, 1., 2., 4))
                    if lim < rr: rr = lim; flag = n_ + 1
            ck.append(k); sp_.append(flag); v.append(tuple(d * rr + bend + Vector((0, y + (.010 * noise.noise(d * 3 + off) if j in (0, nseg) else 0), 0))))
    for j in range(nseg):
        for i in range(nr):
            q = (j * nr + i, j * nr + (i + 1) % nr, (j + 1) * nr + (i + 1) % nr, (j + 1) * nr + i); f.append(q[::-1]); mi.append(2 if sum(sp_[z] > 0 for z in q) >= 3 else 0)
    f.append(tuple(range(nr))); f.append(tuple(nseg * nr + i for i in range(nr))[::-1]); mi += [1, 1]
    o = mesh(name, v, f, mat, c); o.data.materials.append(end); o.data.materials.append(inner or mat); o.data.polygons.foreach_set("material_index", mi)
    o.data.polygons.foreach_set("use_smooth", [k != 1 for k in mi]); at = o.data.attributes.new("crack", "FLOAT", "POINT"); at.data.foreach_set("value", ck)
    o.matrix_world = Matrix.Translation((p0 + p1) / 2) @ (p1 - p0).to_track_quat("Y", "Z").to_matrix().to_4x4(); return o

_src = {}
def bbox(os):
    P = [o.matrix_world @ Vector(b) for o in os for b in o.bound_box]
    return Vector([min(p[i] for p in P) for i in range(3)]), Vector([max(p[i] for p in P) for i in range(3)])
def put(names, loc, rz=0., s=1., c="ROOM", tilt=(0, 0)):
    os = [D.objects[n] for n in ([names] if isinstance(names, str) else names)]
    lo, hi = bbox(os); org = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z)); s = (s,) * 3 if isinstance(s, (int, float)) else s
    X = Matrix.Translation(loc) @ Euler((tilt[0], tilt[1], rz)).to_matrix().to_4x4() @ Matrix.Diagonal((*s, 1)) @ Matrix.Translation(-org); r = []
    for o in os:
        n = D.objects.new("i_" + o.name, o.data); n.matrix_world = X @ o.matrix_world; link(n, c); r.append(n)
    return r

# ---------- 벽난로 석조 ----------
W2, OW, OT = 1.15, .55, .96       # 굴뚝 반폭, 개구부 반폭, 개구부 윗단
def courses(z0, z1, lo=.12, hi=.20):
    z = z0; out = []
    while z < z1 - .02:
        h = R.uniform(lo, hi); h = z1 - z if z1 - z - h < lo * .8 else h; out.append((z, h)); z += h
    return out
def row(x0, x1, z, h, y0=0., dep=.24, wlo=.16, whi=.42, last=[0]):
    x = x0
    while x < x1 - .01:
        w = R.uniform(wlo, whi); w = x1 - x if x1 - x - w < wlo * .75 else w
        g = .013; pr = R.uniform(-.014, .014)
        rock((w - g, dep, h - g), (CX + x + w / 2, y0 + dep / 2 + pr, z + h / 2), stone.m); x += w
for z, h in courses(0., OT, .13, .20):
    row(-W2, -OW, z, h, whi=.36); row(OW, W2, z, h, whi=.36)
rock((1.50, .27, .19), (CX, .12, OT + .095), stone.m, cuts=40, r=.02, amp=.009)          # 통돌 인방
row(-W2, -.75, OT, .19); row(.75, W2, OT, .19)
for z, h in courses(OT + .19, 2.5): row(-W2, W2, z, h)
for sx in (-1, 1):                                                        # 굴뚝 측면
    for z, h in courses(0., 2.5, .14, .22): rock((.2, WALL - .22, h - .013), (CX + sx * (W2 - .10), .24 + (WALL - .24) / 2, z + h / 2), stone.m, cuts=8)
box((CX - W2 + .012, .035, 0), (CX - OW - .024, .30, 2.5), mortar.m, bev=0); box((CX + OW + .024, .035, 0), (CX + W2 - .012, .30, 2.5), mortar.m, bev=0); box((CX - OW - .03, .035, OT + .02), (CX + OW + .03, .30, 2.5), mortar.m, bev=0)
# 화로 바닥돌
x = -1.22
while x < 1.21:
    w = R.uniform(.34, .52); w = 1.22 - x if 1.22 - x - w < .25 else w
    rock((w - .008, .60, HZ), (CX + x + w / 2, -.21, HZ / 2), hearth.m, cuts=26, r=.014, amp=.005, name="hearth"); x += w
# 화구 (벽돌 5면, 뒤로 좁아짐)
B, T = .58, .40
def quad(a, b, c_, d, n=70):
    a, b, c_, d = map(Vector, (a, b, c_, d))
    nn = (b - a).cross(d - a).normalized()
    return grid("fbx", lambda u, v: tuple(a.lerp(b, u).lerp(d.lerp(c_, u), v) + nn * noise.fractal(a.lerp(b, u).lerp(d.lerp(c_, u), v) * 9, 1, 2, 4) * .006), n, n, brick.m, "FIREBOX")
z0, z1 = HZ - .01, 1.55
quad((CX - T, B, z0), (CX + T, B, z0), (CX + T, B * .8, z1), (CX - T, B * .8, z1))
quad((CX - OW - .01, .02, z0), (CX - T, B, z0), (CX - T, B * .8, z1), (CX - OW - .01, .02, z1)); quad((CX + T, B, z0), (CX + OW + .01, .02, z0), (CX + OW + .01, .02, z1), (CX + T, B * .8, z1))
quad((CX - .62, .088, z0 + .006), (CX + .62, .088, z0 + .006), (CX + .45, B + .02, z0 + .008), (CX - .45, B + .02, z0 + .008))
box((CX - .7, -.0 + .28, 1.5), (CX + .7, .65, 1.56), iron.m, "FIREBOX", 0)
for q0, q1 in ((-1.12, -.575), (.575, 1.12)): box((CX + q0, .28, 0), (CX + q1, .70, 1.6), mortar.m, 'FIREBOX', 0)
box((CX - 1.12, .62, 0), (CX + 1.12, .72, 1.6), mortar.m, 'FIREBOX', 0)
# 재 + 숯
FY = .27                         # 불 중심 y
def ashf(u, v):
    x, y = (u - .5) * .98, (v - .5) * .46; q = 1 - min(1, (x / .47) ** 4 + (y / .22) ** 4)
    return (CX + x, FY + y, HZ + .002 + q * (.022 + .016 * noise.fractal(Vector((x * 9, y * 9, 3)), 1, 2, 5)))
grid("ash", ashf, 160, 80, ash.m, "FIREBOX")
for i in range(900):
    x = R.gauss(0, .21); y = R.gauss(0, .085)
    if abs(x) > .43 or abs(y) > .19: continue
    s = R.uniform(.007, .024) * (1 - abs(x))
    o = rock((s * R.uniform(1, 1.8), s * R.uniform(.9, 1.4), s * R.uniform(.8, 1.2)), (CX + x, FY + y, HZ + .024 + R.uniform(0, .03) * math.exp(-(x / .25) ** 2 - (y / .1) ** 2)), coal.m, "LOGS", cuts=5, r=.006, amp=.12 * s, freq=40, name="coal"); o.rotation_euler = [R.uniform(0, 6) for _ in range(3)]
O = Vector((CX, FY, HZ))
for i, (a, b, r) in enumerate(logs.LOGS): log(O + Vector(a), O + Vector(b), r, char.m, char.m, "LOGS", i + 1, nseg=300, nr=190, amp=.15, charred=True)
# 장작 받침쇠
def tube(pts, r, mat, c="ROOM", name="tube"):
    cu = D.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = r; cu.bevel_resolution = 6; sp = cu.splines.new("NURBS"); sp.points.add(len(pts) - 1); sp.use_endpoint_u = True; sp.order_u = 3
    for p, q in zip(sp.points, pts): p.co = (*q, 1)
    cu.materials.append(mat); return link(D.objects.new(name, cu), c)
for sx in (-.43, .43):
    x = CX + sx
    tube([(x, FY + .17, HZ + .045), (x, FY - .1, HZ + .045), (x, FY - .20, HZ + .045), (x, FY - .215, HZ + .06), (x, FY - .215, HZ + .30)], .011, iron.m, "LOGS")
    for e in (-1, 1): tube([(x, FY - .215, HZ + .075), (x + e * .03, FY - .22, HZ + .07), (x + e * .055, FY - .225, HZ + .03), (x + e * .075, FY - .23, HZ + .012)], .009, iron.m, "LOGS")
    bpy.ops.mesh.primitive_uv_sphere_add(radius=.026, segments=32, ring_count=16, location=(x, FY - .215, HZ + .32)); o = bpy.context.object
    for c in list(o.users_collection): c.objects.unlink(o)
    link(o, "LOGS"); o.data.materials.append(iron.m); o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
# 맨틀 (통나무 보) + 받침돌
MZ = 1.27
rock((2.52, .40, .135), (CX, -.075, MZ + .0675), beam.m, cuts=60, r=.012, amp=.007, freq=3, name="mantel")
for sx in (-.92, .92): rock((.15, .24, .19), (CX + sx, -.06, MZ - .10), beam.m, cuts=24, r=.008, amp=.004, name="corbel")
MT = MZ + .138

# ---------- 방 ----------
XL, XR, YB, ZT = -4.3, 4.3, -7., 2.6
WX0, WX1, WZ0, WZ1 = .38, 1.68, .62, 2.35       # 창 개구부
for a, b in (((XL, WALL, 0), (WX0, WALL + .12, ZT)), ((WX1, WALL, 0), (XR, WALL + .12, ZT)), ((WX0, WALL, 0), (WX1, WALL + .12, WZ0)), ((WX0, WALL, WZ1), (WX1, WALL + .12, ZT))): box(a, b, wall.m, bev=0, name="wall")
D.objects  # 굴뚝 뒤 벽은 화구와 겹치므로 개구부 뒤 벽 제거
for o in list(C["ROOM"].objects):
    if o.name.startswith("wall") and o.location.x < 0 and o.dimensions.x > 3: D.objects.remove(o)
box((XL, WALL, 0), (CX - .75, WALL + .12, ZT), wall.m, bev=0); box((CX + .75, WALL, 0), (WX0, WALL + .12, ZT), wall.m, bev=0)
box((XL, YB, -.1), (XR, WALL + .9, 0), floor.m, bev=0, name="floor")
for a, b in (((XL - .1, YB, 0), (XL, WALL + .1, ZT)), ((XR, YB, 0), (XR + .1, WALL + .1, ZT)), ((XL, YB - .1, 0), (XR, YB, ZT)), ((XL, YB, ZT), (XR, WALL + .9, ZT + .1))): box(a, b, wall.m, bev=0)
# 징두리 판벽
def wains(x0, x1, top=.80):
    y = WALL; box((x0, y - .022, 0), (x1, y, .14), trim.m); box((x0, y - .030, top - .05), (x1, y, top), trim.m, bev=.008); box((x0, y - .045, top), (x1, y, top + .018), trim.m, bev=.006)
    box((x0, y - .008, .1), (x1, y, top), panel.m, bev=0); n = max(1, round((x1 - x0) / .36)); w = (x1 - x0) / n
    for i in range(n + 1): box((x0 + i * w - .035, y - .022, .13), (x0 + i * w + .035, y - .002, top - .04), panel.m)
    for i in range(n): box((x0 + i * w + .06, y - .017, .19), (x0 + (i + 1) * w - .06, y - .004, top - .10), panel.m, bev=.010)
wains(XL, CX - W2); wains(CX + W2, WX0 - .06); wains(WX0 - .06, WX1 + .06, WZ0 - .06); wains(WX1 + .06, XR)
# 창틀
F = .055
for a, b in (((WX0 - .06, WALL - .025, WZ0), (WX0 + .02, WALL + .12, WZ1)), ((WX1 - .02, WALL - .025, WZ0), (WX1 + .06, WALL + .12, WZ1)), ((WX0 - .10, WALL - .10, WZ0 - .04), (WX1 + .10, WALL + .12, WZ0))): box(a, b, paint.m, bev=.008)
mx = (WX0 + WX1) / 2
for x in (WX0 + .045, mx, WX1 - .045): box((x - .028, WALL + .05, WZ0), (x + .028, WALL + .095, WZ1), paint.m)
for hx in ((WX0 + mx) / 2 + .01, (WX1 + mx) / 2 - .01): box((hx - .011, WALL + .058, WZ0), (hx + .011, WALL + .088, WZ1), paint.m, bev=.003)
for z in (WZ0 + .025, 1.06, 1.48, 1.90): box((WX0, WALL + .056, z - (.025 if z < .7 else .011)), (WX1, WALL + .09, z + (.025 if z < .7 else .011)), paint.m, bev=.003)
gl = D.materials.new("F_glass"); gl.use_nodes = True; t = gl.node_tree; t.nodes.clear(); o_ = t.nodes.new("ShaderNodeOutputMaterial"); mxs = t.nodes.new("ShaderNodeMixShader"); tr = t.nodes.new("ShaderNodeBsdfTransparent"); gs = t.nodes.new("ShaderNodeBsdfGlossy"); gs.inputs["Roughness"].default_value = .02; mxs.inputs[0].default_value = .035
t.links.new(tr.outputs[0], mxs.inputs[1]); t.links.new(gs.outputs[0], mxs.inputs[2]); t.links.new(mxs.outputs[0], o_.inputs[0])
mesh("glass", [(WX0, WALL + .072, WZ0), (WX1, WALL + .072, WZ0), (WX1, WALL + .072, WZ1), (WX0, WALL + .072, WZ1)], [(0, 1, 2, 3)], gl)
# 창틀 구석에 쌓인 눈
for hx0 in (WX0 + .07, (WX0 + mx) / 2 + .02, mx + .03, (WX1 + mx) / 2):
    for z in (WZ0 + .05, 1.071, 1.491): 
        w = .27; grid("sillsnow", lambda u, v, a=hx0, z=z: (a + u * w, WALL + .085 + v * .03, z - .004 + (.010 + .010 * noise.noise(Vector((a * 9 + u * 4, z * 7, 0)))) * math.sin(math.pi * min(1, v + .35)) * (1 + .8 * (2 * u - 1) ** 2) * min(1, 12 * u, 12 * (1 - u))), 30, 8, snow.m)
# 커튼
def curtain(x0, x1, seed, sgn):
    def f(u, v):
        z = .06 + v * 2.40; tie = math.exp(-((z - 1.02) / .42) ** 2); w = (x1 - x0) * (1 - .38 * tie); xx = (x0 if sgn < 0 else x1 - w) + u * w
        a = u * 2 * math.pi * 7 + 1.2 * noise.noise(Vector((u * 5, z * .7, seed)))
        fw = 1 - max(0., min(1., (z - .655) / .15)); fw = .070 * fw * fw * (3 - 2 * fw)      # 창턱 아래로는 앞으로 늘어뜨려 관통 방지
        return (xx + .012 * math.sin(a * 2 + 1), WALL - .115 - fw - .040 * math.sin(a) * (1 - .3 * tie) + .02 * noise.noise(Vector((u * 6, z * 1.6, seed + 4))), z)
    o = grid("curtain", f, 420, 200, curt.m, uv=lambda u, v: (u * (x1 - x0) * 2.4, v * 2.4)); md = o.modifiers.new("s", "SOLIDIFY"); md.thickness = .003
curtain(.02, .52, 1, -1); curtain(1.56, 2.08, 2, 1)
# 러그
def rugf(u, v):
    x, y = .55 + u * 2.6, -1.9 + v * 1.85; return (x, y, .012 + .006 * noise.fractal(Vector((x * 40, y * 40, 0)), 1, 2, 3))
grid("rug", rugf, 520, 370, rug.m)

# ---------- 소품 ----------
c3 = put("brass_candleholder_02", (CX - .72, -.10, MT), .25, .86); put("brass_candleholder_01", (CX + .62, -.12, MT), 0, .86); put("brass_candleholder_01", (CX + .80, -.05, MT), 1., .72)
put(["mantel_clock_01", "mantel_clock_01_glass"], (CX, -.08, MT), 0, 1.55)
put("brass_vase_03", (CX - 1.02, -.08, MT), 0, 1.25)
bk = sorted(o.name for o in AS.objects if o.name.startswith("book_encyclopedia"))
put(bk[:6], (CX + 1.04, -.03, MT), 0, .95)
put("horse_statue_01", (CX + .38, -.10, MT), .5, .95)
put(["fancy_picture_frame_02", "fancy_picture_frame_02_canvas"], (-.33, WALL - .035, 1.06), 0, .80)
put(["fancy_picture_frame_01", "fancy_picture_frame_01_canvas"], (-3.515, WALL - .01, 1.28), 0, .90)
# 장작더미 (왼쪽)
seed = 20
for r_, n in enumerate((4, 4, 3, 3, 2)):
    for i in range(n):
        rr = R.uniform(.062, .078); x = -3.55 + i * .155 + (r_ % 2) * .075; z = .075 + r_ * .132
        log((x + R.uniform(-.01, .01), .0 + R.uniform(-.03, .03), z), (x, WALL - .03, z), rr * (1.12 if (sp := R.random()) < .55 else 1), bark.m, endg.m, "ROOM", seed, 40, 110, .10, split=() if sp > .55 else [(R.uniform(0, 6.28), R.uniform(.15, .45))] if sp > .30 else [((q0 := R.uniform(0, 6.28)), R.uniform(.2, .4)), (q0 + 1.65, R.uniform(.2, .4))], inner=splitw.m); seed += 1
# 바구니 + 장작
put("wicker_basket_01", (-.33, .10, 0), .15, 1.35)
for k, (a, b) in enumerate((((-.52, .06, .13), (-.14, .02, .15)), ((-.50, .16, .14), (-.13, .17, .13)), ((-.47, .06, .22), (-.18, .16, .24)))): log(a, b, .050, bark.m, endg.m, "ROOM", 60 + k, 60, 110, .10, split=[(1.2 + k * 2.1, .3)], inner=splitw.m)
# 안락의자, 테이블, 램프, 찻잔
put("ArmChair_01", (2.14, -.28, .015), math.radians(-42), 1.0)
TX, TY = 1.16, -.12; put(["round_wooden_table_01", "round_wooden_table_01_bolts"], (TX, TY, .012), .4, (.42, .42, .56))
TZ = .012 + .56
lamp = put(["vintage_oil_lamp", "vintage_oil_lamp_glass", "vintage_oil_lamp_flame"], (TX - .10, TY + .08, TZ), 0, .80)
put("tea_set_01_saucer_circular_03", (TX + .13, TY - .10, TZ), 0, 1.); put("tea_set_01_cup_small_01", (TX + .13, TY - .10, TZ + .012), 2.4, 1.)
put(bk[8], (TX - .10, TY - .15, TZ + .018), .3, 1., tilt=(0, math.pi / 2))
# 트리
tr_ = put("fir_sapling_medium_a_LOD0", (3.12, -.02, .16), .6, (.25, .25, .25))[0]
put("fir_sapling_medium_c_LOD0", (3.12, -.02, .10), 2.4, (.31, .31, .24)); put("fir_sapling_medium_b_LOD0", (3.12, -.02, .16), 4.1, (.27, .27, .27)); put("wicker_basket_01", (3.12, -.02, .0), .3, 1.7)
co = np.empty(len(tr_.data.vertices) * 3); tr_.data.vertices.foreach_get("co", co); co = co.reshape(-1, 3); MW = np.array(tr_.matrix_world); wp = co @ MW[:3, :3].T + MW[:3, 3]
h = wp[:, 2]; rad = np.hypot(wp[:, 0] - 3.12, wp[:, 1] + .02); bins = ((h - .3) / .06).astype(int); outer = np.zeros(len(h), bool)
for b in range(33):
    i = np.where(bins == b)[0]
    if len(i) > 50: outer[i[rad[i] > np.percentile(rad[i], 72)]] = True
cand = wp[outer & (wp[:, 1] < .15)]; rng = np.random.default_rng(3); sel = []
for p in cand[rng.permutation(len(cand))[:20000]]:
    if all(np.sum((p - q) ** 2) > .085 ** 2 for q in sel): sel.append(p)
    if len(sel) > 190: break
def emis(name, col, st):
    m = D.materials.new("F_" + name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.1, .1, .1, 1); b.inputs["Emission Color"].default_value = (*col, 1); b.inputs["Emission Strength"].default_value = st; return m
fl = [emis("fairyA", (1, .40, .085), 5.5), emis("fairyB", (1, .44, .11), 5.5)]
balls = [M("ballR", None, tint=(.45, .012, .012), rough=.12), M("ballG", None, tint=(.75, .46, .15), rough=.18)]
for b in balls: b.b.inputs["Metallic"].default_value = .9
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16); sp0 = bpy.context.object; sm = sp0.data; D.objects.remove(sp0); sm.polygons.foreach_set("use_smooth", [True] * len(sm.polygons))
sph = {}
def sphere(mat, p, s, c="ROOM"):
    if mat.name not in sph: q = sm.copy(); q.materials.clear(); q.materials.append(mat); sph[mat.name] = q
    o = link(D.objects.new("sph", sph[mat.name]), c); o.location = p; o.scale = (s,) * 3; return o
for i, p in enumerate(sel):
    if i % 5 == 4: sphere(balls[i // 5 % 2].m, p - np.array([0, .01, .03]), rng.uniform(.020, .029))
    else: sphere(fl[i % 2], p, .0050)
# 선물 상자
def gift(p, s, rz, col, rib):
    a = M("gift", None, tint=col, rough=.45); b = M("rib", None, tint=rib, rough=.3); L = []
    L.append(box((-s[0] / 2, -s[1] / 2, 0), (s[0] / 2, s[1] / 2, s[2]), a.m)); L.append(box((-.014, -s[1] / 2 - .0015, -.0), (.014, s[1] / 2 + .0015, s[2] + .0015), b.m, bev=.001)); L.append(box((-s[0] / 2 - .0015, -.014, -.0), (s[0] / 2 + .0015, .014, s[2] + .0015), b.m, bev=.001))
    for k in (-1, 1): L.append(tube([(0, 0, s[2]), (k * .03, .01, s[2] + .035), (k * .065, .0, s[2] + .03), (k * .05, -.012, s[2] + .008), (0, 0, s[2] + .004)], .006, b.m))
    X = Matrix.Translation(p) @ Matrix.Rotation(rz, 4, "Z")
    for o in L: o.matrix_world = X @ Matrix.Translation(o.location)
gift((2.78, -.36, .016), (.24, .18, .15), .3, (.30, .02, .02), (.75, .55, .25)); gift((3.12, -.46, 0), (.30, .22, .11), -.15, (.03, .10, .06), (.6, .04, .03)); gift((3.44, -.38, 0), (.19, .19, .19), .5, (.55, .46, .34), (.35, .02, .02))

# ---------- 바깥 설경 ----------
def sstep(a, b, x): t = max(0., min(1., (x - a) / (b - a))); return t * t * (3 - 2 * t)
CABX, CABY = 13.2, 86.
def gz(x, y):
    z = -.55 - 5.0 * sstep(3, 45, y) + 1.6 * sstep(70, 125, y) + (.25 + .9 * sstep(8, 60, y)) * noise.fractal(Vector((x * .07, y * .07, 2)), 1, 2, 4)
    k = math.exp(-((x - CABX) / 6) ** 2 - ((y - CABY) / 7) ** 2); return z * (1 - k) + (-4.05) * k
def ground(u, v):
    y = .7 + (v ** 2.) * 150; x = (.18 + (u - .5) * .75) * (y + 5.4) + (u - .5) * 6; return (x, y, gz(x, y) + .05 * noise.fractal(Vector((x * 1.3, y * 1.3, 0)), 1, 2, 3))
hz = snow.n.new("ShaderNodeCameraData")
def haze(m, d0=150., col=(.017, .035, .088)):
    """거리 안개: cool 패스에서만 켜지는 발광으로 근사"""
    t = m.node_tree; o = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL"); src = o.inputs[0].links[0].from_socket; cd = t.nodes.new("ShaderNodeCameraData"); dv = t.nodes.new("ShaderNodeMath"); dv.operation = "DIVIDE"; dv.inputs[1].default_value = -d0
    ex = t.nodes.new("ShaderNodeMath"); ex.operation = "EXPONENT"; t.links.new(cd.outputs["View Distance"], dv.inputs[0]); t.links.new(dv.outputs[0], ex.inputs[0]); em = t.nodes.new("ShaderNodeEmission"); em.name = "G_cool"; em.inputs[0].default_value = (*col, 1)
    mx_ = t.nodes.new("ShaderNodeMixShader"); t.links.new(ex.outputs[0], mx_.inputs[0]); t.links.new(em.outputs[0], mx_.inputs[1]); t.links.new(src, mx_.inputs[2]); return t, mx_, o
osnow = snow.m.copy(); osnow.name = "F_outsnow"; t, mx_, o = haze(osnow); t.links.new(mx_.outputs[0], o.inputs[0])
grid("ground", ground, 260, 260, osnow, "OUT")
def ridge(y0, hgt, sd, dep):
    def f(u, v):
        x = (.18 + (u - .5) * .62) * (y0 + dep * v); q = Vector((x * .016 + sd, v * 1.7, sd)); n = 1 - abs(noise.fractal(q, .95, 2.1, 7)) * 1.5; pk = .55 + .45 * noise.noise(Vector((x * .011 + sd * 3, 0, 5)))
        return (x, y0 + dep * v, -6 + hgt * sstep(0, 1, v) * max(.05, n) * pk * 1.35 + .9 * noise.fractal(Vector((x * .12, v * 9, sd)), .9, 2, 5))
    return f
mtn = D.materials.new("F_mountain"); mtn.use_nodes = True; t = mtn.node_tree; mb = t.nodes["Principled BSDF"]; mb.inputs["Roughness"].default_value = .95
g_ = t.nodes.new("ShaderNodeNewGeometry"); sx_ = t.nodes.new("ShaderNodeSeparateXYZ"); t.links.new(g_.outputs["Normal"], sx_.inputs[0]); tn = t.nodes.new("ShaderNodeTexNoise"); tn.inputs["Scale"].default_value = .35; tn.inputs["Detail"].default_value = 8; t.links.new(g_.outputs["Position"], tn.inputs["Vector"])
ad = t.nodes.new("ShaderNodeMath"); ad.operation = "MULTIPLY_ADD"; ad.inputs[1].default_value = .5; t.links.new(tn.outputs[0], ad.inputs[0]); t.links.new(sx_.outputs[2], ad.inputs[2]); mr = t.nodes.new("ShaderNodeMapRange"); mr.inputs[1].default_value = .86; mr.inputs[2].default_value = 1.06; t.links.new(ad.outputs[0], mr.inputs[0])
mc = t.nodes.new("ShaderNodeMix"); mc.data_type = "RGBA"; mc.inputs[6].default_value = (.035, .045, .065, 1); mc.inputs[7].default_value = (.80, .87, 1, 1); t.links.new(mr.outputs[0], mc.inputs[0]); t.links.new(mc.outputs[2], mb.inputs["Base Color"]); t, mx_, o = haze(mtn, 330.); t.links.new(mx_.outputs[0], o.inputs[0])
grid("ridgeB", ridge(210, 40, 3.7, 130), 700, 160, mtn, "OUT"); grid("ridgeA", ridge(150, 19, 9.1, 60), 700, 120, mtn, "OUT")
# 오두막
def cabin(x, y, rz, s=1.):
    wood = M("cabwood", "dark_wooden_planks", .5, (.75, .5, .34), .8, 1., rot=(math.pi / 2, 0, 0), bump=.6); lit = D.materials.new("F_cablit"); lit.use_nodes = True; tt = lit.node_tree; tt.nodes.clear(); e = tt.nodes.new("ShaderNodeEmission"); e.name = "G_cool"; e.inputs[0].default_value = (1, .47, .13, 1); e.inputs[1].default_value = 5.5; oo = tt.nodes.new("ShaderNodeOutputMaterial"); tt.links.new(e.outputs[0], oo.inputs[0])
    z0 = gz(x, y) - .15; X = Matrix.Translation((x, y, z0)) @ Matrix.Rotation(rz, 4, "Z") @ Matrix.Scale(s, 4); P = []
    P.append(box((-2.6, -1.8, 0), (2.6, 1.8, 2.3), wood.m, "OUT", 0))
    for sg in (-1, 1): P.append(mesh("gable", [(sg * 2.6, -1.8, 2.3), (sg * 2.6, 1.8, 2.3), (sg * 2.6, 0, 3.75)], [(0, 1, 2)], wood.m, "OUT"))
    def roof(u, v):
        a = (v - .5) * 2; q = abs(a); return ((u - .5) * 6.2, a * 2.35, 3.95 - 1.95 * q + .28 * math.exp(-(a / .25) ** 2) * 0 + .20 * (1 - q ** 6) + .05 * noise.noise(Vector((u * 7, v * 5, 0))))
    P.append(grid("roofsnow", roof, 60, 40, osnow, "OUT")); P.append(grid("roofbot", lambda u, v: ((u - .5) * 6.2, (v - .5) * 4.7, 3.82 - 1.95 * abs((v - .5) * 2)), 4, 20, wood.m, "OUT", smooth=False))
    P.append(box((1.1, .3, 2.6), (1.75, .95, 4.75), mortar.m, "OUT", 0)); P.append(box((1.02, .22, 4.72), (1.83, 1.03, 4.92), osnow, "OUT", .05))
    for wx in (-1.75, .55, 1.7): P.append(box((wx - .36, -1.84, .95), (wx + .36, -1.79, 1.75), lit, "OUT", 0)); P.append(box((wx - .025, -1.87, .95), (wx + .025, -1.84, 1.75), wood.m, "OUT", 0)); P.append(box((wx - .36, -1.87, 1.33), (wx + .36, -1.84, 1.37), wood.m, "OUT", 0)); P.append(box((wx - .45, -1.95, .84), (wx + .45, -1.79, .95), osnow, "OUT", .02))
    P.append(box((-.75, -1.85, 0), (.05, -1.79, 1.85), paint.m, "OUT", 0)); w_ = D.lights.new("cabglow", "POINT"); w_.energy = 260; w_.color = (1, .5, .16); w_.shadow_soft_size = .5; wo = link(D.objects.new("cabglow", w_), "LIGHTS"); wo["grp"] = "cool"; wo.visible_camera = False
    for q in P: q.matrix_world = X @ Matrix.Translation(q.location)
    wo.location = X @ Vector((-.3, -3.6, 1.5))
cabin(CABX, CABY, .28)
nd = D.materials["fir_sapling_medium_twigs"]; ftw = {}
def snowy(mat):
    if mat.name in ftw: return ftw[mat.name]
    m = mat.copy(); m.name = "F_snowy_" + mat.name; t = m.node_tree; out = next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL"); src = out.inputs[0].links[0].from_socket
    b = t.nodes.new("ShaderNodeBsdfDiffuse"); b.inputs[0].default_value = (.85, .9, 1, 1); tp = t.nodes.new("ShaderNodeBsdfTransparent"); mxx = t.nodes.new("ShaderNodeMixShader"); g = t.nodes.new("ShaderNodeNewGeometry"); s = t.nodes.new("ShaderNodeSeparateXYZ"); r = t.nodes.new("ShaderNodeMapRange"); r.inputs[1].default_value = .25; r.inputs[2].default_value = .8; r.inputs[4].default_value = .75
    t.links.new(g.outputs["Normal"], s.inputs[0]); t.links.new(s.outputs[2], r.inputs[0])
    pr = next((n for n in t.nodes if n.type == "BSDF_PRINCIPLED"), None); al = pr.inputs["Alpha"] if pr else None; f = r.outputs[0]
    if al and al.is_linked: mm = t.nodes.new("ShaderNodeMath"); mm.operation = "MULTIPLY"; t.links.new(f, mm.inputs[0]); t.links.new(al.links[0].from_socket, mm.inputs[1]); f = mm.outputs[0]
    t.links.new(f, mxx.inputs[0]); t.links.new(src, mxx.inputs[1]); t.links.new(b.outputs[0], mxx.inputs[2]); t.links.new(mxx.outputs[0], out.inputs[0]); _, mz, oz = haze(m); t.links.new(mz.outputs[0], oz.inputs[0]); ftw[mat.name] = m; return m
sd = {}
def fir(n, p, rz, s):
    if n not in sd:
        q = D.objects[n].data.copy(); 
        for i, m in enumerate(q.materials): q.materials[i] = snowy(m)
        sd[n] = q
    o = put(n, p, rz, s, "OUT")[0]; o.data = sd[n]
fir("fir_sapling_medium_b_LOD0", (.05, 6.2, -.9), 1., .46); fir("fir_sapling_medium_a_LOD0", (4.75, 8.6, -1.6), 2.2, .60); fir("fir_sapling_medium_c_LOD0", (1.2, 16., -3.6), .4, .62); fir("fir_sapling_medium_a_LOD0", (7.4, 19., -4.2), 5., .72)
rt = random.Random(12); placed = []
for i in range(4000):
    if len(placed) >= 125: break
    y = rt.uniform(34, 138); sl = rt.uniform(.02, .34); x = sl * (y + 5.4)
    cx_ = CABX / (CABY + 5.4)                                            # 오두막 앞은 비워 둔다
    if abs(sl - cx_) < .040 and y < CABY + 5: continue
    if abs(sl - cx_) < .10 and 58 < y < CABY - 4 and rt.random() < .8: continue
    if any((x - a) ** 2 + (y - b) ** 2 < 3.0 ** 2 for a, b in placed): continue
    placed.append((x, y)); fir(f"fir_sapling_medium_{'abc'[i % 3]}_LOD0", (x, y, gz(x, y) - .1), rt.uniform(0, 6.28), rt.uniform(.55, 1.05))

# ---------- 조명 (패스별) ----------
def light(n, kind, loc, e, col, r=.05, grp=""):
    l = D.lights.new(n, kind); l.energy = e; l.color = col
    if kind == "POINT": l.shadow_soft_size = r
    o = link(D.objects.new(n, l), "LIGHTS"); o.location = loc; o.visible_camera = False; o["grp"] = grp; return o
FC = (1., .40, .115)
for i, (x, z, e) in enumerate(((-.24, .30, 26), (.02, .36, 30), (.25, .30, 26), (.0, .62, 34))): light(f"fire{i}", "POINT", (CX + x, FY - .06, HZ + z), e, FC, .085, f"fire{i}")
sp_ = light("spill", "AREA", (CX + .5, -2.6, 1.0), 26, (1., .43, .15), grp="spill"); sp_.data.size = 1.6; sp_.rotation_euler = Vector((.25, 2.6, -.15)).to_track_quat("-Z", "Y").to_euler()
s2_ = light("spill2", "AREA", (CX + .75, -1.15, .75), 15, (1., .40, .12), grp="spill"); s2_.data.size = .7; s2_.rotation_euler = Vector((2.6, .75, .05)).to_track_quat("-Z", "Y").to_euler(); s2_.data.spread = math.radians(110)
PC = (1., .52, .20)
for o in C["ROOM"].objects:
    o["grp"] = ""
def flames(objs, grp, e):
    for o in objs:
        idx = [i for i, s in enumerate(o.material_slots) if s.material and "flame" in s.material.name.lower()]; q = [p for p in o.data.polygons if p.material_index in idx]
        if not q: continue
        ps = [o.matrix_world @ p.center for p in q]; cl = []
        for p in ps:
            for c in cl:
                if (c[0] - p).length < .05: c[1].append(p); break
            else: cl.append([p, [p]])
        for c in cl: light(grp, "POINT", sum(c[1], Vector()) / len(c[1]) + Vector((0, 0, .008)), e, PC, .010, grp)
        o["grp"] = grp
flames([o for o in C["ROOM"].objects if "candleholder" in o.name], "candle", 1.1); flames([o for o in C["ROOM"].objects if "oil_lamp_flame" in o.name], "lamp", 7.)
light("lampglow", "POINT", (TX - .10, TY + .02, TZ + .60), 7, PC, .06, "lamp")
light("treeA", "POINT", (3.0, -.55, 1.1), 4, (1, .5, .18), .35, "treeA"); light("treeB", "POINT", (3.1, -.5, .6), 4, (1, .5, .18), .35, "treeB")
moon = light("moon", "SUN", (0, 0, 5), 1.5, (.42, .60, 1.), grp="cool"); moon.data.angle = .03; moon.rotation_euler = Vector((.95, .32, -.62)).to_track_quat("-Z", "Y").to_euler()
fill = light("fill", "AREA", (.3, -4.5, 2.4), 9, (1., .72, .48), grp="cool"); fill.data.size = 4; fill.rotation_euler = Vector((0, 4.5, -1.7)).to_track_quat("-Z", "Y").to_euler()
w = S.world or D.worlds.new("w"); S.world = w; w.use_nodes = True; bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
for l in list(bg.inputs[0].links): w.node_tree.links.remove(l)
tcw = w.node_tree.nodes.new("ShaderNodeTexCoord"); sxw = w.node_tree.nodes.new("ShaderNodeSeparateXYZ"); rw = w.node_tree.nodes.new("ShaderNodeValToRGB"); w.node_tree.links.new(tcw.outputs["Generated"], sxw.inputs[0]); w.node_tree.links.new(sxw.outputs[2], rw.inputs[0]); cl = w.node_tree.nodes.new("ShaderNodeTexNoise"); cl.inputs["Scale"].default_value = 3.2; cl.inputs["Detail"].default_value = 6; cm_ = w.node_tree.nodes.new("ShaderNodeMapping"); cm_.inputs["Scale"].default_value = (1, 1, 4.5); w.node_tree.links.new(tcw.outputs["Generated"], cm_.inputs[0]); w.node_tree.links.new(cm_.outputs[0], cl.inputs["Vector"])
cr_ = w.node_tree.nodes.new("ShaderNodeMapRange"); cr_.inputs[1].default_value = .36; cr_.inputs[2].default_value = .66; cr_.inputs[3].default_value = .55; cr_.inputs[4].default_value = 1.45; w.node_tree.links.new(cl.outputs[0], cr_.inputs[0]); cv_ = w.node_tree.nodes.new("ShaderNodeVectorMath"); cv_.operation = "SCALE"; w.node_tree.links.new(rw.outputs[0], cv_.inputs[0]); w.node_tree.links.new(cr_.outputs[0], cv_.inputs["Scale"]); w.node_tree.links.new(cv_.outputs[0], bg.inputs[0])
rw.color_ramp.elements[0].position = 0; rw.color_ramp.elements[0].color = (.13, .215, .41, 1); rw.color_ramp.elements[1].position = .5; rw.color_ramp.elements[1].color = (.030, .066, .19, 1); q_ = rw.color_ramp.elements.new(.11); q_.color = (.065, .125, .30, 1); bg.inputs[1].default_value = .40

for o in C["LIGHTS"].objects:
    if o.name.split(".")[0] in ("lampglow", "treeA", "treeB", "fill", "spill", "spill2", "lamp"): o.visible_glossy = False
# ---------- 카메라: 두 모니터를 한 투영으로 ----------
VW, VZ, CDIST, CZ = 7.2, .80, 5.4, 1.25
cam = D.cameras.get("CAM") or D.cameras.new("CAM"); co_ = D.objects.new("CAM", cam); link(co_, "LIGHTS"); co_["grp"] = "cam"
co_.location = (0, -CDIST, CZ); co_.rotation_euler = (math.pi / 2, 0, 0); cam.sensor_width = 36; cam.lens = 36 * CDIST / VW; cam.shift_y = (VZ - CZ) / VW; cam.shift_x = 0; cam.clip_end = 900
S.camera = co_; r = S.render; r.engine = "CYCLES"; r.resolution_x, r.resolution_y, r.resolution_percentage = 5120, 1440, 100
S.cycles.device = "GPU"; S.cycles.use_denoising = True; S.cycles.denoiser = "OPENIMAGEDENOISE"; S.cycles.max_bounces = 8; S.cycles.transparent_max_bounces = 24; S.cycles.sample_clamp_indirect = 8; S.cycles.caustics_reflective = S.cycles.caustics_refractive = False
S.view_settings.view_transform = "AgX"; S.view_settings.look = "None"; S.view_settings.exposure = 0
bpy.ops.wm.save_as_mainfile(filepath=os.environ.get("SCENE_OUT", os.path.join(ROOT, "work", "scene.blend")), compress=True)
print("objects", {k: len(c.objects) for k, c in C.items()}, "imgs", imgs("castle_brick_07"))
