import bpy
from mathutils import Vector
for o in sorted(bpy.data.objects,key=lambda o:o.name):
    if o.type!='MESH' or 'wdg' in o.name: continue
    c=[o.matrix_world@Vector(b) for b in o.bound_box]
    lo=[round(min(p[i] for p in c),2) for i in range(3)]; hi=[round(max(p[i] for p in c),2) for i in range(3)]
    if 'book' in o.name and not o.name.endswith(('01','05')): continue
    print(o.name,lo,hi,len(o.data.polygons),[m.name for m in o.data.materials][:4], o.parent.name if o.parent else '')
print([m.name for m in bpy.data.materials])
