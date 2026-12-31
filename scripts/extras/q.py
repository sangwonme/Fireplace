import bpy
c=bpy.context.scene.cycles
print([ (k,getattr(c,k)) for k in dir(c) if 'volume' in k])
v=bpy.data.volumes.new('t'); print([ (k,getattr(v.render,k)) for k in dir(v.render) if k[0]!='_']); bpy.data.volumes.remove(v)
print([x.name for x in bpy.types.ColorManagedViewSettings.bl_rna.properties['view_transform'].enum_items])
