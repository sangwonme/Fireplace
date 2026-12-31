import bpy
p=bpy.context.preferences.addons['cycles'].preferences
p.compute_device_type='OPTIX'; p.get_devices()
for d in p.devices: d.use=(d.type=='OPTIX')
bpy.context.scene.blendermcp_use_polyhaven=True
print(bpy.app.version_string,[(d.name,d.type,d.use) for d in p.devices])
print([a for a in bpy.context.preferences.addons.keys()])
try:
    import openvdb; print('openvdb',openvdb.__file__)
except Exception as e: print(e)
import numpy; print(numpy.__version__)
