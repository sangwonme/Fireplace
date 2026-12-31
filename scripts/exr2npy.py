"""EXR → npy (Blender 로 읽기). blender -b --factory-startup -P exr2npy.py -- DIR OUT  [START STEP]"""
import bpy, sys, os, glob, numpy as np
a=sys.argv[sys.argv.index('--')+1:]; os.makedirs(a[1],exist_ok=True); L=sorted(glob.glob(a[0]+'/*.exr'))
if len(a)>2: L=L[int(a[2])::int(a[3])]
for f in L:
    im=bpy.data.images.load(f); im.colorspace_settings.name='Linear Rec.709'; w,h=im.size; o=np.empty(w*h*im.channels,np.float32); im.pixels.foreach_get(o)
    np.save(a[1]+'/'+os.path.basename(f)[:-4]+'.npy',o.reshape(h,w,im.channels)[::-1,:,:3].astype(np.float16)); bpy.data.images.remove(im)
print('CONV',len(L))
