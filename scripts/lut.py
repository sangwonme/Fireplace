import bpy, os, numpy as np
WORK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work')
N=65; LO,HI=-12.,8.
S=bpy.context.scene; S.view_settings.view_transform='AgX'; S.view_settings.look='AgX - Medium High Contrast'; S.view_settings.exposure=0; S.view_settings.gamma=1; S.display_settings.display_device='sRGB'
s=2.**(LO+(HI-LO)*np.arange(N)/(N-1)); s[0]=0
b,g,r=np.meshgrid(s,s,s,indexing='ij'); px=np.stack([r,g,b,np.ones_like(r)],-1).reshape(-1,4).astype(np.float32)
im=bpy.data.images.new('L',N*N,N,float_buffer=True,alpha=False); im.colorspace_settings.name='Linear Rec.709'; im.pixels.foreach_set(px.ravel())
st=S.render.image_settings; st.file_format='PNG'; st.color_depth='16'; st.color_mode='RGB'; im.save_render(os.path.join(WORK, 'lut.png'),scene=S)
k=bpy.data.images.load(os.path.join(WORK, 'lut.png')); k.colorspace_settings.name='Non-Color'; o=np.empty(N**3*4,np.float32); k.pixels.foreach_get(o); np.save(os.path.join(WORK, 'lut.npy'),o.reshape(N,N,N,4)[...,:3]); print('LUT',k.size[:],o.min(),o.max(),o.reshape(N,N,N,4)[40,40,40])
