import subprocess, numpy as np, sys
def fr(p, L):
    sel = "+".join(f"eq(n,{i})" for i in L)
    r = subprocess.run(["ffmpeg","-loglevel","error","-i",p,"-vf",f"select='{sel}'","-fps_mode","passthrough","-pix_fmt","gray","-f","rawvideo","-"],capture_output=True).stdout
    return dict(zip(sorted(L), np.frombuffer(r,np.uint8).reshape(-1,1440,2560).astype(np.float32)))
def low(x): return x.reshape(90,16,160,16).mean((1,3))
def m(a,b): return f"abs {np.abs(a-b).mean():.3f}  저주파 {np.abs(low(a)-low(b)).mean():.3f}  저주파최대 {np.abs(low(a)-low(b)).max():.2f}  평균밝기변화 {(a-b).mean():+.3f}"
for n in sys.argv[1:]:
    p=f"output/fireplace_dual_{n}_2560x1440.mp4"
    k=[int(l) for l in subprocess.run(f'ffprobe -v error -select_streams v -show_entries packet=flags -of csv=p=0 "{p}"',capture_output=True,text=True,shell=True).stdout.split() and [i for i,l in enumerate(subprocess.run(f'ffprobe -v error -select_streams v -show_entries packet=flags -of csv=p=0 "{p}"',capture_output=True,text=True,shell=True).stdout.split()) if l.startswith("K")]]
    print(n,"키프레임",k); mid=[q for q in k if q>0][:2]; L={0,1,2,899,898,897,400,401}|{q for z in mid for q in(z-1,z,z+1)}; F=fr(p,L)
    print("  이음매 899→0 ",m(F[0],F[899])); print("  일반 898→899 ",m(F[899],F[898])); print("  일반 0→1     ",m(F[1],F[0])); print("  일반 400→401 ",m(F[401],F[400]))
    for z in mid: print(f"  키프레임 {z-1}→{z}",m(F[z],F[z-1]))
