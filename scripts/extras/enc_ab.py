import subprocess, numpy as np, os
from concurrent.futures import ThreadPoolExecutor
W,H,N,K=2560,1440,100,50; x=np.memmap("raw.f32",np.float32,"r",shape=(N,H,W)); rng=np.random.default_rng(1)
tp=((rng.random((H,W))+rng.random((H,W))-1)*1.1).astype(np.float32); rp=(rng.random((H,W))-.5).astype(np.float32)
G="keyint=50:min-keyint=50:scenecut=0:mbtree=0:qcomp=0.8:deblock=-1,-1:"; cur=G+"ipratio=1.0:pbratio=1.0:aq-mode=3:aq-strength=1.0"
gr=G+"ipratio=1.0:pbratio=1.0:aq-mode=3:aq-strength=0.8:deadzone-inter=6:deadzone-intra=6:no-dct-decimate=1:no-fast-pskip=1:trellis=0"
V={"A 현재(TPDF1.1)":(tp,cur,14),"B RPDF0.5":(rp,cur,14),"C RPDF0.5+grain":(rp,gr,14),"D RPDF0.5+grain crf11":(rp,gr,11)}
def run(k):
    d,p,crf=V[k]; f=f"ab_{k[0]}.mp4"; e=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","gray","-s",f"{W}x{H}","-r","60","-i","-","-vf","format=yuv420p","-c:v","libx264","-preset","medium","-crf",str(crf),"-threads","3","-x264-params",p,f],stdin=subprocess.PIPE)
    for i in range(N): e.stdin.write(np.clip(np.round(x[i]+d),0,255).astype(np.uint8).tobytes())
    e.stdin.close(); e.wait(); r=np.frombuffer(subprocess.run(["ffmpeg","-loglevel","error","-i",f,"-vf",f"select='between(n,{K-6},{K+5})'","-fps_mode","passthrough","-pix_fmt","gray","-f","rawvideo","-"],capture_output=True).stdout,np.uint8).reshape(-1,H,W).astype(np.float32)
    q=[np.abs(r[i+1]-r[i]).mean() for i in range(11)]; lo=[np.abs((r[i+1]-r[i]).reshape(90,16,160,16).mean((1,3))).mean() for i in range(11)]; w=r[:,300:700,1300:1700]; ww=[np.abs(w[i+1]-w[i]).mean() for i in range(11)]
    return f"{k:24s} 키프레임 {q[5]:.3f} / 평소 {np.mean(q[:5]+q[6:]):.3f} | 저주파 {lo[5]:.3f} / {np.mean(lo[:5]+lo[6:]):.3f} | 어두운 벽 {ww[5]:.3f} / {np.mean(ww[:5]+ww[6:]):.3f} | {os.path.getsize(f)*8*60/N/1e6:.0f} Mbps"
s=np.abs(np.diff(x[K-6:K+6],axis=0)).mean((1,2)); print("원본(디더 전) 프레임 차이",s.round(3))
with ThreadPoolExecutor(4) as ex: print("\n".join(ex.map(run,V)))
