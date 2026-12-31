"""합성: Σ(광원 패스 × 시간 가중치) + 불꽃 + 눈 → 글레어 → AgX → 인코딩.
python comp.py STATIC FIRE SNOW OUT [--still f0,f1..]"""
import sys, os, subprocess, argparse, math, numpy as np, torch, torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("static", "fire", "snow", "out")]; ap.add_argument("--still"); ap.add_argument("--n", type=int, default=0); ap.add_argument("--raw"); ap.add_argument("--exp", type=float, default=1.3); ap.add_argument("--fgain", type=float, default=1.0); ap.add_argument("--tm", default="film"); ap.add_argument("--con", type=float, default=1.12); ap.add_argument("--sat", type=float, default=1.05); ap.add_argument("--hue", type=float, default=.7); ap.add_argument("--fire", type=float, default=.55, dest="fl"); ap.add_argument("--spill", type=float, default=1.6); a = ap.parse_args()
torch.set_grad_enabled(False); dev = os.environ.get("DEV", "cuda"); W, H, N, FPS = 5120, 1440, 900, 60; TL = 15.
FX, FY, FW, FH = 820, 540, 920, 700; SX, SY, SW, SH = 2780, 0, 940, 860
def rd(args, w, h, n=1):
    r = subprocess.run(["ffmpeg", "-loglevel", "error", *args, "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-"], capture_output=True); assert not r.stderr or r.stdout, r.stderr
    x = np.frombuffer(r.stdout, np.float32).reshape(-1, 3, h, w); assert len(x) == n, (args, x.shape); return x[:, [2, 0, 1]]
GAIN = dict(cool=1.25, candle=1.0, lamp=1.5, treeA=1.45, treeB=1.45, fire0=a.fl, fire1=a.fl, fire2=a.fl, fire3=a.fl * .9, spill=a.spill, ember0=.9, ember1=.9, ember2=.9)
B = {k: torch.from_numpy(rd(["-i", f"{a.static}/{k}.exr", "-vf", f"scale={W}:{H}"], W, H)[0].copy()).to(dev).half() for k in GAIN}
lut = torch.from_numpy(np.load(f"{ROOT}/work/lut.npy")).to(dev).permute(3, 0, 1, 2)[None].float()
def film(x, white=6.):
    """채널별 필름 커브: 밝아질수록 주황→노랑→흰색. 장면 선형에서 대비를 준 뒤 압축."""
    l = (x * torch.tensor([.2126, .7152, .0722], device=dev).view(1, 3, 1, 1)).sum(1, keepdim=True); x = (l + (x - l) * a.sat).clamp(min=0) * .98 + x.mean(1, keepdim=True) * .02
    x = .18 * (x / .18) ** a.con; f = lambda v: v * (1 + v / white ** 2) / (1 + v) * 1.03
    m = x.amax(1, keepdim=True).clamp(min=1e-6); h = x / m * f(m); wh = a.hue * torch.exp(-(m / 3.2) ** 2)      # 어두운 곳은 색상 보존, 불꽃처럼 밝은 곳은 채널별(주황→노랑→흰색)
    y = f(x) * (1 - wh) + h * wh
    return torch.where(y <= .0031308, y * 12.92, 1.055 * y.clamp(min=1e-6) ** (1 / 2.4) - .055)[0]
def pn(seed, lo, hi):                       # 루프 주기를 갖는 부드러운 노이즈 (평균 0, 표준편차 1)
    g = np.random.default_rng(seed); t = np.arange(N) / N * 2 * np.pi; ks = np.arange(lo, hi); am = 1 / np.sqrt(ks); x = sum(A * np.sin(k * t + p) for k, A, p in zip(ks, am, g.uniform(0, 6.28, len(ks)))); return x / x.std()
w = np.load(f"{ROOT}/work/sim/weights.npy"); w = w / w.mean(0); tot = w.mean(1)
ker = np.exp(-(np.arange(-4, 5) / 1.8) ** 2); ker /= ker.sum(); sm = lambda x: np.convolve(np.concatenate([x[-4:], x, x[:4]]), ker, "valid")      # 순환 평활
WT = {f"fire{i}": sm(w[:, i]) ** .55 for i in range(4)}; WT["spill"] = sm(tot) ** .5
WT |= {"cool": np.ones(N), "candle": 1 + .045 * pn(1, 8, 70) + .03 * pn(2, 60, 140), "lamp": 1 + .02 * pn(3, 5, 60), "treeA": 1 + .22 * np.sin(np.arange(N) / N * 2 * np.pi * 3), "treeB": 1 - .22 * np.sin(np.arange(N) / N * 2 * np.pi * 3)}
WT |= {f"ember{i}": np.clip(1 + .22 * pn(10 + i, 2, 14) + .25 * (sm(tot) - 1), .3, 2) for i in range(3)}
def blur(x, s):
    r = int(3 * s); k = torch.exp(-(torch.arange(-r, r + 1, device=dev).float() / s) ** 2 / 2); k /= k.sum(); c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c); return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
gen = torch.Generator(dev); gen.manual_seed(7); rnd = lambda *z: torch.rand(z, device=dev, generator=gen)
D8 = [rnd(H, W), rnd(H // 2, W // 2), rnd(H // 2, W // 2)]             # 고정 패턴 디더(±0.5 단계): 8bit 밴딩 방지
def yuv(y):
    Y = .2126 * y[0] + .7152 * y[1] + .0722 * y[2]; U = F.avg_pool2d(((y[2] - Y) / 1.8556)[None, None], 2)[0, 0]; V = F.avg_pool2d(((y[0] - Y) / 1.5748)[None, None], 2)[0, 0]
    return Y * 219 + 16, U * 224 + 128, V * 224 + 128                      # 8bit 스케일 실수값
def frame(f, fire, snow):
    x = torch.zeros((1, 3, H, W), device=dev)
    for k, g in GAIN.items(): x[0] += B[k].float() * (g * float(WT[k][f]))
    x[0, :, FY:FY + FH, FX:FX + FW] += fire * a.fgain; x[0, :, SY:SY + SH, SX:SX + SW] += snow if isinstance(snow, float) else blur(snow[None], 1.0)[0] * 1.35
    d = F.avg_pool2d(x.clamp(0, 30), 4); gl = .055 * blur(d, 3) + .035 * blur(d, 12); d2 = F.avg_pool2d(d, 4); g2 = .030 * blur(d2, 10) + .012 * blur(d2, 30)
    x = x * .90 + F.interpolate(gl, (H, W), mode="bilinear", align_corners=False) + F.interpolate(g2, (H, W), mode="bicubic", align_corners=False)
    x = x * a.exp
    if a.tm == 'film': return film(x).clamp(0, 1)
    x = x.clamp(min=2 ** -12); c = ((torch.log2(x) + 12) / 20).clamp(0, 1) * 2 - 1
    y = F.grid_sample(lut, c.permute(0, 2, 3, 1)[:, None], mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0]
    return y.clamp(0, 1)
if a.still:
    from PIL import Image
    os.makedirs(a.out, exist_ok=True)
    for f in map(int, a.still.split(",")):
        fi, sn = (torch.from_numpy(rd(["-i", f"{d}/{f:04d}.exr"], ww, hh)[0].copy()).to(dev) if os.path.exists(f"{d}/{f:04d}.exr") else 0. for d, ww, hh in ((a.fire, FW, FH), (a.snow, SW, SH)))
        Image.fromarray((frame(f, fi, sn) * 255 + .5).byte().permute(1, 2, 0).cpu().numpy()).save(f"{a.out}/s{f:04d}.png")
    sys.exit()
if a.raw:                                   # 인코더 실험용: 오른쪽 절반 휘도를 디더 없이 float32 로 저장
    with open(a.raw, "wb") as fo:
        for f in range(a.n):
            fi, sn = (torch.from_numpy(rd(["-i", f"{d}/{f:04d}.exr"], ww, hh)[0].copy()).to(dev) for d, ww, hh in ((a.fire, FW, FH), (a.snow, SW, SH)))
            y = frame(f, fi, sn)[:, :, W // 2:]; fo.write(((.2126 * y[0] + .7152 * y[1] + .0722 * y[2]) * 219 + 16).float().cpu().numpy().tobytes())
    sys.exit()
os.makedirs(a.out, exist_ok=True)
seq = lambda d: subprocess.Popen(["ffmpeg", "-loglevel", "error", "-start_number", "0", "-i", f"{d}/%04d.exr", "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-"], stdout=subprocess.PIPE, bufsize=1 << 24)
pf, ps = seq(a.fire), seq(a.snow)
get = lambda p, ww, hh: torch.from_numpy(np.frombuffer(p.stdout.read(ww * hh * 12), np.float32).reshape(3, hh, ww)[[2, 0, 1]].copy()).to(dev)
tag = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv", "-movflags", "+faststart"]
x264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-profile:v", "high",
        "-x264-params", "keyint=300:min-keyint=300:scenecut=0:mbtree=0:ipratio=1.0:pbratio=1.0:qcomp=0.8:aq-mode=3:aq-strength=0.8:deadzone-inter=6:deadzone-intra=6:no-dct-decimate=1:no-fast-pskip=1:trellis=0:deblock=-1,-1", *tag]
inp = lambda pf_: ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pf_, "-color_range", "tv", "-colorspace", "bt709", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
e8 = subprocess.Popen([*inp("yuv420p"), "-filter_complex", f"[0]split=2[l0][r0];[l0]crop={W//2}:{H}:0:0[l];[r0]crop={W//2}:{H}:{W//2}:0[r]",
    "-map", "[l]", *x264, f"{a.out}/fireplace_dual_LEFT_2560x1440.mp4", "-map", "[r]", *x264, f"{a.out}/fireplace_dual_RIGHT_2560x1440.mp4"], stdin=subprocess.PIPE)
e10 = subprocess.Popen([*inp("yuv420p10le"), "-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "17", "-b:v", "0", "-g", "300", "-spatial-aq", "1", "-rc-lookahead", "32", "-pix_fmt", "p010le", "-tag:v", "hvc1", *tag, f"{a.out}/fireplace_dual_FULL_5120x1440_hevc10.mp4"], stdin=subprocess.PIPE)
import time; t0 = time.time()
for f in range(a.n or N):
    y = frame(f, get(pf, FW, FH), get(ps, SW, SH))
    q = yuv(y)
    e8.stdin.write(torch.cat([(c + d).floor().clamp(1, 254).byte().ravel() for c, d in zip(q, D8)]).cpu().numpy().tobytes())
    e10.stdin.write(torch.cat([(c * 4 + d).floor().clamp(4, 1019).short().ravel() for c, d in zip(q, D8)]).cpu().numpy().tobytes())
    if f % 100 == 0: print(f, f"{time.time()-t0:.0f}s", flush=True)
e8.stdin.close(); e10.stdin.close(); print("enc", e8.wait(), e10.wait(), f"{time.time()-t0:.0f}s")
