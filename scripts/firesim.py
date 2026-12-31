"""GPU 불 시뮬레이터 (PyTorch). 프레임별 temperature / fuel 반응량을 float16 npz 로 저장.
좌표: 텐서 [z, y, x], x=가로, y=깊이, z=높이. 셀 크기 DX(m).

python firesim.py OUT --frames N --preview     (미리보기: 정면 적분 PNG만)
"""
import argparse, math, os, time
import numpy as np, torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--frames", type=int, default=60)
ap.add_argument("--warm", type=int, default=90)
ap.add_argument("--nx", type=int, default=176); ap.add_argument("--ny", type=int, default=72)
ap.add_argument("--nz", type=int, default=208); ap.add_argument("--dx", type=float, default=0.0052)
ap.add_argument("--fps", type=float, default=30); ap.add_argument("--sub", type=int, default=4)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--preview", action="store_true")
ap.add_argument("--buoy", type=float, default=11.0); ap.add_argument("--vort", type=float, default=0.35)
ap.add_argument("--burn", type=float, default=2.6); ap.add_argument("--cool", type=float, default=2.2)
ap.add_argument("--gate", type=float, default=.46); ap.add_argument("--gain", type=float, default=22)
ap.add_argument("--xf", type=int, default=0)   # 루프 이음 프레임 수
ap.add_argument("--floor", type=float, default=.12)
ap.add_argument("--diff", type=float, default=.0)
ap.add_argument("--src", type=float, default=1.0)
a = ap.parse_args()
dev = "cuda"; torch.manual_seed(a.seed); torch.set_grad_enabled(False)
NX, NY, NZ, dx = a.nx, a.ny, a.nz, a.dx
dt = 1 / a.fps / a.sub
os.makedirs(a.out, exist_ok=True)

z, y, x = torch.meshgrid(torch.arange(NZ, device=dev), torch.arange(NY, device=dev), torch.arange(NX, device=dev), indexing="ij")
X = (x + .5 - NX / 2) * dx; Y = (y + .5 - NY / 2) * dx; Z = (z + .5) * dx

# 장작 (씬과 공유하는 배치): p0, p1, 반지름 — 화구 바닥 기준 m
from logs import LOGS, SHEET_C, SHEET_W, INNER, FMAX
solid = torch.zeros((NZ, NY, NX), dtype=torch.bool, device=dev); near = torch.zeros((NZ, NY, NX), device=dev)
P = torch.stack([X, Y, Z], -1)
for p0, p1, r in LOGS:
    p0 = torch.tensor(p0, device=dev); d = torch.tensor(p1, device=dev) - p0
    t = ((P - p0) @ d / (d @ d)).clamp(0, 1)
    dist = (P - p0 - t[..., None] * d).norm(dim=-1)
    solid |= dist < r * .93
    # 끝부분보다 가운데에서 더 잘 탄다
    near = torch.maximum(near, torch.exp(-((dist - r) / .014).clamp(min=0) ** 2) * (1 - (2 * t - 1).abs() ** 3))
del P
fluid = (~solid).float()
near = near * fluid * torch.exp(-(X / .32) ** 4) * torch.exp(-(Z / .29) ** 4)

grid_scale = torch.tensor([2 / NX, 2 / NY, 2 / NZ], device=dev)
base = torch.stack([(x + .5) * 2 / NX - 1, (y + .5) * 2 / NY - 1, (z + .5) * 2 / NZ - 1], -1).float()
del x, y, z

def samp(f, g): return F.grid_sample(f[None], g[None], mode="bilinear", padding_mode="border", align_corners=False)[0]
def advect(f, v, mac=True):
    s = v.permute(1, 2, 3, 0) * (dt / dx)
    mid = samp(v, base - .5 * s * grid_scale).permute(1, 2, 3, 0) * (dt / dx)      # RK2
    gb = base - mid * grid_scale
    f1 = samp(f, gb)
    if not mac: return f1
    f0 = samp(f1, base + mid * grid_scale)
    r = f1 + .5 * (f - f0)
    # 리미터: 역추적 지점 주변 min/max
    lo = -F.max_pool3d(-f[None], 3, 1, 1)[0]; hi = F.max_pool3d(f[None], 3, 1, 1)[0]
    gn = gb
    lo = F.grid_sample(lo[None], gn[None], mode="nearest", padding_mode="border", align_corners=False)[0]
    hi = F.grid_sample(hi[None], gn[None], mode="nearest", padding_mode="border", align_corners=False)[0]
    return torch.minimum(torch.maximum(r, lo), hi)

def grad(p):
    q = F.pad(p[None, None], (1,) * 6, mode="replicate")[0, 0]
    return torch.stack([q[1:-1, 1:-1, 2:] - q[1:-1, 1:-1, :-2], q[1:-1, 2:, 1:-1] - q[1:-1, :-2, 1:-1], q[2:, 1:-1, 1:-1] - q[:-2, 1:-1, 1:-1]]) * .5

# FFT 푸아송: x,y 는 cos(벽), z 는 짝수 확장으로 간단히 처리
def dct_eig(n): return 2 - 2 * torch.cos(math.pi * torch.arange(n, device=dev) / n)
eig = dct_eig(NZ)[:, None, None] + dct_eig(NY)[None, :, None] + dct_eig(NX)[None, None, :]
eig[0, 0, 0] = 1
def dct(v, d):
    n = v.shape[d]; w = torch.cat([v, v.flip(d)], d); V = torch.fft.rfft(w, dim=d).narrow(d, 0, n)
    sh = [1] * 3; sh[d] = n
    k = torch.arange(n, device=dev).view(sh)
    return (V * torch.exp(-1j * math.pi * k / (2 * n))).real
def idct(V, d):
    n = V.shape[d]; sh = [1] * 3; sh[d] = n
    k = torch.arange(n, device=dev).view(sh)
    W = V * torch.exp(1j * math.pi * k / (2 * n))
    pad = list(W.shape); pad[d] = 1
    return torch.fft.irfft(torch.cat([W, torch.zeros(pad, device=dev, dtype=W.dtype)], d), n=2 * n, dim=d).narrow(d, 0, n)
def poisson(rhs):
    for d in range(3): rhs = dct(rhs, d)
    rhs = -rhs / eig; rhs[0, 0, 0] = 0
    for d in range(3): rhs = idct(rhs, d)
    return rhs

def project(v, target):
    """콜로케이트 격자 → 면 속도로 옮겨 발산 제거 (체커보드 방지)."""
    for _ in range(2):
        v = v * fluid
        u = torch.zeros((NZ, NY, NX + 1), device=dev); u[..., 1:-1] = .5 * (v[0, :, :, 1:] + v[0, :, :, :-1])
        w = torch.zeros((NZ, NY + 1, NX), device=dev); w[:, 1:-1] = .5 * (v[1, :, 1:] + v[1, :, :-1])
        h = torch.zeros((NZ + 1, NY, NX), device=dev); h[1:-1] = .5 * (v[2, 1:] + v[2, :-1])
        div = (u[..., 1:] - u[..., :-1]) + (w[:, 1:] - w[:, :-1]) + (h[1:] - h[:-1]) - target
        # 열린 윗면: 총 발산을 윗면 유출로 흘려보낸다
        out = -div.sum() / (NX * NY); div[-1] += out
        p = poisson(div)
        v = v - grad(p)
    return v * fluid

def noise_field(t, scale, seed):
    """시간에 따라 부드럽게 변하는 저주파 노이즈."""
    def lat(i):
        g = torch.Generator(device=dev).manual_seed(int(seed * 7919 + i))
        return torch.rand((1, 1, max(2, int(NZ * dx / scale)), max(2, int(NY * dx / scale)), max(2, int(NX * dx / scale))), device=dev, generator=g)
    i = math.floor(t); f = t - i; f = f * f * (3 - 2 * f)
    n = lat(i) * (1 - f) + lat(i + 1) * f
    return F.interpolate(n, size=(NZ, NY, NX), mode="trilinear", align_corners=True)[0, 0]

v = torch.zeros((3, NZ, NY, NX), device=dev); T = torch.zeros((NZ, NY, NX), device=dev); fuel = T.clone(); soot = T.clone()
damp = 1 - torch.exp(-((NZ * dx - Z) / .10) ** 2) * .25
edge = (1 - torch.exp(-((X.abs() - NX * dx / 2) / .02) ** 2)) * (1 - torch.exp(-((Y.abs() - NY * dx / 2) / .015) ** 2))
t0 = time.time(); prev = []; head = {}; W = []
for fr in range(-a.warm, a.frames):
    heat = torch.zeros_like(T)
    for s in range(a.sub):
        t = ((fr + a.warm) + s / a.sub) / a.fps
        n1 = noise_field(t * 2.2, .085, a.seed); n2 = noise_field(t * 6, .034, a.seed + 5)
        # 확산화염 모델: fuel = 혼합분율 Z. 장작 표면에서 가스가 나오고, 공기와의 경계(Z≈Zst)만 빛난다
        src = near * (a.floor + (1 - a.floor) * ((n1 - a.gate) * 5).clamp(0, 1)) * (.3 + 1.2 * n2) * a.src
        fuel = fuel + (1.15 - fuel).clamp(min=0) * (1 - torch.exp(-src * dt * 30))
        r = torch.minimum(fuel, a.burn * dt * torch.ones_like(fuel) * (fuel > 1e-3))
        fuel = fuel - r
        burning = (fuel / .12).clamp(0, 1)
        T = T + (1 - T).clamp(min=0) * burning * (1 - math.exp(-dt * 14))
        T = T * torch.exp(-a.cool * dt * (1 - .8 * burning))
        soot = soot + (burning - soot) * dt * 6
        r = r * .25
        # 힘: 부력 + 와도 강화
        v[2] += a.buoy * T * dt
        g = [grad(v[i]) for i in range(3)]
        w = torch.stack([g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]]) / dx
        del g
        wl = w.norm(dim=0); N = grad(wl); N = N / (N.norm(dim=0) + 1e-3)
        v += dt * a.vort * dx * 14 * torch.linalg.cross(N, w, dim=0) * (.25 + T.clamp(max=1))
        del w, N, wl
        v *= damp * (.4 + .6 * edge)
        v = project(v, r * 1.4 * fluid)
        v = v.clamp(-6, 6)
        q = advect(torch.stack([T, fuel, soot]), v); v = advect(v, v)
        if a.diff:                                              # 분자확산: 자글거림 억제
            blur = F.avg_pool3d(F.pad(q[None], (1,) * 6, mode="replicate"), 3, 1)[0]; q = q + a.diff * (blur - q)
        T, fuel, soot = (q * fluid * (.0 + edge)).clamp(min=0)
    if -a.xf <= fr < 0: head[fr] = (fuel.half().cpu(), T.half().cpu())
    if fr >= 0:
        sT, sF = T, fuel
        if fr >= a.frames - a.xf:                                 # 끝부분을 0프레임 직전 상태로 장(field) 단위 보간
            w_ = (fr - (a.frames - a.xf) + 1) / (a.xf + 1); w_ = w_ * w_ * (3 - 2 * w_); hf, ht = head[fr - a.frames]
            fuel = torch.lerp(fuel, hf.to(dev).float(), w_); T = torch.lerp(T, ht.to(dev).float(), w_)
        flame = (torch.exp(-((fuel - SHEET_C) / SHEET_W) ** 2) + INNER * ((fuel - SHEET_C) / .2).clamp(0, 1)) * T.clamp(0, 1) ** 1.5 * (fuel / .05).clamp(0, 1)
        if a.preview:
            e = flame.sum(1).flip(0) * dx * a.gain
            rgb = torch.stack([1 - torch.exp(-e * 1.6), 1 - torch.exp(-e * .55), 1 - torch.exp(-e * .13)], -1)
            from PIL import Image
            im = Image.fromarray((rgb.clamp(0, 1) ** .4545 * 255).byte().cpu().numpy())
            prev.append(im); im.save(f"{a.out}/p{fr:04d}.png")
        else:
            # 8bit 양자화 + 활성 영역 크롭
            q8 = torch.stack([(fuel / FMAX * 255).clamp(0, 255), (T * 255).clamp(0, 255)]).round().byte()
            on = q8[0] > 1; bb = [(d.min().item(), d.max().item() + 1) for d in (on.any(2).any(1).nonzero(), on.any(2).any(0).nonzero(), on.any(1).any(0).nonzero())]
            q = q8[:, bb[0][0]:bb[0][1], bb[1][0]:bb[1][1], bb[2][0]:bb[2][1]].cpu().numpy()
            np.savez(f"{a.out}/f{fr:04d}.npz", q=q, org=[b_[0] for b_ in bb], n=[NZ, NY, NX], dx=dx)
            # 방 조명 가중치용: 영역별 발광량 (좌/중/우 하부, 상부)
            lum = flame.sum(1); up = int(.50 / dx); c = NX // 2; h_ = int(.10 / dx)
            W.append([lum[:up, :c - h_].sum().item(), lum[:up, c - h_:c + h_].sum().item(), lum[:up, c + h_:].sum().item(), lum[up:int(1.0 / dx)].sum().item()])
    if fr >= 0: T, fuel = sT, sF
    if fr % 30 == 0:
        print(fr, f"{time.time()-t0:.1f}s Tmax {T.max():.2f} vmax {v.abs().max():.2f} fuel {fuel.sum()*dx**3*1e6:.0f}", f"mem {torch.cuda.max_memory_allocated()/1e9:.1f}G", flush=True)
if a.preview:
    from PIL import Image
    k = prev[::max(1, len(prev) // 12)][:12]
    W = Image.new("RGB", (NX * 6, NZ * 2))
    for i, im in enumerate(k): W.paste(im, (i % 6 * NX, i // 6 * NZ))
    W.save(f"{a.out}/sheet.png")

else: np.save(f"{a.out}/weights.npy", np.array(W))
