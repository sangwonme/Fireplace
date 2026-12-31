"""결과 검증: 규격, 루프 이음매, 두 모니터 경계 연속성.  python verify.py OUTDIR"""
import subprocess, sys, json, numpy as np
o = sys.argv[1]; F = {k: f"{o}/fireplace_{k}" for k in ("dual_LEFT_2560x1440.mp4", "dual_RIGHT_2560x1440.mp4", "dual_FULL_5120x1440_hevc10.mp4")}
for k, p in F.items():
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_packets,pix_fmt,duration,bit_rate", "-of", "json", p], capture_output=True, text=True).stdout)["streams"][0]; print(k, j)
def fr(p, ss, n, w):
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-vf", f"select='between(n,{ss},{ss+n-1})'", "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True).stdout
    return np.frombuffer(r, np.uint8).reshape(-1, 1440, w).astype(np.float32)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 900
for k in list(F)[:2]:
    a, b = fr(F[k], 0, 12, 2560), fr(F[k], N - 12, 12, 2560); s = np.concatenate([b, a]); d = [np.abs(s[i + 1] - s[i]).mean() for i in range(23)]
    print(k, "루프 이음매 차이", round(float(d[11]), 3), "| 주변 프레임 간 평균", round(float(np.mean(d[:11] + d[12:])), 3), "최대", round(float(max(d[:11] + d[12:])), 3))
L, R = fr(F["dual_LEFT_2560x1440.mp4"], 0, 1, 2560)[0], fr(F["dual_RIGHT_2560x1440.mp4"], 0, 1, 2560)[0]
print("모니터 경계 열 차이", np.abs(L[:, -1] - R[:, 0]).mean().round(3), "| 경계 옆 일반 열 차이", np.abs(L[:, -1] - L[:, -2]).mean().round(3), np.abs(R[:, 1] - R[:, 0]).mean().round(3))
