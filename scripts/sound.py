"""벽난로 소리: 실제 불을 녹음한 두 파일을 다듬어 이음매 없는 루프로 만들고 영상과 재생 페이지에 넣는다.
  python sound.py   comp.py로 mp4를 새로 만든 뒤에 실행한다. 영상은 다시 인코딩하지 않는다.
    output/web/left.mp4, sound.js   재생 페이지용: 무음 영상 + 소리 루프 두 개
    output/*.mp4 (RIGHT 제외)         15초 소리 루프를 넣는다. 싱글은 LEFT를 복사해 만든다. 두 모니터에서 겹쳐 들리지 않게 RIGHT는 무음으로 둔다
  페이지가 무음 영상을 쓰는 이유: 소리 트랙이 있으면 Chrome이 반복할 때마다 화면을 약 60ms 멈춘다.
원본(출처 표시 의무 없음): 타닥 소리 = HECKFRICKER, CC0, freesound.org/people/HECKFRICKER/sounds/729396 (work/audio/dl/camp2)
                          불길 소리 = Piotrek Zyla, 퍼블릭 도메인, archive.org/details/aporee_60408_69385 (work/audio/dl/a944)
"""
import base64, json, os, shutil, subprocess
import numpy as np
from scipy.ndimage import maximum_filter1d, percentile_filter, uniform_filter1d
from scipy.io import wavfile

SR = 48000
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
A, OUT = os.path.join(ROOT, "work", "audio"), os.path.join(ROOT, "output")
ROAR, CRACKLE = 71, 79            # 서로소인 길이(초): 두 루프를 겹치면 같은 조합이 93분 동안 되풀이되지 않는다
CLIP = 52, 24                     # mp4용 15초 구간의 시작(불길, 타닥): 튀는 소리 크기가 고르게 퍼져 반복이 덜 티 나는 곳
PAD = .5                          # 루프 앞뒤에 이어지는 소리를 더 붙여 코덱 지연이 있어도 반복 지점이 맞게 한다


def load(name, t0, t1):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{A}/dl/{name}/a.flac", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)[int(t0 * SR):int(t1 * SR)].astype(np.float64)


def eq(x, points):
    """(Hz, dB) 점을 로그 주파수에서 이은 영위상 EQ"""
    n = len(x) + SR
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1)
    g = 10 ** (np.interp(np.log(f), np.log([p[0] for p in points]), [p[1] for p in points]) / 20)
    return np.fft.irfft(np.fft.rfft(x, n, axis=0) * g[:, None], n, axis=0)[:len(x)]


def envelope(x, ms):
    """1ms 단위 최대값. 3ms 앞서 오르고 ms에 걸쳐 잦아든다"""
    h = SR // 1000; m = len(x) // h
    e = maximum_filter1d(np.abs(x[:m * h]).max(1).reshape(m, h).max(1), 7)
    k = np.exp(-1 / ms)
    for i in range(1, m): e[i] = max(e[i], e[i - 1] * k)
    return e


def apply(x, g):
    """1ms 단위 게인을 부드럽게 이어 곱한다"""
    h = SR // 1000
    return x * np.interp(np.arange(len(x)), np.arange(len(g)) * h + h / 2, uniform_filter1d(g, 5))[:, None]


def soften(x, knee, ratio):
    """갑자기 큰 '딱' 소리를 눌러 준다. 소리가 나기 직전에 미리 줄이고 천천히 되돌려 울림의 모양은 그대로 둔다"""
    return apply(x, np.minimum(envelope(x, 80) / knee, 1e9).clip(1) ** (1 / ratio - 1))


def hush(x, depth):
    """타닥 소리 사이에 깔리는 '쉬익' 잡음만 depth dB 낮춘다(1.2kHz 위쪽, 소리가 튀는 순간은 그대로)"""
    hi = eq(x, [(20, -90), (900, -30), (1500, 0), (20000, 0)])
    e = envelope(hi, 40)
    floor = np.interp(np.arange(len(e)), np.arange(0, len(e), 50), percentile_filter(e[::50], 30, 161, mode="nearest"))   # 8초 이동 하위 30%
    t = np.clip(np.log(e / floor / 1.4) / np.log(2.2), 0, 1); t = t * t * (3 - 2 * t)
    return x + apply(hi, 10 ** (-depth * (1 - t) / 20)) - hi


def loop(x, length, fade):
    """끝부분을 앞부분에 등전력으로 겹쳐 length초 루프를 만든다"""
    n, k = round(length * SR), int(fade * SR)
    assert len(x) >= n + k, (len(x) / SR, length, fade)
    t = (np.arange(k) + .5) / k * np.pi / 2
    y = x[:n].copy()
    y[:k] = x[n:n + k] * np.cos(t)[:, None] + x[:k] * np.sin(t)[:, None]
    return y


def save(name, x): wavfile.write(f"{A}/{name}.wav", SR, x.astype(np.float32))


def sources():
    # 낮고 따뜻한 불길 소리만 남긴다. 고음의 쉬익 소리를 두면 빗소리처럼 들린다
    roar = eq(load("a944", 3.6, 80.2), [(20, -48), (45, -20), (70, -12), (160, -3), (400, 0), (900, -6), (2000, -16), (6000, -30), (20000, -50)])
    # 88초 뒤에는 새나 벌레 소리처럼 들리는 순간이 있어 앞부분만 쓴다
    crack = eq(load("camp2", 5.8, 88), [(20, -48), (50, -14), (100, -4), (200, 0), (6000, 0), (12000, -3), (20000, -8)])
    db = lambda v: 10 ** (v / 20)
    return soften(roar * db(-2), .25, 3) * db(4.5), soften(hush(crack, 12) * db(28), .12, 5) * db(4.5)


if __name__ == "__main__":
    roar, crack = sources(); wrap = lambda y: np.concatenate([y[-int(PAD * SR):], y, y[:int(PAD * SR)]])
    save("roar", wrap(loop(roar, ROAR, 5))); save("crackle", wrap(loop(crack, CRACKLE, 3)))
    # AAC는 1024샘플 단위라 끝에 빈 구간이 붙지 않도록 703프레임(14.997초)에 맞추고, 가장 조용한 순간에서 시작해 반복할 때 '툭' 소리를 막는다
    n = 703 * 1024 / SR
    clip = loop(roar[CLIP[0] * SR:], n, 2) + loop(crack[CLIP[1] * SR:], n, 2)
    clip = np.roll(clip, -int(np.argmin(maximum_filter1d(np.abs(clip).max(1), int(.003 * SR), mode="wrap"))), 0); save("clip15", clip)
    print(f"최대 {20 * np.log10(np.abs(clip).max()):.1f} dBFS")

    ff = lambda *z: subprocess.run(["ffmpeg", "-y", "-v", "error", *z], check=True)
    vhash = lambda f: subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-map", "0:v", "-c", "copy", "-f", "md5", "-"], capture_output=True, check=True).stdout
    os.makedirs(f"{OUT}/web", exist_ok=True)
    data = []
    for name, sec in (("roar", ROAR), ("crackle", CRACKLE)):
        ff("-i", f"{A}/{name}.wav", "-c:a", "libopus", "-b:a", "160k", f"{A}/{name}.ogg")
        data.append({"seconds": sec, "ogg": base64.b64encode(open(f"{A}/{name}.ogg", "rb").read()).decode()})
    open(f"{OUT}/web/sound.js", "w", encoding="utf-8").write("// 벽난로 소리 루프. 원본 녹음: HECKFRICKER (CC0, freesound.org 729396), Piotrek Zyla (퍼블릭 도메인, archive.org aporee_60408_69385)\nconst SOUND = " + json.dumps(data) + ";\n")
    ff("-i", f"{OUT}/fireplace_dual_LEFT_2560x1440.mp4", "-map", "0:v", "-c", "copy", "-movflags", "+faststart", f"{OUT}/web/left.mp4")
    for f in ("fireplace_dual_LEFT_2560x1440", "fireplace_dual_FULL_5120x1440_hevc10"):
        src, tmp = f"{OUT}/{f}.mp4", f"{A}/{f}.tmp.mp4"
        ff("-i", src, "-i", f"{A}/clip15.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy", *(["-tag:v", "hvc1"] if "hevc" in f else []), "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", tmp)
        assert vhash(src) == vhash(tmp), f"{f}: 영상 스트림이 달라졌다"
        os.replace(tmp, src); print("소리 추가", f)
    shutil.copyfile(f"{OUT}/fireplace_dual_LEFT_2560x1440.mp4", f"{OUT}/fireplace_single_2560x1440.mp4")   # 싱글 = 왼쪽 절반
