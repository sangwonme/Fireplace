# 🔥 Fireplace

**A crackling fireplace for your monitor. No chopping wood, no chimney sweep, no smoke alarm.**

![Fireplace demo: switching between one and two monitors](docs/demo.gif)

Outside it is snowing. Inside there is a fire, an armchair, and a cup of tea that never gets cold.
It loops every 15 seconds, and the seam is hidden so well that even the horse on the mantel hasn't noticed.

## Light the fire

```bash
git clone https://github.com/sangwonme/Fireplace.git
```

Open `output/fireplace.html` in your browser. That's it. You are now warm.

| Key | What it does |
| --- | --- |
| `1` | One monitor |
| `2` | Two monitors, one long room (stretch the window across both) |
| `F` | Full screen |
| `M` | Hush the crackle, or bring it back |

Browsers like to be asked before making noise, so click or press any key once to hear the fire.

**Prefer plain video files?** They are in `output/`. Set your player to loop and put the kettle on.

| File | For |
| --- | --- |
| `fireplace_single_2560x1440.mp4` | One monitor |
| `fireplace_dual_LEFT_2560x1440.mp4` and `..._RIGHT_...` | One file per monitor (only LEFT has sound) |
| `fireplace_dual_FULL_5120x1440_hevc10.mp4` | One very wide window, 10-bit HEVC |

## Build your own fire

Everything is here: the Blender scene, the fire simulator, the rendered layers, the sound recordings, and even the ugly early drafts.
The big files (about 2.7 GB) stay in Git LFS until you ask for them:

```bash
git lfs pull --include="work/**" --exclude=""
pip install -r requirements.txt
```

### Just want the Blender files?

Grab only the scene and the original assets (about 1.5 GB):

```bash
git clone https://github.com/sangwonme/Fireplace.git
cd Fireplace
git lfs pull --include="work/*.blend" --exclude=""
```

Then open `work/scene.blend` in Blender 5.2. Textures are packed inside, so nothing will turn pink.
Don't skip the `git lfs pull` line: without it, `scene.blend` is just a tiny note saying where the real one lives.

### What you need to render

**You need:** an NVIDIA RTX GPU (made on 12 GB of VRAM), Blender 5.2, Python 3, ffmpeg, and Bash (Git Bash is fine on Windows).
Then tell the scripts where Blender lives:

```bash
export BLENDER="/c/Program Files/Blender Foundation/Blender 5.2/blender.exe"
```

Run these from the repo root. Start at the first step your change touches, then run every step below it.

| | To change | Run | Takes about |
| --- | --- | --- | --- |
| 1 | Room, furniture, camera | `"$BLENDER" -b work/scene.blend -P scripts/build.py` | 15 s |
| 2 | How the flames move | `bash scripts/run_sim.sh` | 4 min |
| 3 | Flame and snow layers | `bash scripts/run_layers.sh` | 18 min |
| 4 | Room lighting | `bash scripts/run_static.sh` | 5 min |
| 5 | Color, brightness, flicker | `(cd work && python ../scripts/comp.py static fire snow ../output)` | 90 s |
| 6 | Sound (**always** run after 5) | `python scripts/sound.py` | 10 s |

Lost? `python scripts/verify.py output` checks the video specs and the loop seam.

### Before you poke the logs

- **Only want a different mood?** Steps 5 and 6 are enough. Each light was rendered on its own, so you can remix them in `scripts/comp.py`.
- **The simulation cache isn't included** (it's over 5 GB). Run step 2 before step 3.
- **Step 3 skips frames that already exist.** Delete `work/fire` or `work/snow` first to render them again.
- **In `build.py`, keep the random calls in order,** or the stones and coals will wander off.
- **After step 1, run steps 3 and 4.** The cracks in the charred logs come out slightly different on every build.
- Code comments are in Korean. The fire speaks all languages.

### What's where

```
output/          the finished fire: web page and videos
scripts/         the pipeline, in the order above
scripts/extras/  small tools used along the way (asset downloads, encoder tests)
work/            Blender scene, rendered layers, audio sources, drafts, logs
```

## Thanks for the firewood

- 3D models and textures: [Poly Haven](https://polyhaven.com) (CC0)
- Crackle: [HECKFRICKER on Freesound](https://freesound.org/people/HECKFRICKER/sounds/729396) (CC0)
- Roar: [Piotrek Zyla on the Internet Archive](https://archive.org/details/aporee_60408_69385) (public domain)

Code is [MIT](LICENSE). Take it, change it, make it snow harder. If you build something cozy, open a pull request and pull up a chair.
