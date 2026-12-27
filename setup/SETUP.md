# Jaywalk on Windows

This project does not vendor jaywalk or the city assets. The cities have no stated licence, so they stay in your own jaywalk checkout.

The owner already has jaywalk at `C:\Users\dreux\jaywalk` with `.venv\Scripts\python.exe` and a local Windows patch. To reproduce that setup:

1. Clone jaywalk next to this repo, or anywhere you like:

```text
git clone https://github.com/nuwandavek/jaywalk C:\Users\dreux\jaywalk
cd C:\Users\dreux\jaywalk
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
```

2. Apply the Windows patch from this repo (PowerShell, from the jaywalk folder):

```text
git apply C:\path\to\my-fsd\setup\windows.patch
```

3. Put a `browser` folder inside the jaywalk checkout:

- `browser\chrome-headless-shell.exe` from Playwright's `chromium-headless-shell`
- `dxil.dll` and `dxcompiler.dll` copied from Playwright's full Chromium (`chrome-win64`)

The headless shell on Windows ships without those DLLs, so WebGPU cannot create a device without them. The patch also looks in `%LOCALAPPDATA%\ms-playwright` and in a normal Chrome install.

4. Point this project at jaywalk. Any one of these works:

```text
set JAYWALK=C:\Users\dreux\jaywalk
```

or write that path into `jaywalk_home.txt` in this repo (the file is gitignored).

5. Install this project's Python packages into the interpreter you will run. The jaywalk venv is a good choice:

```text
C:\Users\dreux\jaywalk\.venv\Scripts\python.exe -m pip install torch torchvision opencv-python pygame numpy pillow pyyaml websockets
```

Then, from this repo:

```text
C:\Users\dreux\jaywalk\.venv\Scripts\python.exe -m coach.record --hours 0.2
```

ffmpeg is only needed if you also run jaywalk's own `sim --show` videos. Recording writes JPEGs.
