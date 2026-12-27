# Jaywalk on Windows

This project does not vendor jaywalk or the city assets. The cities have no stated licence, so they stay in your own jaywalk checkout.

Default location is `%USERPROFILE%\jaywalk` (`~/jaywalk`). Set `JAYWALK` if you put it somewhere else. To reproduce a Windows setup:

1. Clone jaywalk next to this repo, or anywhere you like:

```text
git clone https://github.com/nuwandavek/jaywalk %USERPROFILE%\jaywalk
cd %USERPROFILE%\jaywalk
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
set JAYWALK=%USERPROFILE%\jaywalk
```

or write that path into `jaywalk_home.txt` in this repo (the file is gitignored). If jaywalk is already at `~/jaywalk`, you can skip this step.

5. Install this project's Python packages into the interpreter you will run. The jaywalk venv is a good choice:

```text
%USERPROFILE%\jaywalk\.venv\Scripts\python.exe -m pip install torch torchvision opencv-python pygame numpy pillow pyyaml websockets
```

Then, from this repo:

```text
%USERPROFILE%\jaywalk\.venv\Scripts\python.exe -m coach.record --hours 0.2
```

ffmpeg is only needed if you also run jaywalk's own `sim --show` videos. Recording writes JPEGs.
