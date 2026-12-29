"""Makes New York's cars, people, trees and street lights show up on Windows.

On Direct3D the browser can misread indirect draws when some shaders in a pass use vertex_index and
others don't. In jaywalk the props use it and the buildings don't, so the props vanish. This makes the
buildings use it too (times zero), so every draw in the pass has the same layout.

    python -m setup.fix_nyc_windows          apply
    python -m setup.fix_nyc_windows --undo   put jaywalk back
"""
import sys
from paths import jaywalk_root

FILE = jaywalk_root() / "cities" / "nyc" / "game" / "code" / "main-CGLIIyFK.js"
OLD = "za.assign(n.add(t)),za})()"
NEW = "za.assign(n.add(t).add(H(Ro).mul(0))),za})()"


def change(undo=False, file=FILE):
    old, new = (NEW, OLD) if undo else (OLD, NEW)
    data = file.read_bytes()                      # bytes, so line endings stay as they are
    if data.count(new.encode()) == 1 and data.count(old.encode()) == 0:
        return "already done"
    if data.count(old.encode()) != 1:
        raise SystemExit(f"{file.name} is not the version this was written for. Nothing changed.")
    file.write_bytes(data.replace(old.encode(), new.encode()))
    return "undone" if undo else "fixed"


if __name__ == "__main__":
    print(change("--undo" in sys.argv))
