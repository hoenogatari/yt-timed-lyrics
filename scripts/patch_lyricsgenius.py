"""Post-install patch for lyricsgenius on Python 3.10.

lyricsgenius uses `typing.Self` which was only added in Python 3.11.
This script patches the import to use `typing_extensions.Self` instead.

Run after installing dependencies:
    uv run python scripts/patch_lyricsgenius.py
"""

import site
import os
import sys

def patch():
    site_packages = site.getsitepackages()[0]
    auth_path = os.path.join(site_packages, "lib", "site-packages", "lyricsgenius", "auth.py")
    
    # Also check direct site-packages (some envs)
    if not os.path.exists(auth_path):
        auth_path = os.path.join(site_packages, "Lib", "site-packages", "lyricsgenius", "auth.py")
    if not os.path.exists(auth_path):
        auth_path = os.path.join(site_packages, "lyricsgenius", "auth.py")
    if not os.path.exists(auth_path):
        # Try relative to venv
        venv = os.environ.get("VIRTUAL_ENV", "")
        auth_path = os.path.join(venv, "Lib", "site-packages", "lyricsgenius", "auth.py")

    if not os.path.exists(auth_path):
        print(f"Could not find lyricsgenius/auth.py. Skipping patch.")
        return

    with open(auth_path, "r") as f:
        content = f.read()

    old = "from typing import Any, ClassVar, Self"
    new = "from typing import Any, ClassVar\nfrom typing_extensions import Self"

    if old not in content:
        print("lyricsgenius/auth.py already patched or doesn't need patching.")
        return

    content = content.replace(old, new)
    with open(auth_path, "w") as f:
        f.write(content)

    print(f"Patched {auth_path} successfully.")

if __name__ == "__main__":
    patch()
