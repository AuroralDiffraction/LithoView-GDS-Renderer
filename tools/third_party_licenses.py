"""Writes the licence texts of every crate and bundled library into one file.

Usage: python tools/third_party_licenses.py OUTPUT
"""
import json
import pathlib
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent.parent
meta = json.loads(subprocess.run(
    ["cargo", "metadata", "--locked", "--format-version", "1"],
    cwd=root, check=True, stdout=subprocess.PIPE).stdout)

# Identical texts are printed once, below the names of all packages that use them.
texts, without = {}, []
web = root / "assets" / "web"
texts[(web / "THREE-LICENSE.txt").read_text(encoding="utf-8").strip()] = ["three.js (MIT)"]
for p in sorted(meta["packages"], key=lambda p: (p["name"], p["version"])):
    if p["source"] is None:
        continue
    title = f"{p['name']} {p['version']} ({p['license'] or 'see text'})"
    folder = pathlib.Path(p["manifest_path"]).parent
    files = [f for f in sorted(folder.rglob("*")) if f.is_file()
             and f.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "UNLICENSE", "OFL", "UFL"))
             and f.suffix.lower() not in (".rs", ".toml", ".json")]
    if not files:
        without.append(f"{title} {p['repository'] or ''}".rstrip())
    for f in files:
        texts.setdefault(f.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip(), []).append(title)

with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as out:
    out.write("LithoView contains the following third-party software.\n")
    for text, users in texts.items():
        out.write("\n" + "=" * 78 + "\n" + "\n".join(dict.fromkeys(users)) + "\n" + "-" * 78 + "\n" + text + "\n")
    if without:
        out.write("\n" + "=" * 78 + "\nPackages that ship no licence text; their stated licence applies:\n\n" + "\n".join(without) + "\n")
print(f"{len(meta['packages'])} packages, {len(texts)} different texts, {len(without)} without a text")
