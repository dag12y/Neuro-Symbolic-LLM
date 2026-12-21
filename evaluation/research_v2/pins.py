"""Extract only the existing evaluation allowlist, without checking out either tree."""

from common import COMMITS, fingerprint, sha
from prepare import SOURCE, git

PINS = COMMITS | {"engineering": "dd1e550542e74849fef585aeb8e06497ab3919af"}


def extract(root):
    sources = {}
    for label, commit in PINS.items():
        hashes = {}
        for name in SOURCE:
            data = git("show", f"{commit}:{name}")
            target = root / label / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
            hashes[name] = sha(data)
        sources[label] = {
            "commit": commit,
            "tree": git("rev-parse", commit + "^{tree}").decode().strip(),
            "sha256": fingerprint(hashes),
        }
    return sources
