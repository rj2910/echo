"""Regenerate src/echo/robots/<robot>.json from the robot spec in an icarus checkout.

    python tools/sync_spec.py --icarus /path/to/icarus [--robot humanoid_streamlined] [--check]

The checkout must be at a tagged release (icarus v0.1.0 = commit 4bab530 today): the tag and commit are recorded, and
CI checks the same tag out. Keeps the 31 body joints (fingers and thumbs are left out: video gives no reliable finger
angles), in the spec's order, with their axes and limits. --check exits 1 if the vendored table is stale or came from
another icarus commit.
"""
import argparse, hashlib, json, math, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
HAND = ("finger_", "thumb_")
SPEC = "icarus_description/spec/{robot}.robot.json"


def git(root: Path, *args) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip() or None
    except Exception:
        return None


def build(root: Path, robot: str) -> dict:
    rel = SPEC.format(robot=robot)
    raw = (root / rel).read_bytes(); spec = json.loads(raw)
    joints = []
    for j in spec["joints"]:
        if j["type"] == "fixed" or j["name"].startswith(HAND):
            continue
        lo, hi = j["limits_deg"]
        joints.append({"name": j["name"], "type": j["type"], "axis": j["axis"], "limits_deg": [lo, hi],
                       "limits_rad": [round(math.radians(lo), 9), round(math.radians(hi), 9)]})
    return {"robot": robot,
            "source": {"repo": "rj2910/icarus", "path": rel, "tag": git(root, "describe", "--tags", "--exact-match"),
                       "commit": git(root, "rev-parse", "HEAD"), "sha256": hashlib.sha256(raw).hexdigest()},
            "root_body": "pelvis", "joints": joints}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icarus", required=True, type=Path)
    ap.add_argument("--robot", default="humanoid_streamlined")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    new = build(a.icarus, a.robot)
    out = HERE / "src/echo/robots" / f"{a.robot}.json"
    if a.check:
        old = json.loads(out.read_text())
        why = [k for k in ("sha256", "commit") if old["source"].get(k) != new["source"].get(k)]
        if old["joints"] != new["joints"]:
            why.insert(0, "joints")
        print("vendored robot table is", "current" if not why else f"STALE ({', '.join(why)} differ: run tools/sync_spec.py)")
        sys.exit(0 if not why else 1)
    if not new["source"]["tag"]:
        sys.exit(f"{a.icarus} is not at a tagged release: check out an icarus tag first")
    out.write_text(json.dumps(new, indent=1) + "\n")
    print(f"wrote {out} ({len(new['joints'])} joints, icarus {new['source']['tag']} {new['source']['commit'][:7]})")


if __name__ == "__main__":
    main()
