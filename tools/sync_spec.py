"""Regenerate src/echo/robots/<robot>.json from a Daedalus checkout (or, later, icarus/minos).

    python tools/sync_spec.py --daedalus /path/to/Daedalus [--robot humanoid_streamlined] [--check]

Keeps the 31 body joints (fingers and thumbs are left out: video gives no reliable finger angles), in the spec's
order, with their axes and limits. --check exits 1 if the vendored file is stale (used in CI when Daedalus is checked out).
"""
import argparse, hashlib, json, math, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
HAND = ("finger_", "thumb_")


def build(root: Path, robot: str) -> dict:
    p = root / "spec/examples" / f"{robot}.robot.json"
    raw = p.read_bytes(); spec = json.loads(raw)
    try:
        commit = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%H", "--", str(p.relative_to(root))],
                                capture_output=True, text=True, check=True).stdout.strip() or None
    except Exception:
        commit = None
    joints = []
    for j in spec["joints"]:
        if j["type"] == "fixed" or j["name"].startswith(HAND):
            continue
        lo, hi = j["limits_deg"]
        joints.append({"name": j["name"], "type": j["type"], "axis": j["axis"], "limits_deg": [lo, hi],
                       "limits_rad": [round(math.radians(lo), 9), round(math.radians(hi), 9)]})
    return {"robot": robot,
            "source": {"repo": "rj2910/Daedalus", "path": f"spec/examples/{robot}.robot.json",
                       "commit": commit, "sha256": hashlib.sha256(raw).hexdigest()},
            "root_body": "pelvis", "joints": joints}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daedalus", required=True, type=Path)
    ap.add_argument("--robot", default="humanoid_streamlined")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    new = build(a.daedalus, a.robot)
    out = HERE / "src/echo/robots" / f"{a.robot}.json"
    if a.check:
        old = json.loads(out.read_text())
        same = old["joints"] == new["joints"] and old["source"]["sha256"] == new["source"]["sha256"]
        print("vendored robot table is", "current" if same else "STALE (run tools/sync_spec.py)")
        sys.exit(0 if same else 1)
    out.write_text(json.dumps(new, indent=1) + "\n")
    print(f"wrote {out} ({len(new['joints'])} joints)")


if __name__ == "__main__":
    main()
