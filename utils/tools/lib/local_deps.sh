# Both wheels have the same filename and version. Verify the platform before installing.
check_wheel() {
    python3 - "$1" "$2" <<'PY'
import sys
import zipfile

platform, filename = sys.argv[1:]
chip = {"nx-3": "A1000", "nx-5": "C1200"}[platform]
with zipfile.ZipFile(filename) as wheel:
    metadata, = (name for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))
    if chip not in wheel.read(metadata).decode() or wheel.testzip() is not None:
        sys.exit(f"Invalid PyBSNN wheel for {chip}")
print(f"Verified {platform} ({chip}) PyBSNN wheel")
PY
}
