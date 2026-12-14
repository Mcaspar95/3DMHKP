"""Reproduce the December export from the checked-out solvers and EP3 inputs."""
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "template"


def assemble(destination):
    manifest = json.loads((TEMPLATE / "MANIFEST.json").read_text())
    if destination.exists():
        raise FileExistsError(f"{destination} already exists. Keep it for resuming or choose a fresh destination.")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp, zipfile.ZipFile(ROOT / "reference_data.zip") as refs:
        stage = Path(tmp) / "bundle"
        for name, digest in manifest.items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid manifest path {name}")
            if name.startswith("src/"):
                data = (ROOT.parent / path.relative_to("src")).read_bytes()
            elif name.startswith("inputs/"):
                data = (ROOT.parent / "instances/Pisinger_Egeblad_09" / path.name).read_bytes()
            elif name.startswith(("reference/", "benchmark_reference/")):
                data = refs.read(name)
            else:
                data = (TEMPLATE / path).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Benchmark checksum mismatch for {name}. Use the matching Git revision.")
            out = stage / path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
        (stage / "MANIFEST.json").write_bytes((TEMPLATE / "MANIFEST.json").read_bytes())
        stage.rename(destination)
    print(f"Verified and assembled {len(manifest)+1} files in {destination}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", default=ROOT / "bundle")
    assemble(parser.parse_args().destination.resolve())
