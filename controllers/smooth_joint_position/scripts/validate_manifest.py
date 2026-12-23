#!/usr/bin/env python3
"""Check moravec-controller.yaml against the moravec.controller/v1 schema.

    python3 -m pip install jsonschema pyyaml
    python3 scripts/validate_manifest.py [moravec-controller.yaml] [--library]

With --library it also checks that the file `library` names exists and is what
stations load: a 64-bit x86-64 ELF shared object (Linux). The Moravec CLI runs
the same schema check in `moravec controller build` and `push`.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "schemas" / "controller-manifest.schema.json"

try:
    import jsonschema
    import yaml
except ImportError:
    sys.exit("missing dependencies: python3 -m pip install jsonschema pyyaml")


def check_library(path: Path) -> list[str]:
    if not path.is_file():
        return [f"library: {path} does not exist (build it first)"]
    header = path.read_bytes()[:20]
    if header[:4] != b"\x7fELF":
        kind = "a macOS (Mach-O) library" if header[:4] in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe") else "not an ELF file"
        return [f"library: {path} is {kind}; stations load Linux x86_64 shared libraries (see scripts/build-linux.sh)"]
    elf_class, data = header[4], header[5]
    endian = "<" if data == 1 else ">"
    elf_type, machine = struct.unpack(endian + "HH", header[16:20])
    problems = []
    if elf_class != 2 or data != 1 or machine != 0x3E:
        problems.append(f"library: {path} is not built for x86-64 (ELF machine 0x{machine:x})")
    if elf_type != 3:
        problems.append(f"library: {path} is not a shared object")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", nargs="?", default=str(ROOT / "moravec-controller.yaml"))
    parser.add_argument("--library", action="store_true", help="also check the built library")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    manifest = yaml.safe_load(manifest_path.read_text())
    schema = json.loads(SCHEMA.read_text())
    validator = jsonschema.Draft202012Validator(schema)
    problems = [
        f"{'.'.join(str(p) for p in error.absolute_path) or '(root)'}: {error.message}"
        for error in sorted(validator.iter_errors(manifest), key=lambda e: list(map(str, e.absolute_path)))
    ]
    if args.library and not problems and "library" in manifest:
        problems += check_library(manifest_path.parent / manifest["library"])

    if problems:
        print(f"{manifest_path}: invalid", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(f"{manifest_path}: valid {manifest['schema']} manifest ({manifest['name']}, {manifest['command']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
