#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""check_slim.py PACKAGE TAG LLAMA_PACKAGE LLAMA_MANIFEST: a slim package on the files of the paired llama.cpp CUDA package, put together
as Studio does it."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

NOTICES = {"LICENSE", "ggml.txt", "cutlass.txt", "UNSLOTH_BUILD.txt", "UNSLOTH_PREBUILT_INFO.json"}
PROGRAMS = {"sd-cli", "sd-server", "libstable-diffusion.so"}
WINDOWS = os.name == "nt"
if WINDOWS:
    PROGRAMS = {"sd-cli.exe", "sd-server.exe", "stable-diffusion.dll"}


def out(*cmd, **kw) -> str:
    p = subprocess.run([str(c) for c in cmd], stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", **kw)
    if p.returncode:
        sys.exit(f"ERROR: {cmd} exited {p.returncode}:\n{p.stdout}")
    return p.stdout


def linked(path: Path) -> tuple[set[str], set[str], set[str]]:
    """The libraries a file links, the ggml functions it needs, and all that it offers."""
    if WINDOWS:
        import pefile

        pe = pefile.PE(str(path), fast_load = True)
        pe.parse_data_directories([0, 1])
        dlls = {d.dll.decode(): d.imports for d in getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])}
        need = {i.name.decode() for name, imports in dlls.items() if "ggml" in name for i in imports}
        exports = pe.DIRECTORY_ENTRY_EXPORT.symbols if hasattr(pe, "DIRECTORY_ENTRY_EXPORT") else []
        return set(dlls), need, {s.name.decode() for s in exports if s.name}
    need, have = (
        {line.split()[-1] for line in out("nm", "-D", which, path).splitlines() if line.strip()}
        for which in ("--undefined-only", "--defined-only")
    )
    return set(re.findall(r"NEEDED.*\[(.+)\]", out("readelf", "-d", path))), {s for s in need if re.search(r"ggml|gguf", s)}, have


def main() -> None:
    package, tag, llama_package = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    manifest = json.loads(Path(sys.argv[4]).read_text())
    work = Path(tempfile.mkdtemp())
    shutil.unpack_archive(package, work / "slim")
    shutil.unpack_archive(llama_package, work / "llama")
    root = work / "slim" / package.stem
    ours = [p for p in sorted(root.iterdir()) if p.name not in NOTICES]
    cpu = {p.name for p in ours if re.match(r"(lib)?ggml-cpu", p.name)}
    if {p.name for p in ours} - cpu - {"vcomp140.dll"} != PROGRAMS or not cpu:
        sys.exit(f"ERROR: unexpected contents: {[p.name for p in ours]}")

    info = json.loads((root / "UNSLOTH_PREBUILT_INFO.json").read_text())
    commit = json.loads((work / "llama" / "UNSLOTH_PREBUILT_INFO.json").read_text())["source_commit"]
    if (info["requires_ggml_tree"], commit) != (manifest["ggml_tree"], manifest["source_commit"]):
        sys.exit(f"ERROR: built for ggml {info['requires_ggml_tree']}, {llama_package.name} is {commit}, the release {manifest['source_commit']} with ggml {manifest['ggml_tree']}")
    for p in (work / "llama").iterdir():
        if re.match(r"(lib)?ggml(-base|-cuda)?\.|libomp", p.name):
            shutil.copy2(p, root / p.name)
    sonames = info["requires_ggml_sonames"]
    missing = [n for n in sonames if not (root / n).is_file()]
    names, openmp = {p.name.lower() for p in ours}, []
    offered = set().union(*(linked(p)[2] for p in [*ours, *(root / n for n in sonames if n not in missing)]))
    # The PC has what llama.cpp's CUDA file links, and the driver.
    cuda = {"libcuda.so.1", "nvcuda.dll"} | linked(next(p for p in root.iterdir() if re.match(r"(lib)?ggml-cuda", p.name)))[0]
    for p in ours:
        libraries, need, _ = linked(p)
        host = {n for n in libraries if re.match(r"(lib)?(cu|nv)", n)}
        print(f"{p.name}: {len(need)} functions of ggml, links {sorted(host)}")
        missing += [f"{p.name}: {n}" for n in sorted(need - offered) + sorted(host - cuda)]
        openmp += [f"{p.name}: {n}" for n in libraries if re.match(r"(vc|lib)omp.*\.dll", n, re.I) and n.lower() not in names]
    # Not from the llama.cpp package or the runner's System32: a PC may lack it.
    if openmp:
        sys.exit("ERROR: the package lacks its own OpenMP library\n" + "\n".join(openmp))
    if missing:
        sys.exit("ERROR: the llama.cpp package lacks\n" + "\n".join(missing))

    env = dict(os.environ)
    if WINDOWS:
        env["PATH"] = f"{env['CUDA_PATH']}\\bin\\x64;{env['PATH']}"
    else:
        limit = tuple(int(x) for x in info["min_os"].removeprefix("glibc-").split("."))
        for p in ours:
            newest = max(tuple(int(x) for x in v.split(".")) for v in re.findall(r"GLIBC_([\d.]+)", out("objdump", "-T", p)))
            if newest > limit:
                sys.exit(f"ERROR: {p.name} needs glibc {newest}, over {info['min_os']}")
        # The runner has no driver: the toolkit's stub stands in for it and reports no card.
        (work / "nodriver").mkdir()
        (work / "nodriver" / "libcuda.so.1").symlink_to(Path(env["CUDA_PATH"]) / "lib/stubs/libcuda.so")
        env["LD_LIBRARY_PATH"] = f"{work / 'nodriver'}:{env.get('LD_LIBRARY_PATH', '')}"
    cli, server = (root / f"sd-{n}{'.exe' if WINDOWS else ''}" for n in ("cli", "server"))
    for p in (cli, server):
        p.chmod(0o755)  # lost by unpack_archive
    version, devices = out(cli, "--version", env = env), out(cli, "--list-devices", env = env)
    out(cli, "--help", env = env)
    out(server, "--help", env = env)
    print(version, devices)
    if tag not in version or "CPU" not in devices:
        sys.exit(f"ERROR: --version lacks {tag}, or --list-devices lacks the CPU")
    shutil.rmtree(work, ignore_errors = True)
    print(f"{package.name}: ok on {llama_package.name}")


main()
