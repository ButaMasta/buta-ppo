"""Downloads what the Windows training build needs to compile and link, though not to run, into a directory:

    python training_deps.py cuda <version> <directory> [component ...]
        The CUDA Toolkit, from NVIDIA's redistributable archives: the components below (or those given), each checked
        against the SHA-256 in the release's manifest and merged into one toolkit directory. A component ending in
        ":dev" keeps only its headers and import libraries (include/ and lib/), not its DLLs.

    python training_deps.py libtorch <url> <directory>
        LibTorch from its zip, with every DLL left empty. CMake only checks that LibTorch's DLLs exist, and the linker
        reads the import libraries (.lib), so this builds the same, and keeps under 100 MB of the 6 GB.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

CUDA_REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"

# What CMake's CUDA support, LibTorch's CMake config and the CUDA headers the sources include need.
CUDA_COMPONENTS = [
    "cuda_nvcc",
    "cuda_crt",            # nvcc's host headers (crt/), split from cuda_nvcc in CUDA 13
    "libnvvm",             # cicc, nvcc's device compiler
    "cuda_cudart",
    "cccl",                # nv/target and libcu++, which the CUDA headers include
    "libcublas:dev",       # cublas_v2.h, cublasLt.h, and the next two: included by LibTorch's CUDA headers
    "libcusparse:dev",
    "libcusolver:dev",
]


def download(url, destination, sha256=None):
    """Downloads url to the file destination, checking its SHA-256 if one is given."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, open(destination, "wb") as file:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            file.write(chunk)
    if sha256 and digest.hexdigest() != sha256:
        sys.exit(f"{url}: SHA-256 {digest.hexdigest()}, but the manifest says {sha256}.")


def extract(archive, directory, keep=lambda path: True, empty=lambda path: False):
    """Extracts a zip whose files are all inside one top-level directory into directory, without that top level. Only
    files for which keep(path) is true are extracted, and those for which empty(path) is true as empty files."""
    count = 0
    with zipfile.ZipFile(archive) as zip_file:
        for info in zip_file.infolist():
            if info.is_dir():
                continue
            _, _, path = info.filename.partition("/")
            if not path or not keep(path):
                continue
            if os.path.isabs(path) or ".." in path.split("/"):
                sys.exit(f"{archive}: unsafe path {info.filename}")
            target = os.path.join(directory, *path.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if empty(path):
                open(target, "wb").close()
            else:
                with zip_file.open(info) as source, open(target, "wb") as file:
                    shutil.copyfileobj(source, file, 1 << 20)
            count += 1
    return count


def cuda(version, directory, components):
    with urllib.request.urlopen(f"{CUDA_REDIST}redistrib_{version}.json") as response:
        manifest = json.load(response)
    with tempfile.TemporaryDirectory() as temp:
        for component in components:
            name, _, kind = component.partition(":")
            archive = manifest[name]["windows-x86_64"]
            path = os.path.join(temp, "archive.zip")
            download(CUDA_REDIST + archive["relative_path"], path, archive["sha256"])
            if kind == "dev":
                count = extract(path, directory, keep=lambda p: p.startswith(("include/", "lib/")))
            else:
                count = extract(path, directory)
            os.remove(path)
            print(f"{name} {manifest[name]['version']}: {count} files")
    print(f"CUDA Toolkit {version} in {directory}")


def libtorch(url, directory):
    with tempfile.TemporaryDirectory() as temp:
        path = os.path.join(temp, "libtorch.zip")
        download(url, path)
        count = extract(path, directory, empty=lambda p: p.lower().endswith(".dll"))
    print(f"LibTorch ({count} files, DLLs left empty) in {directory}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "cuda":
        cuda(sys.argv[2], sys.argv[3], sys.argv[4:] or CUDA_COMPONENTS)
    elif len(sys.argv) == 4 and sys.argv[1] == "libtorch":
        libtorch(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
