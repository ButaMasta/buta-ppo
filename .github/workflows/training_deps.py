"""Downloads what the training build needs into a directory, for the OS it runs on: on Windows enough to compile and
link, on Linux enough to compile. Neither is enough to run.

    python training_deps.py cuda <version> <directory> [component ...]
        The CUDA Toolkit, from NVIDIA's redistributable archives: the components below (or those given), each checked
        against the SHA-256 in the release's manifest and merged into one toolkit directory. A component ending in
        ":dev" keeps only its headers and libraries (include/ and lib/): on Windows the import libraries, which linking
        reads; on Linux the libraries left empty, since compiling only checks they exist.

    python training_deps.py libtorch <url> <directory>
        LibTorch from its zip, with every shared library (.dll, .so) left empty. CMake only checks that they exist. On
        Windows the linker reads the import libraries (.lib), so this builds the same, and keeps under 100 MB of the
        6 GB. On Linux the linker would read the .so files themselves, so only compiling works.
"""
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

CUDA_REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
WINDOWS = os.name == "nt"
PLATFORM = "windows-x86_64" if WINDOWS else "linux-x86_64"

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
] + ([] if WINDOWS else ["cuda_nvrtc:dev"])  # LibTorch's CMake config links libnvrtc on Linux


def download(url, destination, sha256=None):
    """Downloads url to the file destination, checking its SHA-256 if one is given."""
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, open(destination, "wb") as file:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            file.write(chunk)
    if sha256 and digest.hexdigest() != sha256:
        sys.exit(f"{url}: SHA-256 {digest.hexdigest()}, but the manifest says {sha256}.")


def archive_entries(archive):
    """Yields (name, kind, open_or_link, executable) for each entry of a zip or tar archive: kind is "file"
    (open_or_link() opens it), "link" (open_or_link is the symlink's target) or "dir"."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zip_file:
            for info in zip_file.infolist():
                executable = bool((info.external_attr >> 16) & 0o111)
                yield (info.filename, "dir" if info.is_dir() else "file", lambda info=info: zip_file.open(info),
                       executable)
    else:
        with tarfile.open(archive) as tar:
            for member in tar:
                if member.isfile():
                    yield member.name, "file", lambda member=member: tar.extractfile(member), bool(member.mode & 0o111)
                elif member.issym():
                    yield member.name, "link", member.linkname, False
                elif member.isdir():
                    yield member.name, "dir", None, False
                else:
                    sys.exit(f"{archive}: unexpected entry {member.name}")


def safe(path):
    return not os.path.isabs(path) and ".." not in path.split("/")


def extract(archive, directory, keep=lambda path: True, empty=lambda path: False):
    """Extracts a zip or tar archive whose entries are all inside one top-level directory into directory, without that
    top level. Only files for which keep(path) is true are extracted, and those for which empty(path) is true as empty
    files. Symbolic links (in tar archives) are kept if they point inside the archive's directory, and so are
    executable files' permissions (nvcc and the tools it runs, on Linux)."""
    count = 0
    for name, kind, content, executable in archive_entries(archive):
        _, _, path = name.partition("/")
        if kind == "dir" or not path or not keep(path):
            continue
        if not safe(path):
            sys.exit(f"{archive}: unsafe path {name}")
        target = os.path.join(directory, *path.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if kind == "link":
            if not safe(os.path.normpath(os.path.join(os.path.dirname(path), content)).replace(os.sep, "/")):
                sys.exit(f"{archive}: link {name} points outside the archive")
            if os.path.lexists(target):
                os.remove(target)
            os.symlink(content, target)
        elif empty(path):
            open(target, "wb").close()
        else:
            with content() as source, open(target, "wb") as file:
                shutil.copyfileobj(source, file, 1 << 20)
            if executable and not WINDOWS:
                os.chmod(target, os.stat(target).st_mode | 0o111)
        count += 1
    return count


def is_shared_library(path):
    name = path.lower().rsplit("/", 1)[-1]
    return name.endswith((".dll", ".so")) or ".so." in name


def cuda(version, directory, components):
    with urllib.request.urlopen(f"{CUDA_REDIST}redistrib_{version}.json") as response:
        manifest = json.load(response)
    with tempfile.TemporaryDirectory() as temp:
        for component in components:
            name, _, kind = component.partition(":")
            archive = manifest[name][PLATFORM]
            path = os.path.join(temp, "archive")
            download(CUDA_REDIST + archive["relative_path"], path, archive["sha256"])
            if kind == "dev":
                count = extract(path, directory, keep=lambda p: p.startswith(("include/", "lib/")),
                                empty=lambda p: not WINDOWS and p.startswith("lib/"))
            else:
                count = extract(path, directory)
            os.remove(path)
            print(f"{name} {manifest[name]['version']}: {count} files")
    # The archives put Linux libraries in lib/, but nvcc looks in lib64/, as an installed toolkit has it.
    lib64 = os.path.join(directory, "lib64")
    if not WINDOWS and not os.path.lexists(lib64):
        os.symlink("lib", lib64)
    print(f"CUDA Toolkit {version} in {directory}")


def libtorch(url, directory):
    with tempfile.TemporaryDirectory() as temp:
        path = os.path.join(temp, "libtorch.zip")
        download(url, path)
        count = extract(path, directory, empty=is_shared_library)
    print(f"LibTorch ({count} files, shared libraries left empty) in {directory}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "cuda":
        cuda(sys.argv[2], sys.argv[3], sys.argv[4:] or CUDA_COMPONENTS)
    elif len(sys.argv) == 4 and sys.argv[1] == "libtorch":
        libtorch(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
