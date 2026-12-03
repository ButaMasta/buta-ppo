# Windows

Training, evaluation, visualizer mode, benchmark mode, and deploying all run natively on Windows. The build steps are in the [README](../README.md#build-instructions); this page covers what's different from Linux.

## Setup Problems

CMake checks for the common LibTorch mistakes and stops with a message saying what to fix:

- **A Debug LibTorch:** download the Release build (`libtorch-win-shared-with-deps-<version>.zip`, not the `-debug-` one).
- **A CPU-only LibTorch:** training needs a CUDA build (a version ending in `+cu<CUDA version>`). The CPU build is only for building the RLBot bot.
- **No CUDA Toolkit, or one whose major version doesn't match LibTorch's:** install the matching toolkit, or point `PATH` or `CUDA_PATH` at it.
- **Another LibTorch on `PATH`:** remove its `lib` directory from `PATH`, so CMake can't link that LibTorch's libraries with the headers of the one `LIBTORCH` names.
- **Visual Studio's own generator** (or another multi-configuration one): delete `build` and configure with `cmake -G Ninja -B build`.

Some problems it can't catch:

- **"No CMAKE_CXX_COMPILER could be found", or `cmake` "is not recognized":** CMake ran outside a Visual Studio developer environment (the second when Visual Studio's CMake is the only one installed). Configure again from the **x64 Native Tools Command Prompt for VS 2022**; the failed `build` directory doesn't need deleting. The Start menu's Developer PowerShell sets up the 32-bit tools by default. To use PowerShell, run `Launch-VsDevShell.ps1 -Arch amd64 -HostArch amd64` from Visual Studio's `Common7\Tools` directory instead.
- **Building from Git Bash:** Git Bash puts its own `link` command ahead of Visual Studio's linker, so the Rust build fails calling `/usr/bin/link`. Build from the command prompt above.
- **`cl : Command line error D8016 : '/RTC1' and '/O2' command-line options are incompatible`:** something configured `build` with the Debug build type, such as Visual Studio's Open Folder or VS Code's CMake Tools. The project sets its own flags and needs no build type, so configure from the command line with `cmake -G Ninja -B build` (after deleting `build`).
- **`buta_ppo.exe` reports a missing `VCRUNTIME140_THREADS.dll`:** LibTorch needs a recent Visual C++ runtime. Visual Studio installs one; otherwise install the latest from Microsoft (`https://aka.ms/vc14/vc_redist.x64.exe`).

Python is usually started with `py` on Windows, as in `py deploy.py`.

## Running

Run `build\buta_ppo.exe` from the project root. To stop training safely, press Ctrl+C or Ctrl+Break: the current update finishes, a checkpoint is saved, and the program exits. Closing the console window does the same, but Windows ends the process about 5 seconds later whether it's done or not, so Ctrl+C is the safer choice.

Explorer windows, antivirus scans, and sync tools open files briefly, which stops Windows from renaming or deleting them. Saving checkpoints, the PFSP pool, and evaluation results retries for up to 5 seconds when that happens, then stops with an error naming the likely causes. With Microsoft Defender at its default settings and an Explorer window open on `checkpoints`, no retries were needed. Keep the project out of folders a sync tool such as OneDrive watches.

The desktop shares the GPU's memory with training. The demo config peaks at about 2.9 GB of VRAM. If training runs out of memory, close other GPU-heavy programs or lower `target_steps_per_update`.

See [Telemetry](telemetry.md) for running TensorBoard on Windows.

## Performance

On the same machine (i5-14600K, RTX 5070, stock clocks), the demo config trains about 6% slower on Windows than on Linux: 478k steps per second against 507k. Training itself is no slower; the difference is in the rollout, where Windows' graphics driver adds about 150 µs of launch overhead to every rollout step.

- **The program sets up Windows itself.** It turns off Windows' priority boost for its own threads, which made training about 17% faster, and opts out of power throttling, which slows down programs in the background. There's nothing to configure.
- **Keep hardware-accelerated GPU scheduling on** (Settings → System → Display → Graphics; on by default on Windows 11). With it off, training was 4–6% slower.
- **Power settings:** the numbers above were measured with Windows' power mode set to Best performance. NVIDIA Control Panel's "Prefer maximum performance" made no difference.
- **CPU pinning** works as on Linux (see [Performance](performance.md)), with CPU ids as shown in Task Manager's CPU graph set to logical processors. It needs a machine with at most 64 logical CPUs. On the test machine, no pinned setup was meaningfully faster than unpinned.

## Linux and Windows Together

Checkpoints, PFSP pools, and evaluation results use the same files on both, so a run can move between Linux and Windows: a run trained on Linux resumes on Windows unchanged, and the text files Windows writes (with Windows line endings) read back on Linux.

Runs repeat exactly only on the OS they ran on. The C++ standard libraries on Linux and Windows draw different numbers from the same random seed, so the same config plays different episodes and evaluation games on each. Evaluation uses the same shipped Nexto ladder on both: a ladder calibrated on Windows differs from it about as much as ladders calibrated on Linux with other random seeds do, so ratings are comparable across the two.

A model trained on either OS deploys to either; see [Deploying to RLBot](deploying.md).
