# Continuous Integration

`.github/workflows/ci.yml` checks that every change still builds on Linux and Windows:

| Job | What it does |
|---|---|
| Bot: Linux | Builds the RLBot bot with `deploy.py` and runs its [self-test](deploying.md#self-test). |
| Bot: Windows | The same on Windows, with MSVC. |
| Bot: Windows from Linux | Builds the Windows bot on Linux with cargo-xwin, then runs its self-test on Windows. |
| Bot: same play on every build | Checks that the three self-tests printed the same controls. |
| Training: Windows | Builds training and the bot library with MSVC, from Visual Studio's x64 developer environment, as the [build instructions](../README.md#build-instructions) do. |
| Training: Linux (compile only) | Compiles every source file of training and the bot library with GCC. It doesn't link, since linking reads LibTorch's full libraries (about 3 GB). The bot's Linux build links against the CPU LibTorch. |

GitHub's runners have no NVIDIA GPU, so nothing trains: the training jobs only check that the code builds. They download the CUDA Toolkit, from NVIDIA's redistributable archives, and LibTorch, keep only what a build reads (`.github/workflows/training_deps.py`), and cache it, so later runs skip the downloads.

**It's off by default.** GitHub Actions only runs for a copy of the repository hosted on GitHub (a fork, or your clone pushed to a repository of your own), and even there the jobs are skipped unless the repository's Actions variable `BUILD_CI` is `true`. A skipped run still shows in the Actions tab, but uses no minutes. To turn it on, set the variable under Settings → Secrets and variables → Actions → Variables, or with `gh variable set BUILD_CI --body true`. To run it once without turning it on, start "CI" by hand from the Actions tab.

When on, it runs for pushes to `main` and for pull requests that change code or builds: `src/`, `include/`, `rust_bridge/`, `CMakeLists.txt`, `cmake/`, `deploy.py`, or `.github/workflows/`. Changes to the docs alone don't run it. Public repositories don't pay for Actions minutes. In a private one, a run takes roughly 40 of the monthly minutes, since GitHub counts Windows minutes double, and more the first time, while the downloads are cached.

The self-tests need the collision meshes, which come from the `COLLISION_MESHES` repository secret (see `.github/workflows/collision_meshes.py` for how to make it). Without it, as in pull requests from forks, the builds still run and the tests are skipped. The Windows bot built on Linux is kept as the `bot-windows-cross` artifact of each run, without `model.pt` and `collision_meshes/`.

**Locally,** without GitHub: `python deploy.py --test` builds the bot for your OS and runs its self-test, and on Linux `python deploy.py --os windows --test` does the same for a Windows build under Wine.
