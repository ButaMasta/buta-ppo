### Current Unreleased Changes
1. The two GitHub Actions workflows are now one, `.github/workflows/ci.yml` ("CI"), which also compiles training on Linux, so every change to code or builds is checked to build on Linux and Windows. See [Continuous Integration](docs/ci.md).
    - It runs when the Actions variable `BUILD_CI` is `true`, which replaces `BOT_CI` and `TRAINING_CI`, or when started by hand.
    - It now also runs for changes to `src/main.cpp`, which the training builds compile, and to anything in `.github/workflows/`. Changes to the docs alone still don't run it.
    - Non-breaking. A fork or copy that turned on `BOT_CI` or `TRAINING_CI` sets `BUILD_CI` instead.
2. `create_random_state_setter` now takes a `RandomStateOptions` struct instead of three `bool`s, so a config says what it randomizes, e.g. `create_random_state_setter({.cars_on_ground = true})`. See [Configuration](docs/configuration.md).
    - The fields are `random_ball_speed`, `random_car_speed` and `cars_on_ground`, with the same meanings as the old arguments. The defaults (`true`, `true`, `false`) are fully random.
    - Breaking for configs that call it. `create_random_state_setter(a, b, c)` becomes `create_random_state_setter({.random_ball_speed = a, .random_car_speed = b, .cars_on_ground = c})`. The states it sets are unchanged.
3. Removed `PPOConfig::target_kl`, which nothing read: training never stopped early on KL.
    - Breaking only for configs that set it. Delete the line; training is unchanged.

### Releases
#### 0.4.0
1. Training now runs natively on Windows 11 with Visual Studio 2022 (MSVC): training, evaluation against Nexto, ladder calibration, visualizer mode, benchmark mode, CPU pinning, TensorBoard, deploying, and stopping with a checkpoint. See [Windows](docs/windows.md) and the [Build Instructions](README.md#build-instructions).
    - Build from the x64 Native Tools Command Prompt for VS 2022, with the Release CUDA LibTorch for Windows set through `setx LIBTORCH` and a CUDA Toolkit of the same major version. The first build copies LibTorch's DLLs (about 3 GB) next to `buta_ppo.exe`. CMake stops with a message for a Debug or CPU-only LibTorch, a missing or mismatched CUDA Toolkit, and a multi-configuration generator such as Visual Studio's.
    - On the same machine (i5-14600K, RTX 5070, stock clocks) the demo config trains at about 480k steps per second on Windows against 510k on Linux. The difference is the graphics driver's launch overhead in the rollout. The program turns off Windows' priority boost for its threads, which made training about 17% faster, and opts out of power throttling, so there's nothing to set up.
    - Ctrl+C, Ctrl+Break and closing the console window finish the current update and save a checkpoint. Saving checkpoints, the PFSP pool and evaluation results retries for up to 5 seconds while another program, such as Explorer or an antivirus scan, has a file open.
    - CPU pinning takes the logical processor ids Task Manager shows, on machines with at most 64 logical CPUs.
    - Checkpoints, PFSP pools and evaluation results move between Linux and Windows. Clones keep LF line endings on every OS (`.gitattributes`), and the text files the framework reads accept either line ending. Runs repeat exactly only on the OS they ran on, since the C++ standard libraries of the two draw different numbers from the same seed. Evaluation uses the shipped Nexto ladder on both: a ladder calibrated on Windows differs from it no more than ladders calibrated on Linux with other seeds.
    - Added a GitHub Actions workflow that compiles and links training and the bot library on Windows (`.github/workflows/training.yml`). Like the bot CI it's off by default: it runs when the Actions variable `TRAINING_CI` is `true`, or by hand.
    - Non-breaking. A `main.cpp` from 0.3.x still builds and trains on Linux. To train on Windows, or to keep up with the demo config, take the new lines: the `std::signal` calls and their handler became `buta_ppo::platform::install_stop_handler(g_stop_training);` (`#include "platform/process.hpp"`), which also handles Ctrl+Break and closing the window, and the `std::locale("en_US.utf8")` block became `buta_ppo::util::use_thousands_separators(std::cout);` (`#include "util/console.hpp"`), which doesn't depend on an installed locale. The optimizer line now uses float literals, `OptimizerConfig::muon(3e-4f, 3e-4f, 0.01f)` (MSVC warns about the old ones; the values are the same). Custom code that included `util/thread_affinity.hpp` or `util/cpu_topology.hpp` now includes `platform/cpu.hpp`.
2. The RLBot bot can now be built for Windows, natively or from Linux with `python deploy.py --os windows`. See [Windows](docs/deploying.md#windows).
    - On Windows, `deploy.py` builds with MSVC. From Linux it cross-compiles with cargo-xwin, using the Windows CPU LibTorch from `LIBTORCH_WINDOWS`; the first such build needs `--accept-msvc-license`, since it downloads Microsoft's C runtime and Windows SDK.
    - The bot is built against a CPU LibTorch for its OS, named by the new `LIBTORCH_CPU`, or against `LIBTORCH` without it, so Linux deploys work as before. Training's CUDA LibTorch works too, but `bot/libs/` then also gets CUDA libraries the bot doesn't use (the CUDA runtime on Linux, about 16 MB; only CUPTI on Windows, 3 MB). `LIBTORCH_WINDOWS` is only for building a Windows bot on Linux, and `deploy.py` stops with an error if it's set on Windows. `deploy.py` prints which LibTorch it builds against, and warns if its version differs from `LIBTORCH`'s. See [Which LibTorch](docs/deploying.md#which-libtorch).
    - `bot/libs/` gets the LibTorch DLLs the bot needs and Microsoft's Visual C++ runtime DLLs (from Microsoft's latest installer, or `MSVC_RUNTIME_DIR`), so the bot runs on Windows 10 or newer without installing anything. `bot/bot.toml`'s `run_command` now starts `buta_ppo_bot.exe`.
    - The bot's C++ library now links its own copy of the Rust bridge, as training does, so obs code can call any bridge function and the bot still builds. It costs about 13 ms and 5 MiB at startup.
    - Added `buta_ppo_bot --self-test [model]` and `deploy.py --test`, which check the bot runs without RLBot or the game. Without a model, the self-test writes a small 1v1 test model with seeded random weights. See [Self-Test](docs/deploying.md#self-test).
    - Added a GitHub Actions workflow that builds the bot for Linux, for Windows on Windows and from Linux, and checks all three play the same. It's off by default: it runs only for repositories hosted on GitHub whose Actions variable `BOT_CI` is `true`, or by hand. See [Continuous Integration](docs/deploying.md#continuous-integration).
    - Non-breaking. Run `deploy.py` again to rebuild the bot; an older `bot/` keeps working as it is. Building the bot by hand with Cargo now needs `cargo build --release -p rust_bridge` first (`deploy.py` and `ninja -C build` do this).
3. Replaced the `tensorboard_logger` dependency with a small built-in event file writer, so building no longer needs Protobuf, Abseil, or a download at configure time.
    - The event files keep the same format, name and location. Existing logs keep working, and new runs append to them.
    - A run killed mid-write (a crash, an out-of-memory kill, a power loss) could leave an unfinished record at the end of the log, and TensorBoard then never showed anything appended after it. The next run now removes that record and prints a `[WARN]`. If a record is damaged anywhere else, the bytes from there on are moved to `logs/<bot_name>.damaged-<time>` and the rest of the log stays readable.
    - Logs reach the file after every TensorBoard log and evaluation instead of every 60 seconds, and a failed write now prints a `[WARN]` instead of being ignored.
    - Non-breaking. Protobuf and Abseil can be uninstalled if nothing else needs them.
4. Updated the tested LibTorch to 2.15.0 (the CUDA 13.4 build, `+cu134`).
    - Runs trained with 2.14 resume unchanged, and the shipped Nexto ladder stays valid: its calibration gives identical numbers on both. Results against snapshot anchors can differ slightly, since new GPU kernels can flip near-tie action choices.
    - Non-breaking. To update, download 2.15.0, point `LIBTORCH` at it and configure again (step 3 of the build instructions). For the bot, also update the CPU LibTorch in `LIBTORCH_CPU` or `LIBTORCH_WINDOWS` if you use one.
5. CMake now always links the libraries of the LibTorch that `LIBTORCH` names.
    - Before, configuring an existing `build` again after pointing `LIBTORCH` at another LibTorch kept the old one's `libtorch` and `libc10` libraries and linked them with the new headers. Another LibTorch's `lib` directory on the library search path (`LIB`, or `PATH` on Windows) could also take precedence.
    - Non-breaking.
6. Visualizer mode now plays at real speed, 120 ticks per second. Before, each tick waited a fixed 8.33 ms after its own work, so play ran about 3% slow on Linux and 7% slow on Windows. After a stall of more than 100 ms (a paused or dragged window) it carries on from there instead of catching up.
    - Non-breaking. Only render mode changes.
7. Stopping benchmark mode works better: on Linux, Ctrl+C at the "Run the benchmark?" prompt now cancels at once instead of after Enter, and a stop mid-run no longer leaves the results printed on the progress line or the main thread pinned.
    - Non-breaking.
8. Writing the evaluation results, the PFSP pool's state and a calibrated Nexto ladder now stops with an error if the file couldn't be written completely, for example on a full disk. Before, the incomplete file replaced the previous one.
    - Non-breaking.
9. Documentation updates.
    - The README gives prerequisites and build steps for each OS, a "Tested with" table per OS, and where the collision meshes come from (dumped with RLArenaCollisionDumper).
    - The README's speed figures are now measured at stock GPU clocks (about 510k steps per second on Linux, 480k on Windows). The earlier 580k came from an overclocked GPU.
    - TensorBoard runs from the project root with `--logdir logs`, at `http://localhost:6006/`. `--host 0.0.0.0`, which serves it to the whole network, is now an option instead of part of the command. The Windows steps work in a command prompt and in PowerShell.
    - CPU pinning: benchmark mode measured no pinned setup meaningfully faster than unpinned on the test machine, on either OS, so the docs and `RunnerConfig`'s comment no longer claim a gain on hybrid CPUs.
    - Non-breaking. Docs only.

#### 0.3.2
1. The deployed bot now picks up players who join after it started, and holds neutral controls while it can't play. See [Deploying to RLBot](docs/deploying.md).
    - Before, the enricher rejected every packet holding a player it wasn't built with, so a player joining mid-match stopped the bot from choosing actions and it held its last controls. It now adds the players who joined and rebuilds the enricher.
    - While it can't play (a team grows past `max_players_per_team`, or the game state can't be mirrored in RocketSim), it holds neutral controls, prints why, and plays again once it can.
    - Non-breaking. Run `deploy.py` again to get it. The model is unchanged.
2. Added viewer keys and `RunnerConfig::render_setter_distributions`, for looking at state setters in render mode. See [Viewer Keys](docs/visualizer.md#viewer-keys).
    - While the viewer follows a car, `Backspace` starts a new episode and `F4` replays the start of the current one, from the same setter and the same state.
    - `render_setter_distributions` starts every render episode from the listed setters instead of `setter_distributions`. Empty, the default, uses `setter_distributions`.
    - Non-breaking. Only render mode changes, and training is unaffected.
3. Added metrics that read reward values, so a metric can count what a reward already judges without computing it again. See [Extending the Framework](docs/extending.md).
    - A metric names reward entries in `MetricFunction::reward_inputs`, and `reward_value(i, agent)` gives what the `i`-th entry's function returned for the agent on the current tick, before its weight and `RewardOptions`, or `std::nullopt` when no reward entry has that name.
    - Only the entries some metric names are recorded each tick, so metrics without reward inputs cost nothing extra.
    - Non-breaking. Existing metrics work unchanged, and the rewards agents receive are the same.
4. Added `MetricOptions` and `RunnerConfig::metric_env_share`, which limit where a metric is computed, since metrics run every tick for every measured agent. See Metric Options in [Configuration](docs/configuration.md).
    - `layouts` computes an entry only in the listed match layouts, which also makes any metric loggable per layout.
    - `env_share` (or `metric_env_share` for entries without their own) computes an entry in `max(1, round(share × n))` of each layout's `n` envs, spread evenly over its self-play envs and over its PFSP envs. A metric's curve then comes from fewer samples.
    - Shares outside `(0, 1]` and layouts with an empty team stop training at startup, and an entry whose layouts no match distribution plays prints a `[WARN]`.
    - Non-breaking. Without options, every entry is computed in every env as before.
5. `deploy.py` can now be given `bot/model.pt` as the checkpoint, to rebuild the bot and keep its model. Before, it failed copying the file onto itself.
    - Non-breaking.
6. Documented three existing behaviors: `car_hit_ball` is set on every tick of contact rather than once per touch, `entropy_coef` scales the raw entropy rather than the entropy divided by `ln(valid actions)`, and snapshots evicted from the PFSP pool can't be restored by a rollback.
    - Non-breaking. Docs only.

#### 0.3.1
1. Added training plans, which train through a list of stages in one process, each changing the config and training up to a lifetime step count, so a run can follow a curriculum unattended (add rewards in phases, lower the learning rate, shift the match or state setter weights). See [Training Plans](docs/training.md#training-plans).
    - `run_training_plan(config, stages, stop_flag, checkpoint_dir)` in `src/rl/training_plan.hpp` runs in place of `runner.run`. Each `TrainingStage {name, until_steps, apply}` lists only what it changes from the stage before. Each stage builds a fresh runner that resumes from the latest checkpoint, the same as stopping and restarting with the changed config, so the model, optimizer state, PFSP pool and evaluation carry over.
    - On startup the plan picks the stage the latest checkpoint is in, so a stopped or crashed plan carries on when run again. Every stage's config is built first, and a stage that changes `bot_name`, `ac_cfg`, `max_players_per_team` or the mode fails at startup.
    - An optional last argument, `max_steps`, limits the steps trained in one launch, so a long plan can be trained in pieces. `0`, the default, trains to the plan's end.
    - Added `RunnerConfig::train_until_steps`, which plans use for each stage's end and which also works on its own: training stops after the update that reaches it and saves a checkpoint, and a start at or past it trains nothing and saves nothing. `0`, the default, has no limit.
    - `latest_checkpoint_steps(dir, bot_name)` is now public.
    - Fixed: the main thread stayed pinned to `main_thread_cpus` after training ended, so a second runner in the same process failed its CPU check on `worker_cpus`. It now gets its CPUs back when training returns.
    - The CUDA cache is emptied between stages, since the next runner's graph captures can't use memory the previous runner left cached. Without it, a large network ran out of GPU memory at the first stage change.
    - Non-breaking. `train_until_steps` defaults to off, and `runner.run` works as before.
2. Added a learning rate schedule, `PPOConfig::lr_schedule`, which multiplies every learning rate in `ppo_cfg.optimizer` by a factor that changes with lifetime steps, so the ratios between sections and groups stay as set. See [Learning Rate Schedule](docs/configuration.md#learning-rate-schedule).
    - `LrSchedule::linear`, `LrSchedule::exponential` and `LrSchedule::cosine` take `(start_steps, end_steps, start_scale, end_scale)`. The schedule holds its start scale before its start and its end scale after its end. The default is 1 throughout.
    - The learning rates used to be constants baked into the captured training graph, so they could only change with a restart. The scale is now a GPU value the graph reads on every replay, set before each update, so it changes smoothly, and a resumed run or a training plan stage picks it up from its step count.
    - Logged as `Policy/LR_Scale`, and printed under each update as `LR Scale` while a schedule is set.
    - Non-breaking. At the default scale of 1, Adam, AdamW and Muon updates are bit-identical to before. Breaking only for custom code calling `build_optimizers`, which now takes a `lr_scale` tensor.
3. Added stop conditions, `RunnerConfig::stop_condition`, which check the telemetry as it's logged and stop a run that went wrong while nobody was watching. See [Stop Conditions](docs/training.md#stop-conditions).
    - The condition gets a `TelemetryPoint` (the values just logged, by TensorBoard tag, with the steps they cover) and the config training runs with. It's called after every TensorBoard log and every evaluation. Returning a reason stops training the way Ctrl+C does: the update finishes, a checkpoint is saved, and a training plan ends instead of moving to its next stage.
    - The reason is printed, repeated in the warning summary, and appended with the time and step to `<bot_name>.stops.txt` next to the event file.
    - Non-breaking. It's empty by default, and the event file is written exactly as before.
4. Added `RunnerConfig::run_name`, which puts the event file in `logs/<run_name>/` so TensorBoard shows each run under its own name instead of every run as ".". Subdirectories are allowed. An absolute path or a `..` component fails at startup.
    - Non-breaking. Empty, the default, keeps `logs/<bot_name>.tfevents`. Checkpoints don't depend on it.
5. Training is faster for networks with an odd layer input width, such as an odd obs size. Under bf16 autocast, a row of an odd number of bf16 values is only 2-byte aligned, which sends cuBLAS to slower kernels. Such layers now get their input and weight zero-padded to a multiple of 8 before the multiply, which made a training minibatch with an odd obs size about 4% faster, as fast as an even one.
    - The weight keeps its shape, so models, checkpoints and the deployed bot are unchanged. Rollout inference, evaluation, render and the CPU bot take the old path.
    - Non-breaking. For odd widths, training is no longer bit-identical to before, only equal up to bf16 rounding. Even widths are unaffected.
6. Training uses less GPU memory. The warmup passes before each CUDA graph capture left their activations cached, where the graph can't use them and nothing else needs them again, so they stayed reserved for the whole run. The cache is now emptied just before each capture, about 1.8 GiB less for a large network with 50k-row minibatches.
    - Non-breaking.
7. `ActorCriticConfig::use_layer_norm` now defaults to `true`, the value the demo config and the docs use.
    - Before, it had no default. Left unset, it was an uninitialized bool: the network built and trained, but `save_model` wrote the raw byte into `model.pt`, so every load failed with "Unknown opcode for unpickling", and resuming, deploying and the next training plan stage all failed.
    - Non-breaking. Configs that set it train exactly as before. Configs that leave it unset now get layer norm.

#### 0.3.0
1. LayerNorm during autocast now correctly interprets features in bf16 since internally on the version of libtorch compiled with the project this is computed in fp32 for the accumulations so there is no noticeable precision loss, just faster compute times skipping the cast prior.
    - Non-breaking.
    - Training uses about 2.3× less VRAM, since activations saved for backward are no longer fp32 copies.
2. Truncated value calculation with rewards is now deferred to happen once per rollout versus the prior setup which was once per step.
    - Non-breaking. No changes here impact the user.
3. Added a rollout bottleneck diagnostic and optional CPU pinning.
    - The console prints `Phys Wait`, the share of the rollout the main thread spent waiting for the env workers, and TensorBoard logs it as `Performance/Rollout_Physics_Wait` (a fraction). A high value means physics is the limit, and a low one means the main thread is.
    - `RunnerConfig::main_thread_cpus` and `RunnerConfig::worker_cpus` pin the main thread and the env workers to lists of logical CPU ids. Both default to empty, which leaves the threads unpinned as before. A CPU this process can't run on fails at startup, and lists that share a CPU print a `[WARN]`.
    - Non-breaking. Existing configs run unpinned, as before.
4. Added a benchmark mode that finds the fastest thread count, CPU pinning, and env count for a config on the current machine.
    - `RunnerConfig::benchmark = true` measures instead of training, then prints a table and the recommended config values to paste in. Values the automatic settings already give are printed as `0`, and empty CPU lists mean unpinned. It asks for confirmation first, takes a few minutes, and loads, saves, and logs nothing. Each config runs real training updates, so the SPS shown are what training gets.
    - Each config runs under a light workload (a fresh policy) and a heavy one (scripted ball-chasing cars with extra ball predictions), since a bot's speed swings between the two as it learns to play the ball.
    - It recommends the configured env count unless one nearby scores at least 5 points higher, and the fastest unpinned CPU setup when it is within 2 points of a pinned one.
    - Non-breaking. It defaults to off, and training runs as before. The TensorBoard log file is now opened when training starts instead of when the runner is constructed.
5. Replaced `RunnerConfig::num_envs_per_thread` with `num_envs` and `target_steps_per_agent`, and made the thread count automatic.
    - `num_envs` sets the total env count, which no longer has to be a multiple of `num_threads`, since workers already take envs one at a time.
    - With `num_envs = 0` (the default), the env count is picked so each learner agent collects about `target_steps_per_agent` steps per update (default `100`).
    - `num_threads = 0` (the default) uses one worker per CPU in `worker_cpus`, or when that's empty, one per CPU the process may run on except one, so the main thread has a CPU of its own.
    - Breaking: configs that set `num_envs_per_thread` no longer compile. Set `num_envs` to the old `num_envs_per_thread * num_threads` to keep the same env count, or `target_steps_per_agent` to the steps per agent you want.
6. Added env cost telemetry to TensorBoard, aggregated over each log window like the other tags.
    - `Performance/Env_Step_Microseconds`: worker time per env step, including resets and copying out the results.
    - `Performance/Touch_Ticks_Per_Env_Step` and `Performance/Repredictions_Per_Env_Step`: ticks with a ball touch and full ball predictions per env step. A bot that keeps touching the ball costs about twice as much per step as a fresh one, mostly in ball prediction, so these explain most SPS drops during training.
    - Non-breaking.
7. Training warns when the CPU setup leaves speed unused, once per run each, judged from the median `Phys Wait` of the last 20 updates.
    - Physics is the limit (30% and up) while 2 or more CPUs have no env worker.
    - The main thread is the limit (10% and below) while it's unpinned and shares every CPU with the workers.
    - Non-breaking. Setups recommended by the benchmark trigger neither.
8. Warnings no longer scroll away under the update prints.
    - Every update ends with a ` | Warnings:` line listing a short label for each warning so far and when it was raised, and the full warnings are printed again when training ends.
    - Covers the reward config, CPU pinning, unusable optimizer state, and rollout bottleneck warnings.
    - Non-breaking.
9. The RLBot bot library now rebuilds when any C++ header or CMake file changes, not only when one of four `.cpp` files does.
    - Before, editing a header such as `default_obs.hpp` (which holds the obs coefficients) or `ffi.h` left the old `libbuta_ppo_bot.so` in place, so a deployed bot could build a different obs from the one it was trained on without any error.
    - `deploy.py` now copies the most recently built `libbuta_ppo_bot.so` and prints its path and build time. It used to copy whichever copy it found first, and Cargo keeps older copies from earlier builds next to the current one.
    - Non-breaking. Editing training-only C++ files now also reruns the bot build step, which adds a second or two to builds. Redeploy existing bots to make sure they use an up-to-date library.
10. Models are now checked against the configured network when they're loaded: resuming training, the PFSP pool, and the RLBot bot.
    - Every weight in the file must exist in the network with the same shape, and the other way around. A mismatch fails with an error naming the first weight that differs, e.g. `'shared_mlp.0.weight' has shape [1280, 226] in the file but [1280, 195] in the network`.
    - Before, `torch::load` took on the file's shapes without checking. A resume after changing `ac_cfg`, or a bot whose `bot_api.cpp` settings didn't match its checkpoint, either failed at the first forward pass (the bot then sent no inputs every tick) or silently ran the checkpoint's network instead of the configured one.
    - Weights are read onto the network's device, so resuming from a checkpoint saved on another device (e.g. the CPU) works too. The bot already did this.
    - Non-breaking for matching checkpoints. Resolution for a mismatch: on resume, change `bot_name` or move the old checkpoints to start fresh. In the bot, set `bot_api.cpp` to the config the checkpoint was trained with. A PFSP snapshot that doesn't match is skipped with a message.
11. Hardening and small fixes.
    - `SIGTERM` now stops training like Ctrl+C: the current update finishes and a checkpoint is saved. Before, process managers (`systemctl stop`, `docker stop`, Slurm) killed the run and lost everything since the last checkpoint.
    - A `[WARN]` when `num_minibatches` doesn't divide the steps per update evenly and the rollout grows by more than 5% to make it fit. It names the nearest minibatch count that needs no growth. Some counts used to grow the steps, time and memory per update several times over without a message.
    - Errors instead of silent corruption for invariants that hold today but were only implied: the training graph checks that every minibatch has the size it was captured with, and `DefaultAction` checks that its loops build exactly `ACTION_SPACE_SIZE` actions.
    - The tensorboard_logger patch fails the configure if `add_scalar` doesn't come out with a 64-bit step, so a changed upstream signature can't silently bring back negative steps past 2^31.
    - `rs_arena_set_car_controls` ignores an out of range car index, like `rs_arena_set_car_state`, instead of panicking and aborting the process.
    - Corrected the path comments at the top of 10 source files.
    - Non-breaking.
12. The no-touch timeout and the episode time limit are now config values, `RunnerConfig::no_touch_timeout_seconds` (default `10`) and `RunnerConfig::episode_time_limit_seconds` (default `150`). Both used to be fixed.
    - `0` turns a limit off. A negative or non-finite value stops training at startup, and a no-touch timeout longer than the time limit prints a `[WARN]`, since it can never end an episode.
    - Non-breaking. The defaults match the old fixed values, so existing configs behave the same.
13. `util::math::euler_to_mat3` now uses the game's angle convention, the same as RLBot's `Rotator`, RLGym, and RocketSim: positive pitch raises the nose, positive yaw turns toward the car's right, and positive roll lowers its right side. Added `util::math::mat3_to_euler`, its inverse, for working in angles in setters, rewards, and metrics.
    - Before, it used the textbook right-handed convention, which has the opposite sign for pitch and roll, so a setter asking for the nose 30° up got it 30° down.
    - Breaking for custom code that calls `euler_to_mat3` with a nonzero pitch or roll. Resolution: to keep the old orientation, negate both, `euler_to_mat3(-pitch, yaw, -roll, ...)`. Code that passes angles from RLBot or RLGym needs no change, and is now correct.
    - The built-in random state setter is unaffected: its pitch and roll ranges are symmetric, so it spawns the same distribution of orientations as before. Existing checkpoints are unaffected.
14. Each rollout step's results are now written into the rollout buffer by one replay of a CUDA graph per env group, in place of 11 separate GPU operations launched from the main thread.
    - The demo config trains about 1% faster on an i5-14600K with an RTX 5070. Setups where the main thread is the limit (a low `Phys Wait`) gain the most, and setups where physics is the limit gain nothing.
    - The rollout buffer, advantages, and training come out bit-identical to before. The graph tracks the buffer step on the GPU, and that count is checked against the CPU's at the end of every rollout, so a step written twice or not at all stops training with an error instead of leaving stale data in the buffer.
    - Non-breaking.
15. The per-tick arena state read is cheaper: clearing the state before each read now costs a fraction of what it did, with every field read exactly as before.
    - Setups where physics is the limit (a `Phys Wait` around 50% or more) train about 0.7% faster.
    - Non-breaking.
16. Saved models now store the settings they were trained with (the `ac_cfg` network config, `max_players_per_team`, and `ticks_per_step`), and the RLBot bot sets itself up from them, so its settings no longer have to be matched to the training config by hand.
    - `src/bot_api.cpp` and `rust_bridge/src/main.rs` no longer hardcode the layer sizes, layer norm, max players per team, or tick skip. One build of the bot runs any model, and prints the settings it read on startup. A bot built from obs or action code whose obs or action size differs from the model's stops at startup with both sizes.
    - `python deploy.py` now also copies the model and the collision meshes into `bot/`. By default it deploys the latest checkpoint; pass a checkpoint directory or a `.pt` file (such as a PFSP pool snapshot) to deploy another, and `--bot <bot_name>` when `checkpoints/` holds more than one bot.
    - The bot runs the model named by the first argument of its run command, or `model.pt` without one, so copies of `bot.toml` can put several versions of a bot in RLBot.
    - Resuming training from a checkpoint with a different network config or `max_players_per_team` now fails with the checkpoint's settings next to the configured ones, instead of naming the first mismatched weight. A changed `ticks_per_step`, which used to pass silently, prints a `[WARN]`.
    - Breaking for deploying models saved before this change: they have no stored config, so the bot and `deploy.py` refuse them. Training still resumes from them, and checkpoints and pool snapshots saved from then on store it. Resolution: to re-save one for deploying, make its checkpoint the latest in `checkpoints/` and run training once with the update count in `runner.run(...)` set to `0`, which saves it again in place with the same weights and optimizer state. For a checkpoint that isn't the latest, move the newer ones out first and set `pfsp_cfg.envs = 0` for that run, since resuming deletes pool snapshots newer than the resumed checkpoint.
    - Breaking for custom code calling the bot's C API: `bot_api_max_players_per_team` now takes the context returned by `bot_api_init`, and `bot_api_tick_skip(ctx)` was added.
17. Editing C++ files no longer rebuilds the Rust bridge. An edit to `main.cpp` builds in about 5 s instead of about 22 s.
    - The RLBot bot binary is now its own package, `rust_bridge/bot/`, in a Cargo workspace with the bridge. The training build only builds the bridge, which no longer has a build script, so it no longer builds the bot binary and its C++ library on every C++ edit, and no longer needs LibTorch.
    - `deploy.py` builds the bot with `cargo build --release -p buta_ppo_bot`, and still rebuilds it when any C++ file changes.
    - Non-breaking, unless you build the bot by hand: use `cargo build --release -p buta_ppo_bot` in `rust_bridge/` in place of `--bin buta_ppo_bot`. Its sources moved to `rust_bridge/bot/src/`.
18. The RLBot bot now runs inference on the CPU on one thread, and `bot/` carries every LibTorch library it needs, so it can be moved or copied to another x86-64 Linux machine without LibTorch, CUDA, or a GPU.
    - Before, the bot loaded every LibTorch and CUDA library from the LibTorch path it was built against, and the four libraries `deploy.py` copied into `bot/libs/` (429 MB) were never loaded. It only ran on a machine with LibTorch at that path.
    - `deploy.py` now empties `bot/libs/` and copies the libraries the bot's C++ library actually loads: `libtorch_cpu`, `libc10`, and their dependencies, about 440 MB.
    - With the demo network, a decision took about 0.6 ms, and at most 2.5 ms, on an i5-14600K with every core kept busy, against 0.5 ms (at most 5.5 ms) for the old GPU bot. LibTorch's default multi-threaded CPU inference went past the 8.33 ms between game ticks on every decision under the same load, so the bot uses a single thread. The first decision no longer takes about 130 ms while CUDA starts up.
    - The bot's C++ library is no longer built with `-march=native`, so it runs on other CPUs. The machine running the bot needs a glibc at least as new as the build machine's.
    - Non-breaking. Rerun `deploy.py` to repackage an existing bot.
19. Added external bots: bots from outside the framework that drive a whole team in the visualizer, starting with Nexto, the RLGym community bot, included with permission from its author (see `THIRD_PARTY_NOTICES.md`).
    - `RunnerConfig::render_external_bots` takes `{bot, team}` pairs, e.g. `{{create_nexto_bot("src/external/nexto/nexto-model.pt"), ffi::Team::Orange}}` from `src/external/bots.hpp`. Teams not listed play the policy. Render only for now: listing one outside render mode stops at startup with an error.
    - Nexto plays as the RLBot botpack version does: its own observations and action table, its decision timing (a decision every 8 ticks, taking effect 6 ticks after the state it was made from), and its scripted speedflip kickoff. It plays through the 3 second frozen countdown before each kickoff as it would in game, each car keeps its own decision timing, and bots keep their state across goals like a bot staying in a match. A tick-by-tick replay of its packets through the original Python bot gives the same controls, within 1e-8. `NextoOptions` sets how random it plays (`beta`) and its kickoff behavior.
    - Its network is rebuilt in C++ from the original model's weights and runs on the GPU by default (`NextoOptions::device`), at about 0.24 ms per decision. TF32 is off for Nexto's own matmuls, since it changed 0.4% of its choices.
    - `ticks_per_step` doesn't have to match Nexto's 8. Other bots can be added through `src/external/external_bot.hpp`.
    - Non-breaking.
20. The visualizer now plays the policy's most likely action, as the RLBot bot does, so it shows how the bot plays in a match. `RunnerConfig::render_best_action = false` samples actions like training, as before.
    - Non-breaking, but the visualizer plays differently from before by default.
21. Added evaluation, which tracks the bot's skill over training. Every `RunnerConfig::eval_cfg.steps_per_eval` steps (default 50M), training pauses for a few seconds while the learner plays fixed past versions of itself, the anchors, and TensorBoard gets a Bradley–Terry Elo rating per team size under `Skill/`.
    - The games: a fixed bank of kickoffs, each car moved by up to 2.5 uu and turned by up to 0.01 rad, each played once from each side against each anchor, from the kickoff to the first goal or `game_cap_seconds` (a draw). Both sides play their most likely action. The same models always give the same results.
    - The first evaluation makes the learner the reference anchor at 0 Elo. A later learner becomes an anchor once it scores `promote_win_rate` (0.7) against the newest one, over all team sizes. Anchor ratings never change, so earlier points on the curve never move. An anchor the learner is predicted to score above `retire_win_rate` (0.85) against isn't played until the learner falls back, and the newest one is always played.
    - Each team size has its own rating. `eval_cfg.team_sizes` defaults to every even layout in `match_distributions`. A config with no even layouts stops at startup with an error until it sets `eval_cfg.team_sizes` or turns evaluation off.
    - Anchors, every result, and every rating are kept in `checkpoints/<bot_name>_eval/`, rolled back with the checkpoints like the PFSP pool. Changing a setting the ratings depend on moves the directory aside to `<bot_name>_eval.stale-<time>`, and evaluation starts over with a new reference.
    - An evaluation took about 3 s with two anchors played and three team sizes on an i5-14600K with an RTX 5070, about 3% of training time at the default interval. `Performance/Eval_Time` logs it, and it isn't counted in the steps per second. The evaluation games run on their own worker threads, on `worker_cpus` like training. They stay built for the whole run, at about 2 MiB of RAM per game: about 3.6 GB with the defaults.
    - Non-breaking, but on by default: a run without an evaluation directory makes its current learner the reference at the start of training. `eval_cfg.steps_per_eval = 0` turns evaluation off.
22. Small simulation changes that came with evaluation.
    - The ball prediction in the observations now clears the prediction sim's cached contacts on every reprediction, as the ball_sim crate recommends when one sim is reused for predictions, so a prediction no longer depends on where the previous one ended. On 57,600 recorded steps it gave the same predictions as before, bit for bit, so existing bots are unaffected.
    - `ffi::seed_arena_rng` seeds the RocketSim arena's random number generator, which picks where a demolished car respawns. Evaluation uses it so its games repeat exactly. Training still seeds it randomly.
    - The env worker threads now run in `util::WorkerPool` (`src/util/worker_pool.hpp`), shared by training and evaluation. Training speed is unchanged.
    - Non-breaking.
23. Added a `VelocityBallToGoal` team reward and updated the demo config in `main.cpp`.
    - `create_velocity_ball_to_goal_reward()` (`src/reward/velocity_ball_to_goal.cpp`) gives each team the ball's velocity toward the back of the opponent's net, divided by the ball's max speed of 6000, so from −1 to 1 per tick. Every player on the team receives it.
    - The demo config now trains 1v1, 2v2, and 3v3 (45%, 30%, and 25% of the envs) with `max_players_per_team = 3`, adds `VelocityBallToGoal` with a weight of 0.5, and raises `Goal` from 10 to 50. These are still demo values, not tuned.
    - It also uses 500 envs, 100k steps per update (was 50k) in 2 minibatches (was 1), so it fits in about 5.5 GB of GPU memory, a TensorBoard log every 500k steps (was every update), PFSP on 20% of the envs (was off), and an evaluation every 50M steps. Its CPU pinning lines are commented out, so it runs unpinned; on an i5-14600K with an RTX 5070 pinning them made no difference. A run of 1,000 updates is now about 100M steps.
    - Non-breaking: only the demo values changed, so configs of your own are unaffected. A run started from the old demo config can't resume with the new one, since `max_players_per_team` changes the observation size.
24. Evaluation now rates on a fixed scale: Nexto, the RLGym community bot, playing its best action is 1500 Elo in 1v1, 2v2, and 3v3. `eval_cfg.nexto`, on by default.
    - Each evaluation also plays, per team size, one rung of a ladder of 13 weaker versions of Nexto (more random play, `beta` from 1 down to 0): the rung closest to the learner's rating. The rungs' ratings were measured from Nexto-vs-Nexto games and ship in `src/external/nexto/nexto_ladder.txt`. With other kickoff jitter or `game_cap_seconds` than the defaults, the ladder is measured once at startup (about 90 s, announced) and saved as `checkpoints/nexto_ladder.txt`; the console notes its lower precision. `RunnerConfig::calibrate_nexto_ladder = true` runs a precise calibration instead of training (about 20 min, `eval_cfg.nexto_calibration_bank_size` and `nexto_calibration_rungs_above`): it regenerates the shipped file with the default settings, and writes `checkpoints/nexto_ladder.txt` with others, so the shipped file isn't overwritten.
    - The first evaluation of a run places the learner on the ladder with a binary search, up to 4 rounds of Nexto games, and makes it the first anchor at its fitted rating instead of 0. Team sizes above 3, which Nexto doesn't play, keep the first anchor as their reference at 0. Promotion and retirement of anchors work as before.
    - Nexto plays as in the visualizer, with its own decision timing, scripted kickoff, the countdown, and each car joining at its own tick, but with fresh controllers in every game, so its games repeat exactly like the anchors'. Its inference is batched over every game and up to 6 ticks at once (Nexto first uses an action 6 ticks after deciding it) through CUDA graphs, giving the same games, bit for bit, as each game running Nexto on its own.
    - Cost, on an i5-14600K with an RTX 5070 and three team sizes: an evaluation with one anchor took about 4.5 s, against about 2 s without Nexto, and the first one about 11 s. Nexto's games take longer against weaker rungs, whose games last longer. Nexto adds about 550 MiB of GPU memory, 1.2 GB of RAM, and 1 s at startup.
    - Breaking for existing evaluation directories: the old ratings aren't on Nexto's scale, so on the first start `<bot_name>_eval/` is moved aside to `<bot_name>_eval.stale-<time>` and the Elo curve starts over. Resolution: none needed. `eval_cfg.nexto = false` keeps the first-anchor reference, and the existing directory, exactly as before.
    - For custom external bots: `ExternalBot` gained `model()` and `make_batch_runner()`, and `ExternalController` gained `decision_delay()`, `request_decision()`, and `decision_interval()`, all with defaults that keep the old behavior. `NextoBot::with_options` makes Nexto with other options on the same network.
    - `Skill/<N>vN_Score`, `Draw_Rate` and `Mean_Game_Seconds` count only the games against snapshot anchors, as before Nexto, and are skipped on a run's first evaluation, which plays only Nexto. New tags `Skill/<N>vN_Nexto_Beta`, `Nexto_Score`, `Nexto_Gap` and `Nexto_Gap_Std_Error` show the rung played, the score against it, and whether the Nexto games and the snapshot games agree on the learner's rating (logged while the score against the rung is between 0.05 and 0.95).
    - `RocketSimEnv::reset` and `step` were split into parts shared with evaluation's play. Training and the visualizer give bit-identical results, checked against a trace from before the change, at the same speed.
25. The README was split up: it keeps the overview, the build steps, updating, and versioning, and links to pages in `docs/` for everything else (training, configuration, performance, PFSP, evaluation, telemetry, the visualizer, deploying, and extending the framework). The text was moved unchanged.
    - Non-breaking. Links to README sections, such as `README.md#evaluation`, now go to the README's top; the README's Documentation table lists where each section moved. The two error messages that pointed to the README's Deploying to RLBot section now point to `docs/deploying.md`.
26. Updated RocketSim from 0.2.11 to 0.3.3, ball_sim to the commit synced with it, and rlbot-rocketsim (the RLBot bot's game state) from 0.1.0 to 0.2.1.
    - The simulation is closer to the game: RocketSim fixed the flip timer and pitch lock, air throttle, the dodge deadzone, the sticky force, and an off-by-one in when a double jump is still available, which `has_flip_or_jump` in the observations reflects. A car now picks up one boost pad at a time, with a box hitbox, and a demolished car no longer picks up boost. The ball now goes to sleep when it comes to rest, and the collision broadphase changed. Existing checkpoints load and resume, since the observations and actions are laid out as before, but the bot trains on slightly different physics from then on.
    - Uses much less RAM: about 2.8 GB at the peak for the demo config with evaluation, against 7.7 GB before. Each simulated game takes under 0.2 MiB instead of about 2 MiB, so evaluation's games, which stay built for the whole run, cost about 350 MB with the defaults. Training speed is unchanged.
    - State setters now teleport cars: `ffi::set_car_state` clears the car's contacts with the world and derives `is_supersonic` and `handbrake_val` from the velocity. Before, contacts from the car's last pose carried over into the next episode, and a car given a fast speed by the random state setter kept `is_supersonic` from its kickoff spot. After every state setter, the cars' grounding is read at their new poses, so the first observation shows it. The `is_on_ground`, `has_flip_or_jump`, `is_supersonic`, and `handbrake_val` fields of the `CarState` passed to `set_car_state` are ignored.
    - Evaluation's games still repeat exactly. RocketSim 0.3.3's kickoff reset leaves some state from earlier games in the arena, which changed about 1 in 60 evaluation games depending on what the env had played before, so `RocketSimEnv::reseed` now also restores the arena to a copy taken before it first played. Training doesn't call it.
    - The Nexto ladder in `src/external/nexto/nexto_ladder.txt` was recalibrated under the new physics. The rungs moved by up to 112 Elo, most by less than two of their error bars; the new ratings are in `docs/evaluation.md`.
    - The visualizer is now a separate app, `rocketsim-viewer`, which render mode starts or connects to. Install it once with `cargo binstall rocketsim-viewer@0.3.3` (a prebuilt binary) or `cargo install --locked rocketsim_viewer --version 0.3.3` (see `docs/visualizer.md`). Without it, render mode stops at startup with an error instead of opening a window.
    - Rust 1.95 or newer is now required.
    - RocketSim is pinned to the exact version, since the shipped Nexto ladder is calibrated for its physics.
    - Non-breaking for checkpoints and configs. Breaking for custom state setters that rely on `set_car_state` keeping a car's contacts, or setting `is_on_ground`, `is_supersonic`, or `handbrake_val`. Resolution: place the car and let RocketSim find its contacts, as the built-in setters do. Breaking for evaluation directories rated with the old ladder: the ladder's hash changed, so `<bot_name>_eval/` is moved aside on the next start and the Elo curve starts over. Resolution: none needed. Render mode needs the viewer installed.

#### 0.2.0
1. Added metrics logging via a custom system. The user can implement an abstract class to create their own metrics.
    - Non-breaking. No resolutions need to be made.
2. Added `steps_per_log` to `RunnerConfig` to set how many lifetime steps pass between TensorBoard logs. Each log aggregates every update since the previous one, and a partial window is logged when training stops. The default of `0` logs every update, as before. Console output is unchanged.
    - Non-breaking. Existing configs keep logging every update.
    - The per-slot `PFSP/Slot_<n>_Version` and `PFSP/Slot_<n>_Win_Rate` tags are no longer logged, since a slot plays a different snapshot each update. `PFSP/Win_Rate`, `PFSP/Games`, and `PFSP/Pool_Size` remain, and the console still lists each update's opponents.
    - `Performance/Rollout_SPS` no longer includes time spent writing logs, so it reads slightly higher than before.
3. Added an optional `pre_tick(agents, current_state, previous_state)` method to `RewardFunction`. It is called once per physics tick before `get_reward` is called for any agent, so rewards can compute state shared across agents for that tick.
    - Non-breaking. The default implementation does nothing, so existing rewards need no changes.
4. Exposed RocketSim's car-to-car bump events. `ArenaState::events.car_bumped_car[bumper][victim]` has `bumped` set when a car bumps another car that tick, and `is_demo` set when that bump demolished the victim. Also added an "Arena State Reference" section to the README describing the fields available in `ArenaState`.
    - Non-breaking. The new field is added at the end of `rs_arena_events`, and both sides of the FFI were updated together.
5. Added zero-sum, team-sharing, and team rewards.
    - `RewardEntry` takes an optional `RewardOptions`, applied to each step's weighted values:
        - `self_share` (default `1`) is the fraction of an agent's own reward it keeps. The rest is split among its teammates, so the agent keeps the same fraction in every match layout.
        - `opp_scale` (default `0`) subtracts the opponent team's reward. At `1`, the reward is zero-sum between the teams, including uneven ones.
        - Example: `{"TouchBall", create_touch_ball_reward(), 1.0f, {.self_share = 0.7f, .opp_scale = 1.0f}}`.
    - Rewards that only depend on the team can subclass `TeamRewardFunction` and implement `get_team_reward(team, ...)`, which is called once per team per tick. `GoalReward` is now a team reward that returns 1 to the scoring team, and the demo config uses it with `opp_scale = 1`.
    - Reward entries are checked at startup. Invalid options, non-finite weights, and duplicate reward names throw. Settings that have no effect (such as `self_share` on a team reward or in 1v1-only layouts, or a weight of 0) and an `opp_scale` above 1 print a `[WARN]`.
    - New TensorBoard groups:
        - `Reward_Magnitude/<name>`: the average absolute value per step that agents received, after the options.
        - `Reward_Share/<name>`: each reward's fraction of the total magnitude.
        - `Reward/Mean_Abs_Step`: the total magnitude.
    - `Reward_Components/` and `Reward/Mean_Step` now log values before the options are applied.
    - Non-breaking. Existing rewards and configs work unchanged, except for configs with duplicate reward names, which now throw since their telemetry used to merge silently. Resolution: give each entry a unique name.
    - `GoalReward` no longer returns −1 on its own, so it only punishes the conceding team when paired with `opp_scale = 1`. Configs that use it without `opp_scale` lose the conceding penalty. Resolution: add `{.opp_scale = 1.0f}` to the entry.
    - `Reward_Components/Goal` now logs goals scored, where it used to read about 0 during self-play, so it rises when resuming a run logged before this change.

#### 0.1.1
1. Updated the logging with a patch via cmake to replace the dependency's invalid `int32_t` logging for the x-axis to be `int64_t`. 
    - Non-breaking change but existing `.tfevents` files with already faulty negative values cannot be retroactively updated.
    - Resolutions:
        - Deleting the file is an accepatable resolution.
        - Keeping it will just mean the new values get added as expected.

#### 0.1.0
Initial release.