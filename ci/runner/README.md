# Self-hosted GPU runner

CI (`.github/workflows/ci.yml`) builds AIG with CUDA and runs the full `ctest`,
GPU and CEC tests included, on a self-hosted runner with labels
`self-hosted, linux, x64, gpu`. GitHub-hosted runners have no GPU.

The runner lives in a Docker container:

- Image (`Dockerfile`): CUDA 13.5 devel on Ubuntu 26.04, GCC 16.2 from
  conda-forge in `/opt/gcc-16.2` (`g++-16`/`gcc-16` on `PATH`), Kitware CMake 4.4, Ninja,
  Python 3, Berkeley ABC built from source, and the GitHub Actions runner.
- It needs rootless Docker. Root in the container is then the host account that runs the
  daemon, so it can use that account's files that are mounted (the GPU lock, the dispatcher's
  socket), and nothing on the host as root. `runner.sh` refuses any other daemon. All
  capabilities are dropped and `no-new-privileges` is set. There is no Docker socket in the container. The only
  mounts are the work volume (`aig-runner-work` at `/work`, on Docker's local
  storage) and the host GPU lock file `/tmp/aig-ge-gpu.lock`.
- It is ephemeral: each container registers, runs one job, unregisters and
  exits. `runner.sh loop` then fetches a new registration token and starts a
  fresh container. A systemd user service runs that loop and restarts it if it
  dies. After a failure (no image, GitHub API error, a runner that ended without
  a job) the wait doubles from 30 s up to 30 minutes; a job resets it.
- The registration token goes to the container on stdin. It does not appear in
  the container's environment, the host's process list or `docker inspect`,
  and is not stored on the host.

## Requirements on the host

- An NVIDIA GPU, and rootless Docker with the NVIDIA container runtime (`nvidia-ctk`).
  The systemd user services must reach it, for example through `DOCKER_HOST`.
- `gh` logged in as a repository admin (registration tokens need admin rights).
- systemd user services with lingering enabled, so the service starts at boot:
  `loginctl enable-linger "$USER"`.
- The GPU lock file is created if missing. Jobs on the host that use the GPU
  should take the same lock: `flock /tmp/aig-ge-gpu.lock <command>`.

## Start

```bash
ci/runner/runner.sh build     # build the image (about 15 minutes the first time)
ci/runner/runner.sh install   # install and start the systemd user service
ci/runner/runner.sh status    # service, container and GitHub state
```

`status` should show the container up and the runner `online` on GitHub.
In the GitHub UI: Settings → Actions → Runners.

## Stop

```bash
systemctl --user stop aig-gpu-runner      # stop until the next start or boot
ci/runner/runner.sh uninstall             # stop and remove the service
```

Stopping the service stops the container. A job that was running fails, and
the runner stays listed as offline until the next start, which deletes this
host's offline entries before registering a new one. To remove an entry by hand:

```bash
gh api repos/OWNER/REPO/actions/runners --jq '.runners[] | [.id, .name, .status] | @tsv'
gh api -X DELETE repos/OWNER/REPO/actions/runners/ID
```

## Re-register or update

Every job already re-registers with a fresh token. After changing the
`Dockerfile` or bumping a pinned version (`RUNNER_VERSION` with its
`RUNNER_SHA256`, `ABC_COMMIT`, the CUDA base image), rebuild and restart:

```bash
ci/runner/runner.sh build
systemctl --user restart aig-gpu-runner
```

The runner updates itself inside the container when GitHub requires a newer
version, so a stale `RUNNER_VERSION` only costs a download per job; bump it
when that happens.

## Check

```bash
ci/runner/runner.sh status
journalctl --user -u aig-gpu-runner -n 50     # loop and runner log
docker logs aig-gpu                           # current container
```

## Several hosts

Any number of hosts can serve the repository; GitHub gives a job to an idle one.
Build the image on each host first: without it the loop waits and does not call
GitHub. Runner names carry a digest of `/etc/machine-id`, and a host deletes only
its own offline runners. Names are public in the job log, so the digest stands in
for the host name.

Hosts that share a home directory also share the unit file and the enabled state.
`install`, `uninstall`, `systemctl --user enable` and `disable` on one host then
apply to the others at their next start or `daemon-reload`; `start`, `stop` and
`restart` act on one host only.

## Free GPU memory

Other programs use these GPUs. CI goes to a host only while it has at least 6144 MiB of
free GPU memory; see [ci/dispatch](../dispatch/README.md). The complete test run was
measured at 3.2 GiB on an RTX 4090, and `rewire` uses more when more is free. To change
the limit, write a number to `~/.config/aig-ci/min-free-mib` and restart the service.
`runner.sh probe` prints what the dispatcher sees. `ci/test.sh` checks the memory again
after the build.

## Settings

`runner.sh` reads these environment variables (the service stores the values
used at `install` time):

| Variable | Default |
| --- | --- |
| `AIG_RUNNER_REPO` | `swear01/AIG` |
| `AIG_RUNNER_NAME` | `aig-gpu` (container name; each registration is `aig-gpu-<host id>-<timestamp>`) |
| `AIG_RUNNER_HOST_ID` | first 8 digits of the SHA-256 of `/etc/machine-id` |
| `AIG_RUNNER_KIND` | `gpu`; `pick` runs the runners that ask the dispatcher where to go |
| `AIG_GPU_MIN_FREE_FILE` | `~/.config/aig-ci/min-free-mib` |
| `AIG_SCCACHE_MAIN` | `~/.aig-ci/sccache-main-<host id>` |
| `AIG_RUNNER_IMAGE` | `aig-gpu-runner:latest` |
| `AIG_RUNNER_VOLUME` | `aig-runner-work` |
| `AIG_GPU_LOCK` | `/tmp/aig-ge-gpu.lock` |

## Security

The repository is public. A self-hosted runner runs whatever a workflow tells
it to, so:

- the CI job runs only for pushes and for pull requests whose head branch is in
  this repository (`if:` in `ci.yml`);
- a fork pull request can edit `ci.yml`, so the runner checks too: the image
  sets `ACTIONS_RUNNER_HOOK_JOB_STARTED` to `job-started.sh`, which runs before
  every job and fails it when the event is a pull request (or a `workflow_run`)
  whose head repository is not this one, and for a comment on a pull request
  (its payload names no head repository). The check lives in the image, which is
  built on the host from a trusted checkout, so a pull request cannot remove it.
  After changing `job-started.sh`, rebuild the image and restart the service
  (see "Re-register or update");
- the repository requires maintainer approval before workflows run for any
  outside contributor (Settings → Actions → General → "Require approval for
  all external contributors");
- the container has no host access beyond the GPU, the work volume and the
  lock file, and each job starts in a fresh container. The work volume
  persists. `main`'s sccache snapshot lives on the host at
  `~/.aig-ci/sccache-main-<host id>` and is mounted read-only at `/sccache-main`.
  A job can write every path on `/work`, so it cannot update the snapshot.
  After GitHub reports a successful push to `main`, the host copies that
  job's cache over the snapshot. Each job re-checks the sccache binary
  hash and uses `/work/sccache/<ref>` (8 GB, keyed by compiler input).
  `main` replaces that directory from the snapshot on every push. A pull
  request copies the snapshot only when its own directory is missing.
  Other `/work/sccache` directories unused for 7 days are removed; the
  snapshot is not among them. Each job
  links its own binaries in the checkout, which checkout removes. The
  runner loop runs one job at a time; sccache's local disk allows one
  server. `actions/cache` is not used for the build: entries cannot be
  updated, the repository limit is 10 GB, and a restored Ninja tree does
  not skip nvcc because checkout gives every source a new mtime.

Do not add `pull_request_target` workflows or other jobs that run fork code on
`self-hosted`.
