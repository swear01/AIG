# Where a CI run goes

CI builds and tests on our own GPU machines (`ci/runner`). When none of them has enough
free GPU memory, one run gets a Colab L4 and the runtime is deleted afterwards. Colab is
the fallback: it takes about 13 minutes instead of 2, and it does not always have a GPU.

One host runs the dispatcher and four small runners, two for each of its jobs. The jobs of
`ci.yml`:

| Job | Runs on | Does |
| --- | --- | --- |
| `pick` | small runner | asks the dispatcher for a machine |
| `gpu` | the picked machine | builds, checks the memory again, tests |
| `colab-vm` | small runner | only when no machine is free, or the memory was gone after the build: has a runtime started |
| `colab` | that runtime | builds and tests |
| `result` | GitHub | passes only when the tests ran and passed in one of the two |

To pick, the dispatcher runs `runner.sh probe` on every GPU host over SSH. A host is usable
when its runner is up, nobody else holds the GPU lock and enough memory is free. An idle
host comes first; a host that is running CI is still better than Colab, as it is done in
minutes. No step polls GitHub.

When Colab has no GPU either, `colab-vm` fails with "no GPU is available" and `result` says
that the code was not tested. That is different from a failed test in `gpu` or `colab`.

## The Colab runtime

`dispatcher.py` uses the official Colab API (`colaboratory.googleapis.com`, v1beta) and starts
`bootstrap.sh` through the runtime's Jupyter server. The script downloads the tools of the
runner image, checks every download against a pinned hash, except the GCC packages, which
conda verifies, and runs a GitHub runner with a single-use configuration and a label that only
this run knows.

Limits: one runtime at a time, `daily_limit` per day, three attempts per run.

Every runtime is named `aig-ci-<run>-<attempt>-<random>` and written to the state file before
it is created. It ends in one of four ways, each independent of the ones before:

1. The dispatcher deletes it when the job is over, when the run is cancelled and when
   anything fails.
2. `bootstrap.sh` releases it when the runner exits, or when no job arrives in 7 minutes.
3. A timer on the runtime releases it after 40 minutes.
4. `dispatcher.py sweep`, a systemd timer of its own, deletes `aig-ci-` runtimes that the
   state file does not know or that are overdue.

A deletion counts only when the runtime has stayed absent for two minutes: a runtime that is
still being created appears after its deletion succeeded. A listing that fails is not taken
as "gone". Nothing deletes a runtime whose name does not start with `aig-ci-`.

After a restart the dispatcher lets a running job finish and deletes half-made runtimes.

## Security

Pull requests can change `ci.yml`, so whatever they contain can run in a small runner.

- The container has no credential, GPU, Docker socket or volume; it is limited to one CPU and
  1 GiB. Its one way out is the dispatcher's socket, besides the network that a runner needs.
- The socket accepts `{"op": "pick" or "colab", "run": N, "attempt": N}`. The dispatcher asks
  GitHub whether that is a running `ci.yml` run of this repository, not of a fork. When
  GitHub does not answer (the account's API limit is per hour), `pick` still works, as it
  spends nothing, and `colab` is refused. The answer is a label or an error without host names, project names or API messages.
- The Google and GitHub logins stay on the host, in the dispatcher. GitHub Secrets hold none.
- A runtime receives the single-use runner configuration and nothing else. The job runs as an
  unprivileged user with an empty environment, and `job-started.sh` rejects fork pull requests
  there too.
- Colab runtimes have two metadata services for mounting Google Drive (`TBE_CREDS_ADDR`,
  `TBE_EPHEM_CREDS_ADDR`). As the job's user, every credential path on both returned 404, and
  the runtime has no service account (checked on an L4). Colab's own code asks
  the connected notebook client for the user's approval before it uses them; the dispatcher
  answers no such request and disconnects after starting the script.

## Set up

On the dispatcher host: `gh` logged in as a repository admin, `python3-websocket`, SSH access
to the GPU hosts without a password, Docker, and a Google login with the Colab scope:

```bash
gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

`~/.config/aig-ci/dispatch.ini`, which stays on the host:

```ini
[github]
repo = OWNER/REPO
[gpu]
# SSH destinations. runner.sh must exist there under the same path.
hosts = HOST HOST
[colab]
credentials = ~/.config/gcloud/application_default_credentials.json
# A Google Cloud project with colaboratory.googleapis.com enabled.
quota_project = PROJECT
accelerator = L4
daily_limit = 12
[paths]
state = /var/tmp/aig-dispatch
socket = /run/user/UID/aig-dispatch/socket
```

```bash
AIG_RUNNER_KIND=pick ci/runner/runner.sh build
ci/dispatch/dispatch.sh install
ci/dispatch/dispatch.sh status
journalctl --user -u aig-dispatch -f
```

The GPU must be able to compile `sm_80` code or newer; a T4 cannot. After changing
`dispatcher.py`, `colab.py` or `bootstrap.sh`, restart `aig-dispatch`; after `ask.py`,
`job-started.sh` or `entrypoint.sh`, rebuild the pick image. A running runtime survives a
restart of the dispatcher.

`pins` holds the versions that only the runtime needs. After changing `ABC_COMMIT` in
`ci/runner/Dockerfile`, run `dispatch.sh abc DIR` on a host with Docker, publish the file as an
asset of the `ci-tools` release, and update the URL and hash. The test `ci_dispatcher` fails
while the two disagree.

If the dispatcher host is down, `pick` waits and CI does not start.
