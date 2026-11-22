# Deliver Drover to one Compute Engine VM

The Python workflow packages the exact revision that passed tests. Only a successful push to
`main` publishes the bundle for pickup. GitHub has no GCP or broker credentials, does not SSH to
the VM, and cannot start, stop, or update a running core. There is no scheduled start.

## Prepare the VM once, off-hours

- Use a Linux Compute Engine VM with a persistent disk for the service user's home. Keep the
  disk across VM replacement. Restrict SSH to Identity-Aware Proxy (IAP) and authorized operators;
  do not open TCP 8000. Ensure the VM has outbound HTTPS to install locked dependencies and
  reach moomoo and Qoder. A VM without an external IP needs an outbound route such as Cloud NAT.
- Use the same non-root Linux account to stage and operate Drover. Install `uv` from Astral,
  Python 3.12 via `uv`, and the OS packages for `sqlite3`, `flock` (util-linux), and `curl`.
  Enable lingering for this account once (`sudo loginctl enable-linger "$(id -un)"`) so a
  manually started user service survives SSH disconnect. **Do not enable the core at boot.**
- Create private directories with `install -d -m 700 ~/drover/{releases,incoming,data,config} ~/drover/data/backups ~/.config/drover`.
  Keep `challenge.env` (mode `0600`) in `~/drover/config/` with `DROVER_PAPER_ACCOUNT` and
  `QODER_PERSONAL_ACCESS_TOKEN`. Keep `challenge-session.json` beside it with the approved
  settings and an **absolute** `kill_switch_path` pointing to `~/drover/data/KILL-challenge`
  (expand `~` to the real path in JSON). Broker OAuth expects a writable mode-`0600` file at
  `~/.config/drover/moomoo_oauth.json` for refresh-token rotation. Establish the login using
  the [existing login procedure](../../README.md#broker-login--live-smoke-checks-paper-account)
  and transfer it securely if needed. Never put credentials in GitHub artifacts, shell command
  arguments, or instance startup metadata. Do not use the same broker login from two cores.

## Stage a green revision without starting it

**On the workstation** (authenticated with GitHub CLI and gcloud): choose a completed, successful
`main` push run from **Python tests**. Set `RUN_ID`, `VM`, and `ZONE` first. The GitHub artifact is
retained for 14 days; keep your staged copy on the VM.

```bash
REPO=whanyu1212/drover
SHA=$(gh run view "${RUN_ID:?set RUN_ID}" --repo "$REPO" \
  --json event,headBranch,headSha,conclusion,workflowName \
  --jq 'select(.event == "push" and .headBranch == "main" and .conclusion == "success" and .workflowName == "Python tests") | .headSha')
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || { echo 'Not a successful main push run' >&2; exit 1; }
BUNDLE=$(mktemp -d)
gh run download "$RUN_ID" --repo "$REPO" --name "drover-$SHA" --dir "$BUNDLE" &&
  gcloud compute scp --zone "${ZONE:?set ZONE}" --tunnel-through-iap \
    "$BUNDLE/drover-$SHA.tar.gz" "$BUNDLE/drover-$SHA.tar.gz.sha256" \
    "${VM:?set VM}:~/drover/incoming/" &&
  printf 'Release SHA: %s\n' "$SHA"
```

**On the VM** (Bash, logged in as the service user): set `SHA` to the full SHA from above.
The stage step verifies the transferred archive, never overwrites a release, and runs only
`--help`, which makes no account calls. If staging fails, leave the current release alone and
move the incomplete release directory aside before retrying.

```bash
(
  set -e
  [[ "${SHA:?set SHA}" =~ ^[0-9a-f]{40}$ ]]
  archive="drover-$SHA.tar.gz"
  release="$HOME/drover/releases/drover-$SHA"
  cd "$HOME/drover/incoming"
  sha256sum --check "$archive.sha256"
  test ! -e "$release"
  tar -xzf "$archive" -C "$HOME/drover/releases"
  cd "$release"
  uv sync --locked --no-dev --python 3.12
  .venv/bin/python scripts/run_core.py --help > /dev/null
  .venv/bin/python scripts/run_dashboard.py --help > /dev/null
)
```

Before relying on the VM, run `scripts/run_ingestion.py` against the **test paper account** with
its own database, then `scripts/agent_dry_run.py` to verify Qoder on Linux; neither places orders.
Do this before starting any core with that login. Install the units while the core is stopped:

```bash
release="$HOME/drover/releases/drover-${SHA:?set SHA}"
install -d -m 700 ~/.config/systemd/user &&
  install -m 644 "$release"/deploy/gce/*.service ~/.config/systemd/user/ &&
  systemctl --user daemon-reload
```

## Preflight and manual start

At **08:30 ET / 21:30 SGT** in November, follow the [challenge cutover checklist](../../RUNBOOK.md#challenge-cutover-checklist).
Back up `~/drover/data/drover-challenge.db` with SQLite `.backup` before a start, record the
SHA/config and verify the account and kill-switch path. Make sure no other core or probe with the
same broker login is running (including on the laptop). If you’re leaving during the session,
name the operator who will take over and verify they can reach both the VM and moomoo through the
close. If there’s no handoff or rehearsal sign-off, **leave the challenge core stopped**.

After sign-off, start the exact staged release (no `enable` or `--reset-risk`):

```bash
systemctl --user start "drover-core@${SHA:?set SHA}.service" &&
  systemctl --user start "drover-dashboard@$SHA.service"
journalctl --user -u "drover-core@$SHA.service" -f
```

The core does not automatically restart after a crash. The dashboard is read-only and listens on
VM loopback. To view its API or use a local dashboard, tunnel port 8000 from your workstation:

```bash
gcloud compute ssh "${VM:?set VM}" --zone "${ZONE:?set ZONE}" --tunnel-through-iap -- \
  -N -L 127.0.0.1:8000:127.0.0.1:8000
```

Use `curl --fail http://127.0.0.1:8000/readyz` when market inputs are flowing **and** reconcile
positions, cash, and working orders with moomoo before signing off on startup. Keep dashboard and
broker access available to the operator. Remote alerting for missing heartbeat, stale data,
broker-auth failures and `HALTED` still needs configuration and a delivery drill; this pipeline
is not supervision.

For a halt, touch `~/drover/data/KILL-challenge` on the VM and confirm `HALTED` and the actual
orders and positions in moomoo. If the process or broker connection is down, use moomoo directly:
**stopping a service does not exit positions, and virtual stops don’t run while the core is down.**
After the close, follow the normal reconciliation and backup checklist. To roll back, select the
previous staged SHA with the core stopped and the account reconciled. If a schema migration ran,
use the matching pre-migration backup and reconcile again before considering a restart.
