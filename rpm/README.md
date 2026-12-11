# FlossWare packages (RPM + DEB)

Reproducible packaging of the ThinkPad P1 Gen 8 local-AI stack,
built and published by GitHub Actions — zero fleet build resources.

## What's packaged

**`flossware-ollama-vulkan`** — the official Vulkan-backend Ollama
tree installed under `/usr/local`, plus a complete `ollama.service`
unit. Per package:

- The `ollama` binary in `/usr/local/bin`, runner libs in
  `/usr/local/lib/ollama` (**CPU + Vulkan runners only** — the ~2.4 GB
  of CUDA runner libraries in the upstream release are excluded, which
  keeps each package ~120 MB and the packagecloud free-tier storage
  bounded; verified by serving from the pruned tree on the Arc iGPU)
- `ollama.service` running as a package-created system user `ollama`
  (group `render`), with drop-ins enabling the Arc iGPU:
  - `OLLAMA_VULKAN=1` + `OLLAMA_IGPU_ENABLE=1` (the second flag is
    mandatory — Vulkan finds the iGPU but drops it as "integrated"
    without it)
  - `OLLAMA_MODELS=/var/lib/models/ollama` (the model store,
    created and owned by the package)
- Runtime deps `vulkan-loader` + `mesa-vulkan-drivers` (RPM)

Note: the package **conflicts with the distro `ollama` package** —
installing it removes that one first.

The design goal is a stable replacement for the fragile
`~/.local/bin` install whose hand-set SELinux labels died on
filesystem relabel (2026-12-05 incident: service died with 203/EXEC);
under `/usr/local` the stock `usr_t`/`bin_t` labels survive relabels
by construction.

## Install

Fedora:
```sh
curl -s https://packagecloud.io/install/repositories/flossware/yum/script.rpm.sh | sudo bash
sudo dnf install flossware-ollama-vulkan
```

Debian/Ubuntu:
```sh
curl -s https://packagecloud.io/install/repositories/flossware/apt/script.deb.sh | sudo bash
sudo apt install flossware-ollama-vulkan
```

Both repos are public at packagecloud.io (`flossware/yum` for
Fedora 44, `flossware/apt` for Debian trixie + Ubuntu noble).

## Using the packages

After installing, on a systemd machine:

```sh
sudo systemctl enable --now ollama
```

Verify the iGPU is actually used (not silent CPU fallback):

```sh
journalctl -u ollama -g 'offloaded [0-9]+/[0-9]+ layers to GPU'
```

`N/N` means full offload to the Arc iGPU. Then use the client
normally — the service downloads models into
`/var/lib/models/ollama` regardless of which local user runs the
CLI:

```sh
ollama pull qwen3:4b
ollama run qwen3:4b
```

To run the service as a different user (e.g. fleet machines using
`sfloess`), drop a local override — package files are never the
place for site-specific users:

```sh
sudo systemctl edit ollama
# [Service]
# User=sfloess
# Group=sfloess
sudo chown -R sfloess:sfloess /var/lib/models/ollama
```

Upgrades flow from the package repositories with the normal
`dnf upgrade` / `apt upgrade`.

## Pipeline

`.github/workflows/rpms.yml` (branch `rpm-pipeline`; `main` once
merged):
- **rpm** job: pinned `fedora:44` container (the publish target is
  `fedora/44`, so the build must be `fc44` — `fedora:latest` drifted
  to 45 once and produced mislabeled packages), builds every
  `rpm/SPECS/*.spec` (version + changelog injected from
  `rpm/OLLAMA_VERSION`)
- **deb** job: builds `flossware-ollama-vulkan_<VER>-2_amd64.deb`
  from the same ollama release assets
- **smoke-rpm / smoke-deb**: install the built artifacts (RPM in a
  systemd Fedora container, deb directly on the runner, which is not
  a systemd host) and verify: files exist, the `ollama` user was
  created, no CUDA libs shipped, and the server answers
  `/api/version`
- **publish** (push events only): pushes to packagecloud after
  deleting any existing copy of the same filename (a version always
  maps to its newest build) and pruning superseded versions of the
  package — repo storage stays bounded to roughly one version
- RPMs are unsigned (repo metadata is signed by packagecloud;
  `repo_gpgcheck=1, gpgcheck=0` in the generated repo config)

`.github/workflows/upstream-check.yml`: daily (05:17 UTC) compares
`rpm/OLLAMA_VERSION` against ollama's latest release. A release must
be **≥ 3 days old** (stability gate, avoids hotfix churn); when
tracked, the version file is committed to the default branch, and
that push rebuilds and republishes via `rpms.yml` (trigger:
`branches: [rpm-pipeline, main]` + `paths: rpm/**`). Scheduled
workflows only run from the default branch, so this loop goes live
when the packaging branch merges to `main`.

## Adding a package

1. Add `rpm/SPECS/<name>.spec` (+ any `rpm/SOURCES/` files)
2. For debs, extend the `deb` job (or add a job per package)
3. Push to `rpm-pipeline` — Actions builds, smoke-tests, and
   publishes everything (use `workflow_dispatch` on a branch to
   build + smoke-test without publishing)

## Secrets

GitHub org secret `PACKAGECLOUD_TOKEN` (push token). The local copy
lives in the fleet secrets layout (never in this repo).

## Gotchas learned (2026-12-05 first-build log, 2026-12-09 review)

- `on.push` `tags:` + `paths:` is an AND-filter — tag pushes never
  match paths; use separate events
- `rpmbuild` does NOT fetch URL `Source0`s — pre-download into
  `SOURCES` in CI
- ollama release assets are `.tar.zst` (not `.tgz`), named
  `ollama-linux-amd64.tar.zst` on `github.com/ollama/ollama`
- Upstream prebuilt `.so`s carry build-machine runpaths — the spec
  skips the rpath QA (`%global __brp_check_rpaths %{nil}`)
- RPM validates changelog weekdays (Dec 5 2026 = Saturday)
- `fedora:latest` drifts — pin the container to the publish target
- GitHub scheduled workflows run from the default branch only
- packagecloud free-tier storage is small (~1 GB): ship the minimal
  runner set (CPU+Vulkan) and prune superseded versions on publish —
  two distro copies of the full ~1.2 GB tree exhausted the quota
  (2026-12-10)
