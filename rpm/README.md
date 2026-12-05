# FlossWare packages (RPM + DEB)

Reproducible packaging of the ThinkPad P1 Gen 8 local-AI stack,
built and published by GitHub Actions — zero fleet build resources.

## What's packaged

**`flossware-ollama-vulkan`** — the official Vulkan-backend Ollama
tree installed under `/usr/local` (SELinux-safe, relabel-proof), with
systemd drop-ins enabling the Arc iGPU:

- `OLLAMA_VULKAN=1` + `OLLAMA_IGPU_ENABLE=1` (the second flag is
  mandatory — Vulkan finds the iGPU but drops it as "integrated"
  without it)
- `OLLAMA_MODELS=/var/lib/models/ollama` (the model store)
- Runs as user `sfloess` (RPM) / root (DEB); adjust locally

This replaces the fragile `~/.local/bin` install whose hand-set
SELinux labels break on every filesystem relabel (2026-12-05
incident: service died with 203/EXEC after labels reverted).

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

Both repos are public at packagecloud.io (`flossware/yum`, `flossware/apt`).

## Pipeline

`.github/workflows/rpms.yml` (branch `rpm-pipeline`):
- **rpm** job: Fedora container, builds every `rpm/SPECS/*.spec`
  (version injected from `rpm/OLLAMA_VERSION`), publishes to
  `flossware/yum` as `fedora/44`
- **deb** job: builds `flossware-ollama-vulkan_<VER>_amd64.deb` from
  the same ollama release assets, publishes to `flossware/apt` for
  `debian/trixie` + `ubuntu/noble`
- RPMs are unsigned (repo metadata is signed by packagecloud)

`.github/workflows/upstream-check.yml`: daily (05:17 UTC) compares
`rpm/OLLAMA_VERSION` against ollama's latest release. A release must
be **≥ 3 days old** (stability gate, avoids hotfix churn); when
tracked, the version file is committed, which triggers a rebuild and
republish. Fleet machines pick it up on their next
`dnf/apt upgrade`.

## Adding a package

1. Add `rpm/SPECS/<name>.spec` (+ any `rpm/SOURCES/` files)
2. For debs, extend the `deb` job (or add a job per package)
3. Push to `rpm-pipeline` — Actions builds and publishes everything

## Secrets

GitHub org secret `PACKAGECLOUD_TOKEN` (push token). The local copy
lives in the fleet secrets layout (never in this repo).

## Gotchas learned (2026-12-05 first-build log)

- `on.push` `tags:` + `paths:` is an AND-filter — tag pushes never
  match paths; use separate events
- `rpmbuild` does NOT fetch URL `Source0`s — pre-download into
  `SOURCES` in CI
- ollama release assets are `.tar.zst` (not `.tgz`), named
  `ollama-linux-amd64.tar.zst` on `github.com/ollama/ollama`
- Upstream prebuilt `.so`s carry build-machine runpaths — the spec
  skips the rpath QA (`%global __brp_check_rpaths %{nil}`)
- RPM validates changelog weekdays (Dec 5 2026 = Saturday)
