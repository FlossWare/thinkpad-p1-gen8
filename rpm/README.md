# FlossWare packages (RPM + DEB)

Reproducible packaging of the ThinkPad P1 Gen 8 local-AI stack,
built and published by GitHub Actions — zero fleet build resources.

## What's packaged

**`flossware-ollama-vulkan`** — the official Vulkan-backend Ollama
tree installed under `/usr/local`, plus a complete `ollama.service`
unit. Per package:

- The `ollama` binary in `/usr/local/bin`, runner libs in
  `/usr/local/lib/ollama` (**CPU + Vulkan runners only** — the ~2.4 GB
  of CUDA runner libraries in the upstream release are excluded,
  keeping the artifacts small (RPM and deb are each ~24 MB compressed,
  ~116 MB installed) and packagecloud free-tier storage bounded;
  verified by serving from the pruned tree on the Arc iGPU)
- `ollama.service` running as a package-created system user `ollama`
  (group `render`), with drop-ins enabling the Arc iGPU:
  - `OLLAMA_VULKAN=1` + `OLLAMA_IGPU_ENABLE=1` (the second flag is
    mandatory — Vulkan finds the iGPU but drops it as "integrated"
    without it)
  - `OLLAMA_MODELS=/var/lib/models/ollama` (the model store,
    created and owned by the package, mode 0750; upgrades never
    re-own a store an administrator deliberately chowned elsewhere)
- Runtime deps `vulkan-loader` + `mesa-vulkan-drivers` (RPM)

Note: the package **conflicts with the distro `ollama` package**.
`apt` resolves that by removing the distro package; `dnf` aborts the
transaction and asks for `--allowerasing` to proceed.

The design goal is a stable replacement for the fragile
`~/.local/bin` install whose hand-set SELinux labels died on
filesystem relabel (2026-12-05 incident: service died with 203/EXEC);
under `/usr/local` the stock `usr_t`/`bin_t` labels survive relabels
by construction.

## Install

Two hosting channels serve the same artifacts: **GitHub Pages** (the
primary — everything is published here first and failures elsewhere
never block it) and **packagecloud.io** (best-effort secondary). Pick
either; the package is identical.

### Fedora (GitHub Pages repo)

```sh
sudo tee /etc/yum.repos.d/flossware.repo <<'EOF'
[flossware]
name=FlossWare (Vulkan Ollama for the ThinkPad P1 Gen 8)
baseurl=https://flossware.github.io/thinkpad-p1-gen8/repo/yum/fedora/44/$basearch
enabled=1
gpgcheck=0
EOF
sudo dnf install flossware-ollama-vulkan
```

### Debian/Ubuntu (GitHub Pages repo)

```sh
echo "deb [trusted=yes] https://flossware.github.io/thinkpad-p1-gen8/repo/apt trixie main" | \
  sudo tee /etc/apt/sources.list.d/flossware.list
sudo apt update && sudo apt install flossware-ollama-vulkan
```

(Use `noble` instead of `trixie` on Ubuntu 24.04.)

**Trust note:** packages are currently served **unsigned** over HTTPS
(`gpgcheck=0` / `[trusted=yes]`). GPG-signing the repo metadata is a
planned follow-up; until then the transport is HTTPS to GitHub and the
consumers are fleet machines.

### packagecloud.io (secondary)

```sh
# Fedora:
curl -s https://packagecloud.io/install/repositories/flossware/yum/script.rpm.sh | sudo bash
sudo dnf install flossware-ollama-vulkan
# Debian/Ubuntu:
curl -s https://packagecloud.io/install/repositories/flossware/apt/script.deb.sh | sudo bash
sudo apt install flossware-ollama-vulkan
```

Packagecloud's free tier uses a monthly storage **high-watermark**;
the old ~1 GB full-tree packages disabled account uploads for the
rest of that cycle (found 2026-12-11) — the reason the GitHub channel
is primary. Individual binaries are also attached to the
[tagged GitHub Releases](https://github.com/FlossWare/thinkpad-p1-gen8/releases)
(`pkg-<version>-2`) for direct download.

## Using the packages

After installing, on a systemd machine. The deb's postinst already
enabled and started the unit on fresh install; the RPM follows
Fedora's preset policy (not auto-enabled), so on Fedora run:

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
place for site-specific users. Ownership you set on the store
survives upgrades on both RPM (`%ghost` store, fresh-install-only
creation) and deb (postinst only creates the store when absent):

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
  `rpm/OLLAMA_VERSION`; the upstream tarball is downloaded into
  `SOURCES` first — `rpmbuild` never fetches URL sources)
- **deb** job: builds `flossware-ollama-vulkan_<VER>-2_amd64.deb`
  from the same ollama release assets, with `Depends:` on
  `libvulkan1`/`mesa-vulkan-drivers`, postinst/prerm/postrm
  scriptlets, and `--root-owner-group` (archive members are
  root:root)
- **smoke-rpm / smoke-deb**: install the *built artifacts* and fail
  on any gap — files present, `ollama` user created, no CUDA libs,
  unit + drop-ins landed, service active, `/api/version` answers.
  smoke-rpm installs into a systemd Fedora container (the base
  image has no systemd — it is installed and booted in the
  container); smoke-deb installs on the runner itself (GitHub
  Linux runners are systemd VMs, so the package's own
  enable/start from postinst is what comes up — nothing is started
  by hand, so the assertions attribute to the unit, not a stray
  process)
- **publish-gh** (primary channel, must succeed): assembles the
  consumer-facing repo trees — yum `repodata/` per distro version,
  apt `dists/ + pool/` per suite (a pool shared by trixie and noble),
  the `repo/MANIFEST` filename list the daily self-heal probes, and
  any staged `repo/maven` m2 tree — then pushes them to the
  **gh-pages branch** (served at
  `https://flossware.github.io/thinkpad-p1-gen8/repo/...`) and
  attaches the binaries to a tagged GitHub Release
  (`pkg-<version>-2`). RPM/deb trees are current-only (wholesale
  replacement keeps them bounded); the maven hook accumulates
  (published without `--delete`).
- **publish-pc-deb → publish-pc-rpm** (secondary channel:
  packagecloud.io, best-effort with `continue-on-error`): runs after
  the GitHub channel is verified, serialized deb → rpm because both
  target one account-wide quota. Delete-then-push for the same
  filename (a version always maps to its newest build),
  HTTP-classified retries, post-upload verification. A failure marks
  the job red but **the run stays green** — the GitHub copy is the
  guaranteed one. **Retention:** after a *verified* upload, each repo
  keeps the **newest 3 versions** of every package per distro (grouped
  by package name, ordered by upload time — uniform across rpm/deb
  and future java/maven packages; `KEEP` in the workflow). Because
  the deletions run after the upload, a failed upload never leaves a
  repo thinner than before. The 2026-12-11 discovery: packagecloud
  free-tier storage is a monthly **high-watermark** (2 GB), and the
  old ~1 GB packages burned it for the cycle —
  `{"plan":["Upgrade to add more packages!"]}` until the monthly
  reset. At ~24 MB per artifact, keep-3 stays comfortably inside the
  free tier.
- **publish gating**: runs only on push events and
  repository_dispatch — `workflow_dispatch` builds and smoke-tests
  but never publishes, so the pipeline can be exercised on any
  branch before anything reaches the public repos (docs-only pushes
  never trigger the workflow at all)
- Packages and repo metadata are unsigned at the moment (HTTPS
  transport, `gpgcheck=0` / `[trusted=yes]` consumer configs);
  GPG-signing is a documented follow-up

`.github/workflows/upstream-check.yml`: daily (05:17 UTC) compares
`rpm/OLLAMA_VERSION` against ollama's latest release. A release must
be **≥ 3 days old** (stability gate, avoids hotfix churn); when
tracked, the version file is committed and pushed, and — because
pushes made with the repository's `GITHUB_TOKEN` never trigger
workflows — the check fires a `repository_dispatch` event
(`upstream-bump`, retried in-job) that makes `rpms.yml` rebuild and
publish. The up-to-date path also self-heals: it probes the GitHub
Pages `repo/MANIFEST` (the primary channel) for the build the
version file claims and re-dispatches a recovery rebuild if it is
missing. Scheduled workflows and repository dispatches run from the
default branch's copy of the workflow files, so this loop goes live
when the packaging branch merges to `main`.

## Adding a package

1. Add `rpm/SPECS/<name>.spec` (+ any `rpm/SOURCES/` files)
2. For debs, extend the `deb` job (or add a job per package)
3. Push to `rpm-pipeline` — Actions builds, smoke-tests, and
   publishes everything (use `workflow_dispatch` on a branch to
   build + smoke-test without publishing)

## Maven repository (`repo/maven/`)

The gh-pages tree also hosts a plain **m2-layout Maven repository**
at `https://flossware.github.io/thinkpad-p1-gen8/repo/maven`
consumable anonymously:

```xml
<repository>
  <id>flossware-pages</id>
  <url>https://flossware.github.io/thinkpad-p1-gen8/repo/maven</url>
</repository>
```

No artifacts are published there yet — a packaging job stages a full
m2 tree (`groupId/artifactId/version/` with `.pom`, `.jar`, checksums,
`maven-metadata.xml`, e.g. via
`mvn deploy -DaltDeploymentRepository=...file://...`) into
`repo/maven/`, and the same `publish-gh` job ships it. The maven tree
**accumulates versions** (published without `--delete`, unlike the
rpm/deb trees). GitHub Packages is deliberately not used: its Maven
registry requires a token even for public reads. GPG-signing the
metadata is a follow-up; HTTPS transport carries the trust for now.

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
- packagecloud free-tier storage is a 2 GB monthly high-watermark
  (deletions do NOT refund the current cycle): ship the minimal runner
  set (CPU+Vulkan) and cap retention (newest 3 per package) — two
  distro copies of the full ~1.2 GB tree exhausted the quota
  (2026-12-10/11)
