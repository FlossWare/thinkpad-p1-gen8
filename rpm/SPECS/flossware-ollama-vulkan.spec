Name:           flossware-ollama-vulkan
Version:        0.40.17
Release:        2%{?dist}
Summary:        Ollama with the Vulkan backend, wired for the ThinkPad P1 Gen 8 Arc iGPU

License:        MIT
URL:            https://github.com/FlossWare/thinkpad-p1-gen8
# Official tarball build with the Vulkan backend (the distro ollama is
# CUDA/ROCm-only and silently falls back to CPU on Intel iGPUs).
Source0:        https://github.com/ollama/ollama/releases/download/v%{version}/ollama-linux-amd64.tar.zst
Source1:        vulkan.conf
Source2:        models.conf
Source4:        ollama.service
Source5:        sysusers.conf
BuildArch:      x86_64
# rpm paths need these macros even for a no-compile build
BuildRequires:  systemd-rpm-macros
# %pre useradd fallback
Requires(pre):  shadow-utils
# ollama dlopens these at runtime for the Vulkan backend
Requires:       vulkan-loader
Requires:       mesa-vulkan-drivers
Requires:       systemd
Conflicts:      ollama
# upstream prebuilt .so files carry build-machine runpaths —
# ship verbatim, skip the rpath QA
%global __brp_check_rpaths %{nil}
%global debug_package %{nil}

%description
Installs the official Vulkan-backend Ollama binary tree under
/usr/local, together with a complete ollama.service unit running as the
system user "ollama" and the systemd drop-ins that enable the
integrated GPU:
  OLLAMA_VULKAN=1, OLLAMA_IGPU_ENABLE=1 (mandatory — Vulkan finds the
  iGPU but drops it as "integrated" without the second flag)
  OLLAMA_MODELS=/var/lib/models/ollama (the model store, created and
  owned by this package)
Only the CPU and Vulkan runner libraries are shipped; the ~2.4 GB of
CUDA runner libraries in the upstream tarball are excluded (this build
is Vulkan/CPU-only — 0.40.17 verified by serving from the pruned tree
on the Arc iGPU). The model store is created (ollama:render, 0750) on
fresh install only; upgrades never touch a site-set store.

%prep
%setup -q -T -c -a 0

%build
# nothing to compile — official binaries

%install
mkdir -p %{buildroot}%{_prefix}/local/bin
mkdir -p %{buildroot}%{_prefix}/local/lib/ollama
install -m 0755 bin/ollama %{buildroot}%{_prefix}/local/bin/ollama
cp -a lib/ollama/* %{buildroot}%{_prefix}/local/lib/ollama/
# Vulkan/CPU-only package: drop the CUDA runner trees (~2.4 GB)
rm -rf %{buildroot}%{_prefix}/local/lib/ollama/cuda_*
mkdir -p %{buildroot}%{_unitdir}
install -m 0644 %{SOURCE4} %{buildroot}%{_unitdir}/ollama.service
mkdir -p %{buildroot}%{_unitdir}/ollama.service.d
install -m 0644 %{SOURCE1} %{buildroot}%{_unitdir}/ollama.service.d/vulkan.conf
install -m 0644 %{SOURCE2} %{buildroot}%{_unitdir}/ollama.service.d/models.conf
mkdir -p %{buildroot}%{_sysusersdir}
install -m 0644 %{SOURCE5} %{buildroot}%{_sysusersdir}/flossware-ollama-vulkan.conf
mkdir -p %{buildroot}/var/lib/models/ollama

%pre
# sysusers.d is the primary user declaration (rpm generates the
# user(ollama) provide from it); this guard covers exotic cases
getent group render >/dev/null || groupadd -r render
getent passwd ollama >/dev/null || \
  useradd -r -d /var/lib/models/ollama \
    -s /usr/sbin/nologin -c "Ollama service user" ollama

%post
# create the model store only when missing (fresh install, or an
# upgrade from a package that never created one); an existing store —
# including a site-chowned one — is never touched (the %ghost %files
# entry keeps rpm's hands off it)
if [ ! -d /var/lib/models/ollama ]; then
    mkdir -p /var/lib/models/ollama
    chown ollama:render /var/lib/models/ollama
    chmod 0750 /var/lib/models/ollama
fi
%systemd_post ollama.service

%preun
%systemd_preun ollama.service

%postun
%systemd_postun_with_restart ollama.service

%files
%{_prefix}/local/bin/ollama
%dir %{_prefix}/local/lib/ollama
%{_prefix}/local/lib/ollama/*
%{_unitdir}/ollama.service
%{_unitdir}/ollama.service.d/vulkan.conf
%{_unitdir}/ollama.service.d/models.conf
%ghost %dir /var/lib/models/ollama
%{_sysusersdir}/flossware-ollama-vulkan.conf

%changelog
* Thu Dec 10 2026 Flossy <scot.floess@gmail.com> - 0.40.17-2
- Post-review fixes: ship a complete ollama.service unit running as a
  new system user "ollama" (was: drop-ins only, no base unit, hardwired
  User=sfloess), create and own /var/lib/models/ollama, require
  vulkan-loader + mesa-vulkan-drivers, ship CPU+Vulkan runners only
  (exclude ~2.4 GB of CUDA runner libs; frees the packagecloud quota).
* Sat Dec 05 2026 Flossy <scot.floess@gmail.com> - 0.40.17-1
- First package: cements the 2026-12-05 manual /usr/local relocation
  (Vulkan iGPU serving on the P1 Gen 8) as a reproducible artifact.
