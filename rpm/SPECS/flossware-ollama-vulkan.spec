Name:           flossware-ollama-vulkan
Version:        0.40.17
Release:        1%{?dist}
Summary:        Ollama with the Vulkan backend, wired for the ThinkPad P1 Gen 8 Arc iGPU

License:        MIT
URL:            https://github.com/FlossWare/thinkpad-p1-gen8
# Official tarball build with the Vulkan backend (the distro ollama is
# CUDA/ROCm-only and silently falls back to CPU on Intel iGPUs).
Source0:        https://github.com/ollama/ollama/releases/download/v%{version}/ollama-linux-amd64.tar.zst
Source1:        vulkan.conf
Source2:        models.conf
Source3:        local-binary.conf
BuildArch:      x86_64
# upstream prebuilt .so files carry build-machine runpaths —
# ship verbatim, skip the rpath QA
%global __brp_check_rpaths %{nil}
%global debug_package %{nil}
Requires:       systemd
Conflicts:      ollama

%description
Installs the official Vulkan-backend Ollama binary tree under
/usr/local (SELinux-safe, relabel-proof), plus the systemd drop-ins
that enable the integrated GPU:
  OLLAMA_VULKAN=1, OLLAMA_IGPU_ENABLE=1 (mandatory — Vulkan finds the
  iGPU but drops it as "integrated" without the second flag)
  OLLAMA_MODELS=/var/lib/models/ollama (the fleet model store)
This packaging replaces the fragile ~/.local/bin install whose
hand-set SELinux labels break on every filesystem relabel.

%prep
%setup -q -T -c -a 0

%build
# nothing to compile — official binaries

%install
mkdir -p %{buildroot}%{_bindir}
mkdir -p %{buildroot}%{_prefix}/local/bin
mkdir -p %{buildroot}%{_prefix}/local/lib/ollama
install -m 0755 bin/ollama %{buildroot}%{_prefix}/local/bin/ollama
cp -a lib/ollama/* %{buildroot}%{_prefix}/local/lib/ollama/
mkdir -p %{buildroot}%{_unitdir}/ollama.service.d
install -m 0644 %{SOURCE1} %{buildroot}%{_unitdir}/ollama.service.d/vulkan.conf
install -m 0644 %{SOURCE2} %{buildroot}%{_unitdir}/ollama.service.d/models.conf
install -m 0644 %{SOURCE3} %{buildroot}%{_unitdir}/ollama.service.d/local-binary.conf

%post
# the model store is user-owned on the fleet
getent group render >/dev/null || groupadd render
systemctl daemon-reload >/dev/null 2>&1 || :
# never swap the binary without its matching runner tree (0.40.17
# server + older llama-server = "--load-mode" load failures that
# masquerade as per-model architecture errors)

%files
%{_prefix}/local/bin/ollama
%{_prefix}/local/lib/ollama/*
%{_unitdir}/ollama.service.d/vulkan.conf
%{_unitdir}/ollama.service.d/models.conf
%{_unitdir}/ollama.service.d/local-binary.conf

%changelog
* Sat Dec 05 2026 Flossy <scot.floess@gmail.com> - 0.40.17-1
- First package: cements the 2026-12-05 manual /usr/local relocation
  (Vulkan iGPU serving on the P1 Gen 8) as a reproducible artifact.
