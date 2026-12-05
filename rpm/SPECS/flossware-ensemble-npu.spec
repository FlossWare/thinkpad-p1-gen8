Name:           flossware-ensemble-npu
Version:        1.0.0
Release:        1%{?dist}
Summary:        Ensemble NPU generation service — OpenAI-compatible :8795 with CPU fallback

License:        MIT
URL:            https://github.com/FlossWare/thinkpad-p1-gen8
Source0:        ensemble-npu.py
Source1:        ensemble-npu.service
BuildArch:      noarch
Requires:       python3, systemd
%global __brp_check_rpaths %{nil}

%description
The ensemble stack's NPU generation microservice: OpenAI-compatible
chat completions on the P1 Gen 8 NPU. NOTE (2026-12): the 2026-12
driver update broke the NPU compiler paths — the service fails safe
to CPU (~15-20 tok/s) until the driver saga resolves; see the
thinkpad-p1-gen8 docs.

Runtime configuration via /etc/flossware/npu.env (optional).

%install
mkdir -p %{buildroot}/usr/lib/flossware
mkdir -p %{buildroot}%{_unitdir}
install -m 0755 %{SOURCE0} %{buildroot}/usr/lib/flossware/ensemble-npu.py
install -m 0644 %{SOURCE1} %{buildroot}%{_unitdir}/ensemble-npu.service

%post
systemctl daemon-reload >/dev/null 2>&1 || :

%files
/usr/lib/flossware/ensemble-npu.py
%{_unitdir}/ensemble-npu.service

%changelog
* Sat Dec 05 2026 Flossy <scot.floess@gmail.com> - 1.0.0-1
- First package: NPU generation service (CPU fallback active).
