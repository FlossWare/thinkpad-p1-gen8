Name:           flossware-ensemble-embed
Version:        1.0.0
Release:        1%{?dist}
Summary:        Ensemble GPU embedder — OpenVINO nomic-embed-text-v1.5 REST service

License:        MIT
URL:            https://github.com/FlossWare/thinkpad-p1-gen8
Source0:        ensemble-embed.py
Source1:        ensemble_embed_lib.py
Source2:        ensemble-embed.service
BuildArch:      noarch
Requires:       python3, systemd
%global __brp_check_rpaths %{nil}

%description
The ensemble stack's embedding microservice: POST /embeddings with
{"texts": [...], "mode": "document"|"query"} -> nomic-embed-text-v1.5
vectors (768d). OpenVINO GPU backend on the P1 Gen 8 Arc iGPU.

Prerequisites (not bundled):
- python3-openvino (pip or dnf) — the GPU path was validated against
  the 2026.5 runtime; set LD_LIBRARY_PATH overrides in
  /etc/flossware/embed.env if the distro runtime diverges
- The model snapshot at /var/lib/models/embeddings/nomic-embed-text-v1.5
  (onnx/ subdir with model_fp16.onnx + model.onnx)

%install
mkdir -p %{buildroot}/usr/lib/flossware
mkdir -p %{buildroot}%{_unitdir}
install -m 0755 %{SOURCE0} %{buildroot}/usr/lib/flossware/ensemble-embed.py
install -m 0644 %{SOURCE1} %{buildroot}/usr/lib/flossware/ensemble_embed_lib.py
install -m 0644 %{SOURCE2} %{buildroot}%{_unitdir}/ensemble-embed.service

%post
getent group render >/dev/null || groupadd render
systemctl daemon-reload >/dev/null 2>&1 || :

%files
/usr/lib/flossware/ensemble-embed.py
/usr/lib/flossware/ensemble_embed_lib.py
%{_unitdir}/ensemble-embed.service

%changelog
* Sat Dec 05 2026 Flossy <scot.floess@gmail.com> - 1.0.0-1
- First package: the GPU embedder both ensemble VMs consume.
