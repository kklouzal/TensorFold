#!/usr/bin/env python3
"""Pinned CPU media inputs for the separate V100 source-image producer.

Network acquisition is bounded and resumable; only complete exact artifacts
publish. This tool does not select an alternate processor or qualify media/model
execution. Source builds and installed semantic controls are separate gates.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import os
from pathlib import Path
import stat
import subprocess
import tarfile
from urllib.parse import urlsplit

from packaging.utils import parse_wheel_filename
from packaging.version import Version

from source_foundation import canonical, expected_identity, file_identity, read_json, read_document, runtime_identity as foundation_runtime_identity, ninja_tool_identity


def source_inventory(row, downloads, sources):
    """Verify every archive input and separately bind completed generated cache bytes."""
    archive, root = downloads / row["artifact"], sources / row["name"]
    if root.is_symlink() or not root.is_dir():
        raise ValueError("media source root must be an owned non-aliased directory")
    if file_identity(archive) != expected_identity(row):
        raise ValueError("media source archive differs from its exact pin")
    originals, generated, names, total, unpacked = [], [], set(), 0, 0
    with tarfile.open(archive) as reader:
        for member in reader:
            unpacked += max(0, member.size)
            if len(originals) >= 200000 or unpacked > row["extraction_max_bytes"]:
                raise ValueError("media source archive exceeded its extraction budget")
            relative = Path(*Path(member.name).parts[1:])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("media archive path escapes its source root")
            path = root / relative
            if member.isfile():
                with reader.extractfile(member) as stream:
                    wanted = {"bytes": member.size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
                if path.is_symlink() or file_identity(path) != wanted:
                    raise ValueError("media source input changed: " + str(path))
                originals.append({"path": str(relative), **wanted})
                names.add(str(relative))
            elif member.issym():
                if (not path.is_symlink() or os.readlink(path) != member.linkname
                        or not path.resolve(strict=True).is_relative_to(root.resolve(strict=True))):
                    raise ValueError("media source link differs or leaves its archive closure")
                originals.append({"path": str(relative), "symlink": member.linkname})
                names.add(str(relative))
            elif not member.isdir():
                raise ValueError("media source archive contains an unsupported entry type")
    for path in root.rglob("*"):
        relative = str(path.relative_to(root))
        if relative in names:
            continue
        if path.is_symlink():
            raise ValueError("generated media source cache may not introduce aliases")
        if path.is_dir():
            continue
        total += path.stat(follow_symlinks=False).st_size
        if len(generated) >= 200000 or total > 2 << 30:
            raise ValueError("generated media source cache exceeded its byte/file budget")
        identity = file_identity(path)
        generated.append({"path": relative, **identity})
    return {"schema": "providerone.v100-media-source-cache", "version": 1,
            "source": row["name"], "archive": expected_identity(row),
            "original_files": len(originals), "original_inventory_sha256": hashlib.sha256(canonical(originals)).hexdigest(),
            "generated_outputs": sorted(generated, key=lambda row: row["path"])}


def verify_source(row, downloads, sources, receipt=None):
    actual = source_inventory(row, downloads, sources)
    if receipt is not None and receipt.exists():
        if read_json(receipt)[0] != actual:
            raise ValueError("media source cache differs from its last completed stage; prepare a fresh source root")
    elif actual["generated_outputs"]:
        raise ValueError("unrecorded generated media source inputs; prepare a fresh source root")
    return actual


def prefix_inventory(prefix):
    result = {}
    for path in prefix.rglob("*"):
        if len(result) >= 100000:
            raise ValueError("media native prefix exceeded its file inventory budget")
        if path.is_symlink():
            if not path.resolve(strict=True).is_relative_to(prefix.resolve(strict=True)):
                raise ValueError("media native alias leaves its owned prefix")
            result[str(path.relative_to(prefix))] = {"symlink": os.readlink(path)}
        elif path.is_file():
            result[str(path.relative_to(prefix))] = file_identity(path)
    return result


def _durable_bytes(path, payload, *, exclusive=False):
    def regular(name, flags):
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("media receipt publication requires a regular file")
        except BaseException:
            os.close(fd)
            raise
        return fd
    with open(path, "xb" if exclusive else "wb", opener=regular) as stream:
        if stream.write(payload) != len(payload):
            raise OSError("short media receipt write")
        stream.flush()
        os.fsync(stream.fileno())


def _sync_parent(path):
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _pyav_build_ext_plan(state, jobs):
    config = state.resolve() / "build" / ("pyav-build-ext-" + jobs + ".cfg")
    payload = ("[build_ext]\nparallel = " + jobs + "\n").encode("ascii")
    return config, payload, {"config_path": str(config),
        "config": {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
        "setuptools": read_json(Path(__file__).with_name("media-build-amd64.json"))[0]["packages"]["setuptools"]["version"],
        "effective_parallel": int(jobs)}


def _pyav_build_ext(state, jobs, *, prepare=False, active=False):
    """Parse supported configuration, without importing or building PyAV.

    Pending facts are intent until this preflight and the build succeed. The
    completed receipt reports parser selection, never observed worker counts.
    """
    config, payload, expected = _pyav_build_ext_plan(state, jobs)
    if active and os.environ.get("DIST_EXTRA_CONFIG") != str(config):
        raise ValueError("PyAV requires its exact owned DIST_EXTRA_CONFIG")
    if prepare:
        if (config.exists() or config.is_symlink()) and read_document(config) != payload:
            raise ValueError("existing PyAV build_ext config differs from its immutable policy")
        # The exclusive pending owner can refresh identical bytes durably; a
        # previous interrupted fsync must not be mistaken for durable reuse.
        _durable_bytes(config, payload)
        _sync_parent(config)
    # Exact read-back equality establishes the recorded size/hash without a
    # second unbounded hash pass over an unexpectedly changed config file.
    if read_document(config) != payload:
        raise ValueError("PyAV build_ext config changed after preparation")
    if importlib.metadata.version("setuptools") != expected["setuptools"]:
        raise ValueError("PyAV build_ext requires its selected locked setuptools version")
    from setuptools import Distribution

    distribution = Distribution({"script_name": "setup.py",
        "script_args": ["build_ext", "--inplace", "--debug"]})
    if active and distribution.find_config_files()[-1:] != [str(config)]:
        raise ValueError("setuptools did not discover the owned final DIST_EXTRA_CONFIG")
    # Parse the final override in isolation: this preflight selects build_ext,
    # it must not execute project metadata hooks from the helper's caller cwd.
    distribution.parse_config_files([str(config)])
    distribution.parse_command_line()
    command = distribution.get_command_obj("build_ext")
    command.ensure_finalized()
    if type(command.parallel) is not int or command.parallel != expected["effective_parallel"]:
        raise ValueError("PyAV effective build_ext parallel differs from its declared jobs")
    return {**expected, "effective_parallel": command.parallel}


def begin_build_environment(state, stage, script):
    """No build effects may begin before both file and directory sync succeed."""
    pending = state / "receipts" / ("build-environment-" + stage + ".pending")
    controls = {name: os.environ[name] for name in ("MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL", "OMP_NUM_THREADS")}
    if (controls["MAX_JOBS"] not in tuple(map(str, range(1, 65)))
            or any(value != controls["MAX_JOBS"] for value in controls.values())):
        raise ValueError("media build controls require matching canonical jobs 1..64")
    values = {"schema": "providerone.v100-media-build-environment", "version": 2 if stage == "pyav" else 1, "stage": stage,
              "producer_script_sha256": file_identity(script)["sha256"],
              "producer_helper_sha256": file_identity(Path(__file__))["sha256"], **controls}
    if stage == "pyav":
        values["pyav_build_ext"] = _pyav_build_ext_plan(state, controls["MAX_JOBS"])[2]
    _durable_bytes(pending, canonical(values) + b"\n", exclusive=True)
    _sync_parent(pending)
    if stage == "pyav":
        _pyav_build_ext(state, controls["MAX_JOBS"], prepare=True, active=True)


def complete_build_environment(state, stage):
    """Keep the durable intent until completed publication and retirement finish.

    Prior facts have a durable backup. If any publication/retirement step fails,
    restore the intent gate and prior completed facts; failed restoration is
    reported with the primary failure and requires explicit owner recovery.
    """
    base = state / "receipts" / ("build-environment-" + stage)
    pending, target = base.with_suffix(".pending"), base.with_suffix(".json")
    values, raw = read_json(pending)
    if stage == "pyav" and canonical(_pyav_build_ext(state, values["MAX_JOBS"], active=True)) != canonical(values["pyav_build_ext"]):
        raise ValueError("PyAV build_ext changed during the build")
    prior = read_document(target) if target.exists() else None
    if prior is not None:
        _durable_bytes(base.with_suffix(".previous"), prior)
        _sync_parent(target)
    values["source_receipt_sha256"] = file_identity(state / "receipts" / ("source-" + stage + ".json"))["sha256"]
    try:
        candidate = base.with_suffix(".publishing")
        _durable_bytes(candidate, canonical(values) + b"\n")
        os.replace(candidate, target)
        _sync_parent(target)
        pending.unlink()
        _sync_parent(target)
    except BaseException as error:
        recovery = []
        try:
            if not pending.exists():
                _durable_bytes(pending, raw, exclusive=True)
                _sync_parent(pending)
        except BaseException as failure:
            recovery.append(failure)
        try:
            if prior is None:
                if target.exists():
                    target.unlink()
                    _sync_parent(target)
            elif not target.exists() or read_document(target) != prior:
                rollback = base.with_suffix(".rollback")
                _durable_bytes(rollback, prior)
                os.replace(rollback, target)
                _sync_parent(target)
        except BaseException as failure:
            recovery.append(failure)
        if recovery:
            raise BaseExceptionGroup("media environment publication and recovery failed; retain pending/previous facts",
                                     [error, *recovery]) from None
        raise

def build_environments(state, sources, script_sha256, helper_sha256):
    """Completed stage resource facts, never inferred from current export env."""
    result = {}
    controls = ("MAX_JOBS", "CMAKE_BUILD_PARALLEL_LEVEL", "OMP_NUM_THREADS")
    fields = {"schema", "version", "stage", "producer_script_sha256", "producer_helper_sha256", "source_receipt_sha256", *controls}
    for stage, source in sources.items():
        base = state / "receipts" / ("build-environment-" + stage)
        if base.with_suffix(".pending").exists() or base.with_suffix(".pending").is_symlink():
            raise ValueError("media export has an unfinished build-environment attempt: " + stage)
        value = read_json(base.with_suffix(".json"))[0]
        expected_fields = fields | ({"pyav_build_ext"} if stage == "pyav" else set())
        if (type(value) is not dict or set(value) != expected_fields
                or value["schema"] != "providerone.v100-media-build-environment"
                or type(value["version"]) is not int or value["version"] != (2 if stage == "pyav" else 1) or value["stage"] != stage
                or value["producer_script_sha256"] != script_sha256 or value["producer_helper_sha256"] != helper_sha256
                or value["source_receipt_sha256"] != source["sha256"]
                or value["MAX_JOBS"] not in tuple(map(str, range(1, 65)))
                or any(value[name] != value["MAX_JOBS"] for name in controls)):
            raise ValueError("media build environment differs from its actual stage/source/policy: " + stage)
        if stage == "pyav" and canonical(_pyav_build_ext(state, value["MAX_JOBS"])) != canonical(value["pyav_build_ext"]):
            raise ValueError("PyAV build_ext export differs from its completed stage facts")
        result[stage] = value
    return result




def native_requirements(pins, source_apt, source_apt_bytes):
    selected = {row["package"]: row for row in source_apt["packages"]}
    names = pins["native_requirements"]
    if not names or len(set(names)) != len(names) or any(name not in selected for name in names):
        raise ValueError("media native requirements must be provided by the selected foundation bundle")
    return {"schema": "providerone.v100-media-native-requirements", "version": 1,
            "role": "foundation-provided packages; verify only, never reinstall",
            "source_apt_bundle_sha256": hashlib.sha256(source_apt_bytes).hexdigest(),
            "packages": [selected[name] for name in names]}


def verify_native_requirements(requirements, foundation_pins):
    if requirements["source_apt_bundle_sha256"] != foundation_pins["source_apt_bundle_sha256"]:
        raise ValueError("media native requirements refer to a different foundation bundle")
    names = [row["package"] for row in requirements["packages"]]
    result = subprocess.check_output(["dpkg-query", "-W", "-f=${Package}\t${Version}\t${Architecture}\t${db:Status-Status}\n", *names], text=True)
    actual = {}
    for line in result.splitlines():
        package, version, architecture, status = line.split("\t")
        actual[package] = (version, architecture, status)
    expected = {row["package"]: (row["version"], row["architecture"], "installed") for row in requirements["packages"]}
    if actual != expected:
        raise ValueError("media native packages differ from their protected foundation requirements")
    return actual


def verify_owned_wheels(pins, directory, build=None):
    """Only CPU TorchVision and PyAV may install from the media source wheel set."""
    versions = {row["name"]: row.get("version") for row in pins["artifacts"]}
    expected = {"torchvision": Version(versions["torchvision"] + "+tfcpu"), "av": Version(versions["pyav"])}
    selected = {}
    paths = sorted(directory.glob("*.whl"))
    for path in paths:
        name, version, _, _ = parse_wheel_filename(path.name)
        if name not in expected or name in selected or version != expected[name]:
            raise ValueError("media wheel set must contain only the selected CPU TorchVision and PyAV providers")
        selected[name] = path
    if selected.keys() != expected.keys():
        raise ValueError("media export needs exactly its two completed source wheels")
    if build is not None and {path.name: file_identity(path) for path in paths} != build.get("source_wheels"):
        raise ValueError("media wheel inputs differ from their completed build receipt")
    return paths


def inherited_transformers_identity(pins, base_runtime):
    """Seal the already selected published provider without reinstalling it."""
    expected = pins["processor"]["provider"]
    if expected["kind"] != "foundation-published-wheel" or expected["distribution"] != "transformers":
        raise ValueError("media processor must retain its selected foundation provider")
    selected = base_runtime["packages"]["transformers"]
    dist = importlib.metadata.distribution("transformers")
    if dist.version != selected["version"] or list(dist.requires or ()) != selected.get("requires_dist", []):
        raise ValueError("foundation Transformers version or genuine requirements changed")
    files = {}
    metadata_members = []
    for member in dist.files or ():
        name = str(member)
        if name.endswith(".dist-info/METADATA"):
            metadata_members.append(Path(dist.locate_file(member)))
        if name.startswith("transformers/") and not name.endswith((".pyc", ".pyo")):
            files[name] = file_identity(Path(dist.locate_file(member)))
    payload_hash = hashlib.sha256(canonical(files)).hexdigest()
    if (len(files) != expected["runtime_package_files"] or payload_hash != expected["runtime_payload_sha256"]
            or len(metadata_members) != 1 or file_identity(metadata_members[0])["sha256"] != expected["metadata_sha256"]):
        raise ValueError("foundation Transformers payload or genuine METADATA differs from its published provider")
    return {"distribution": "transformers", "provider": "foundation-published-wheel", "version": dist.version,
            "wheel": {key: selected[key] for key in ("url", "sha256")},
            "runtime_package_files": len(files), "runtime_payload_sha256": payload_hash,
            "metadata_sha256": expected["metadata_sha256"]}


def capture_build(pins, state, project, *, base_runtime):
    inputs = {}
    for row in pins["artifacts"]:
        if row["kind"] == "source-archive":
            receipt = state / "receipts" / ("source-" + row["name"] + ".json")
            verify_source(row, state / "downloads", state / "sources", receipt)
            inputs[row["name"]] = file_identity(receipt)
    wheels = verify_owned_wheels(pins, state / "wheels")
    inherited = read_json(state / "receipts/base-transformers-before.json")[0]
    if inherited != inherited_transformers_identity(pins, base_runtime):
        raise ValueError("media build changed the inherited Transformers provider")
    owned = ["source_foundation.py", "media_foundation.py", "media_build.sh", "media_probe.py", "Dockerfile.media", "media-pins.json",
             "media-native-apt.json", "media-runtime-amd64.json", "media-build-amd64.json",
             "media-build-constraints.txt", "requirements-media-runtime-amd64.lock",
             "requirements-media-runtime-offline-amd64.lock", "requirements-media-build-amd64.lock",
             "requirements-media-build-offline-amd64.lock"]
    ninja = ninja_tool_identity(read_json(project / "deploy/v100/media-build-amd64.json")[0], state / "support-wheels")
    if read_json(state / "receipts/ninja-toolchain.json")[0] != ninja:
        raise ValueError("media build changed its selected Ninja tool identity")
    producers = {name: file_identity(project / "deploy/v100" / name) for name in owned}
    environments = build_environments(state, inputs, producers["media_build.sh"]["sha256"],
                                      producers["media_foundation.py"]["sha256"])
    return {"schema": "providerone.v100-media-build", "version": 1,
            "pins_sha256": hashlib.sha256(canonical(pins)).hexdigest(), "source_receipts": inputs,
            "source_wheels": {path.name: file_identity(path) for path in wheels},
            "native_prefix": prefix_inventory(state / "native"), "ninja_toolchain": ninja,
            "inherited_providers": {"transformers": inherited},
            "producer_inputs": producers, "build_environments": environments,
            "release_qualified": False}


def runtime_inventory():
    """Describe actual registries and pinned consumers; registration alone is no decode proof."""
    import av
    import PIL
    from PIL import features
    import torch
    import torchvision
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel

    decoders = []
    for name in sorted(av.codecs_available):
        try:
            codec = av.Codec(name, "r")
        except av.codec.codec.UnknownCodecError:
            continue
        decoders.append({"name": name, "type": codec.type, "description": codec.long_name})
    demuxers = []
    for name in sorted(av.formats_available):
        container = av.ContainerFormat(name)
        if container.is_input:
            demuxers.append({"name": name, "description": container.long_name})
    prefix = Path("/opt/providerone-media/ffmpeg-9.0.2/lib")
    library = ctypes.CDLL(str(prefix / "libavutil.so.61"))
    library.avutil_configuration.restype = ctypes.c_char_p
    configuration = library.avutil_configuration().decode("utf-8")
    dav1d = ctypes.CDLL("/opt/providerone-media/dav1d-1.5.4/lib/libdav1d.so")
    dav1d.dav1d_version.restype = ctypes.c_char_p
    mapped = foundation_runtime_identity(read_json(Path("/opt/providerone-pins/source-pins.json"))[0])["mapped_libraries"]
    providers = {}
    for stem in (*av.library_versions, "libdav1d"):
        matches = sorted(path for path in mapped if Path(path).name.startswith(stem + ".so"))
        owner = Path("/opt/providerone-media/dav1d-1.5.4/lib") if stem == "libdav1d" else prefix
        expected_root = owner.resolve(strict=True)
        if len(matches) != 1 or not Path(matches[0]).is_relative_to(expected_root):
            raise ValueError("loaded media provider differs from its owned prefix: " + stem)
        providers[stem] = matches[0]
    if not torchvision.extension._has_ops():
        raise ValueError("source CPU TorchVision native operators did not load")
    return {"packages": {name: importlib.metadata.version(name) for name in
                         ("torch", "torchvision", "transformers", "av", "pillow")},
            "torch_source": torch.version.git_version, "torch_cuda": torch.version.cuda,
            "torchvision_cuda": torchvision.extension._check_cuda_version(),
            "processor_classes": [item.__module__ + "." + item.__name__ for item in
                                  (Qwen2VLImageProcessor, Qwen3VLVideoProcessor, Qwen4ExpVisionModel)],
            "image_backend": "torchvision", "decoder_backend": "pyav",
            "ffmpeg_versions": {key: list(value) for key, value in av.library_versions.items()},
            "loaded_media_providers": providers,
            "ffmpeg_configuration": configuration, "decoders": decoders, "demuxers": demuxers,
            "decoder_inventory_scope": "registered decoder names, not per-codec execution qualification",
            "cpu_av1_provider": "libdav1d",
            "dav1d_version": dav1d.dav1d_version().decode("utf-8"),
            "known_unavailable_cpu_decoders": {"av1": "FFmpeg native av1 is hardware-only; CPU AV1 uses libdav1d"},
            "pillow": {"version": PIL.__version__, "jpeg": features.version_codec("jpg"),
                       "zlib": features.version_codec("zlib"), "webp": features.version_module("webp")}}


def installed_paths(package_names, prefix, metadata):
    paths = {str(Path(__file__).resolve(strict=True))}
    for name in package_names:
        distribution = importlib.metadata.distribution(name)
        for item in distribution.files or ():
            if not str(item).endswith((".pyc", ".pyo")):
                paths.add(str(Path(distribution.locate_file(item)).resolve(strict=True)))
    for root in (prefix, metadata):
        for path in root.rglob("*"):
            if path.is_file() and path.name != "media-install.json":
                paths.add(str(path.resolve(strict=True)))
    # These exact Debian libraries are used by TorchVision's CPU image extension.
    for pattern in ("libjpeg.so*", "libpng16.so*", "libwebp*.so*", "libsharpyuv.so*"):
        for path in Path("/usr/lib/x86_64-linux-gnu").glob(pattern):
            if path.is_file():
                paths.add(str(path.resolve(strict=True)))
    if not 1 <= len(paths) <= 100000:
        raise ValueError("installed media inventory exceeded its file budget")
    return paths


def capture_install(pins, runtime, base_runtime, metadata, wheels):
    """Seal added media bytes without changing the selected Torch/native provider authority."""
    build = read_json(metadata / "media-build.json")[0]
    if (build.get("schema") != "providerone.v100-media-build" or type(build.get("version")) is not int
            or build["version"] != 1 or build.get("pins_sha256") != hashlib.sha256(canonical(pins)).hexdigest()
            or prefix_inventory(Path("/opt/providerone-media")) != build.get("native_prefix")
            or file_identity(Path(__file__)) != build["producer_inputs"]["media_foundation.py"]
            or file_identity(Path("/opt/providerone-pins/source_foundation.py")) != build["producer_inputs"]["source_foundation.py"]):
        raise ValueError("installed media bytes differ from their completed source-build receipt")
    verify_owned_wheels(pins, wheels, build)
    inherited = inherited_transformers_identity(pins, base_runtime)
    if (inherited != read_json(metadata / "base-transformers-before.json")[0]
            or inherited != build.get("inherited_providers", {}).get("transformers")):
        raise ValueError("media installation changed the inherited Transformers provider")
    for name, expected in build["source_receipts"].items():
        if file_identity(metadata / ("source-" + name + ".json")) != expected_identity(expected):
            raise ValueError("installed media source receipt differs from the completed build")
    selected = sorted((runtime["packages"].keys() - base_runtime["packages"].keys()) |
                      {"torchvision", "transformers", "av"})
    for name, row in runtime["packages"].items():
        if importlib.metadata.version(name) != row["version"]:
            raise ValueError("installed support dependency differs from its media lock: " + name)
    for row in pins["artifacts"]:
        if row["kind"] in ("processor-config", "decoder-fixture") and file_identity(metadata / row["artifact"]) != expected_identity(row):
            raise ValueError("installed official processor configuration differs from its pin")
    actual = runtime_inventory()
    versions = {row["name"]: row.get("version") for row in pins["artifacts"]}
    expected = {"torchvision": versions["torchvision"] + "+tfcpu", "transformers": versions["transformers"],
                "av": versions["pyav"], "pillow": runtime["packages"]["pillow"]["version"]}
    if (any(actual["packages"][name] != version for name, version in expected.items())
            or actual["torchvision_cuda"] != -1):
        raise ValueError("installed media providers differ from the pinned CPU source build")
    paths = installed_paths(selected, Path("/opt/providerone-media"), metadata)
    return {"schema": "providerone.v100-media-install", "version": 1,
            "pins_sha256": hashlib.sha256(canonical(pins)).hexdigest(),
            "packages": selected, "runtime": actual, "inherited_providers": {"transformers": inherited},
            "artifacts": [{"path": path, **file_identity(path)} for path in sorted(paths)],
            "evidence_class": "CPU-source-built-media-software", "release_qualified": False,
            "pending_gates": ["service-input-bounds-and-format-parity", "SC117-mmproj-model-equivalence",
                              "V100-device-resource-quality-performance", "compiler-6111901"]}


def audit_install(manifest, pins):
    if (manifest.get("schema") != "providerone.v100-media-install" or type(manifest.get("version")) is not int
            or manifest["version"] != 1 or manifest.get("release_qualified") is not False
            or manifest.get("pins_sha256") != hashlib.sha256(canonical(pins)).hexdigest()):
        raise ValueError("unsupported installed media software manifest")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not 1 <= len(artifacts) <= 100000:
        raise ValueError("media artifact inventory must be bounded")
    seen = set()
    for row in artifacts:
        path = Path(row["path"])
        if not path.is_absolute() or path.resolve(strict=True) != path or str(path) in seen:
            raise ValueError("media artifact paths must be unique canonical absolute paths")
        seen.add(str(path))
        if file_identity(path) != expected_identity(row):
            raise ValueError("installed media software artifact changed: " + str(path))
    if (installed_paths(manifest["packages"], Path("/opt/providerone-media"), Path("/opt/providerone-media-pins")) != seen
            or runtime_inventory() != manifest["runtime"]):
        raise ValueError("actual installed media software differs from its sealed inventory")
    return {"schema": "providerone.v100-media-audit", "version": 1, "software_integrity": "passed",
            "artifact_count": len(seen), "runtime_sha256": hashlib.sha256(canonical(manifest["runtime"])).hexdigest(),
            "release_qualified": False, "pending_gates": manifest["pending_gates"]}


def fetch_artifact(row, directory, *, deadline_s=900):
    name, url = row["artifact"], row["url"]
    wanted = expected_identity(row)
    if (not isinstance(name, str) or Path(name).name != name or name.startswith("-")
            or not isinstance(url, str) or any(char.isspace() for char in url)):
        raise ValueError("media input needs an exact local basename and bounded public URL")
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.username or parsed.password or parsed.fragment
            or parsed.hostname not in ("codeload.github.com", "github.com", "ffmpeg.org",
                                        "files.pythonhosted.org", "huggingface.co",
                                        "archive.ubuntu.com", "security.ubuntu.com",
                                        "download.videolan.org", "fate-suite.ffmpeg.org")):
        raise ValueError("media source input must use a declared official HTTPS origin")
    if type(deadline_s) is not int or not 1 <= deadline_s <= 3600 or not 0 < wanted["bytes"] <= 2 << 30:
        raise ValueError("media input transfer exceeds its declared deadline/byte budget")
    directory.mkdir(parents=True, exist_ok=True)
    target, partial = directory / name, directory / (name + ".part")
    try:
        complete = target.stat(follow_symlinks=False)
    except FileNotFoundError:
        complete = None
    if complete is not None:
        if not stat.S_ISREG(complete.st_mode):
            raise ValueError("cached media artifact must be a non-aliased regular file")
        if file_identity(target) != wanted:
            raise ValueError("cached media artifact identity differs from its pin: " + name)
        return "reused"
    try:
        info = partial.stat(follow_symlinks=False)
    except FileNotFoundError:
        info = None
    if info is not None:
        if not stat.S_ISREG(info.st_mode) or info.st_size > wanted["bytes"]:
            raise ValueError("media partial artifact must be a bounded regular file")
    command = ["curl", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
               "--continue-at", "-", "--connect-timeout", "20", "--max-time", str(deadline_s),
               "--max-filesize", str(wanted["bytes"]), "--output", str(partial), url]
    result = subprocess.run(command, capture_output=True, text=True, timeout=deadline_s + 30)
    if result.returncode:
        raise RuntimeError(f"media transfer {name} refused (curl exit {result.returncode}); partial retained")
    if file_identity(partial) != wanted:
        raise ValueError("downloaded media artifact differs from its exact pin; partial retained: " + name)
    os.replace(partial, target)
    return "downloaded"


def extract_source(row, downloads, sources, receipt=None):
    """Extract only the pinned archive into one source root, never over a cache."""
    name = row["name"]
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("media source name must remain inside its owned directory")
    archive = downloads / row["artifact"]
    target, pending = sources / name, sources / (name + ".extract")
    if pending.exists():
        raise ValueError("media source extraction is incomplete; inspect its retained pending root")
    if target.exists():
        verify_source(row, downloads, sources, receipt)
        return target
    if file_identity(archive) != expected_identity(row):
        raise ValueError("media source archive differs from its exact pin")
    maximum = row["extraction_max_bytes"]
    if type(maximum) is not int or not 0 < maximum <= 2 << 30:
        raise ValueError("media source needs a declared cumulative extraction bound")
    pending.mkdir(parents=True)
    with tarfile.open(archive) as stream:
        members, total = [], 0
        for member in stream:
            total += max(member.size, 0)
            if total > maximum or len(members) >= 200000:
                raise ValueError("media source archive exceeded its extraction budget")
            members.append(member)
        stream.extractall(pending, members=members, filter="data")
    roots = list(pending.iterdir())
    if len(roots) != 1 or not roots[0].is_dir():
        raise ValueError("media source archive must have one declared source root")
    roots[0].rename(target)
    pending.rmdir()
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "extract", "verify-source", "record-source", "capture-build", "capture-install", "audit", "begin-build-environment", "complete-build-environment", "render-native-requirements", "verify-native-requirements", "verify-wheels", "snapshot-inherited-provider", "verify-inherited-provider"))
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--downloads", type=Path)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--base-runtime", type=Path)
    parser.add_argument("--source-apt", type=Path)
    parser.add_argument("--foundation-pins", type=Path)
    parser.add_argument("--metadata", type=Path, default=Path("/opt/providerone-media-pins"))
    parser.add_argument("--source-name")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--producer-script", type=Path)
    parser.add_argument("--wheels", type=Path)
    args = parser.parse_args()
    pins = read_json(args.pins)[0]
    if args.command == "verify-native-requirements":
        if pins.get("schema") != "providerone.v100-media-native-requirements" or pins.get("version") != 1:
            raise ValueError("invalid media native requirement schema")
        verify_native_requirements(pins, read_json(args.foundation_pins)[0])
        return
    if (pins.get("schema") != "providerone.v100-media-inputs" or type(pins.get("version")) is not int
            or pins["version"] != 1):
        raise ValueError("unsupported media source input manifest")
    if args.command == "render-native-requirements":
        source_apt, raw = read_json(args.source_apt)
        args.receipt.write_bytes(canonical(native_requirements(pins, source_apt, raw)) + b"\n")
        return
    if args.command in ("begin-build-environment", "complete-build-environment"):
        stages = {row["name"] for row in pins["artifacts"] if row["kind"] == "source-archive"}
        if args.state is None or args.source_name not in stages:
            raise ValueError("media environment publication requires its exact owned stage/state")
        if args.command == "begin-build-environment":
            if args.producer_script is None:
                raise ValueError("media environment intent requires the executed producer script")
            begin_build_environment(args.state, args.source_name, args.producer_script)
        else:
            complete_build_environment(args.state, args.source_name)
        return
    if args.command == "verify-wheels":
        verify_owned_wheels(pins, args.wheels, read_json(args.receipt)[0])
        return
    if args.command == "verify-inherited-provider":
        if inherited_transformers_identity(pins, read_json(args.base_runtime)[0]) != read_json(args.receipt)[0]:
            raise ValueError("media preparation changed the inherited Transformers provider")
        return
    if args.command == "snapshot-inherited-provider":
        args.receipt.write_bytes(canonical(inherited_transformers_identity(pins, read_json(args.base_runtime)[0])) + b"\n")
        return
    if args.command == "capture-build":
        if args.state is None or args.project is None:
            raise ValueError("media build capture needs its completed state and canonical producer source")
        if args.base_runtime is None:
            raise ValueError("media export requires the actual foundation runtime receipt")
        build = capture_build(pins, args.state, args.project, base_runtime=read_json(args.base_runtime)[0])
        (args.state / "receipts/media-build.json").write_bytes(canonical(build) + b"\n")
        (args.state / "receipts/source-wheels.sha256").write_text("".join(
            row["sha256"] + "  " + name + "\n" for name, row in build["source_wheels"].items()))
        return
    if args.command == "capture-install":
        if args.runtime is None or args.base_runtime is None or args.wheels is None:
            raise ValueError("media install capture needs both dependency closures and actual source wheels")
        result = capture_install(pins, read_json(args.runtime)[0], read_json(args.base_runtime)[0], args.metadata, args.wheels)
        (args.metadata / "media-install.json").write_bytes(canonical(result) + b"\n")
        print(canonical({"artifact_count": len(result["artifacts"]), "release_qualified": False}).decode())
        return
    if args.command == "audit":
        print(canonical(audit_install(read_json(args.metadata / "media-install.json")[0], pins)).decode())
        return
    if args.command in ("verify-source", "record-source"):
        row = next(row for row in pins["artifacts"] if row["name"] == args.source_name and row["kind"] == "source-archive")
        if args.sources is None or args.downloads is None or args.receipt is None:
            raise ValueError("source cache verification needs its owned inputs and completed-stage receipt")
        if args.command == "verify-source":
            verify_source(row, args.downloads, args.sources, args.receipt)
        else:
            args.receipt.write_bytes(canonical(source_inventory(row, args.downloads, args.sources)) + b"\n")
        return
    if args.downloads is None:
        raise ValueError("media acquisition needs its declared download directory")
    for row in pins["artifacts"]:
        if args.command == "fetch":
            print(canonical({"artifact": row["artifact"], "status": fetch_artifact(row, args.downloads)}).decode())
        elif row.get("kind") == "source-archive":
            if args.sources is None:
                raise ValueError("source extraction needs its owned source directory")
            receipt = args.sources.parent / "receipts" / ("source-" + row["name"] + ".json")
            print(extract_source(row, args.downloads, args.sources, receipt))


if __name__ == "__main__":
    main()
