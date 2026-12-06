"""Kaggle entrypoint for Showrunner's versioned manifest contract.

The worker intentionally uses WanGP's public headless WanGPSession API. It supports
allowlisted video models and image-reference inputs, not arbitrary local templates.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = 1
MANIFEST_FILE = "wangp-kaggle-manifest.json"
RESULTS_FILE = "wangp-kaggle-results.json"
STATUS_FILE = "wangp-kaggle-status.json"
ASSET_ARCHIVE = "wangp-assets.zip"
SOURCE_ARCHIVE = "wangp-source.zip"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm"}
MAX_SOURCE_ARCHIVE_FILES = 100_000
MAX_SOURCE_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
RUNTIME_REQUIREMENTS = (
    "optimum-quanto==0.2.7",
    "comfy-kitchen==0.2.35",
    "diffusers==0.36.0",
    "transformers==4.54.0",
    "numpy==2.1.2",
    "ftfy",
    "tiktoken",
    "fugashi>=1.2.0",
    "unidic-lite>=1.0.0",
    "open_clip_torch>=2.29.0",
    "orjson==3.11.6",
    "ffmpeg-python==0.2.0",
    "gitpython==3.1.45",
)
SUPPORTED_MEDIA_SETTINGS = {"image_refs", "image_start", "image_end"}
SOURCE_SECRET_FILE = re.compile(r"(?:^|[._-])(?:kaggle\.json|credentials?|secrets?|tokens?|api[_-]?keys?|passwords?)(?:$|[._-])|^\.env(?:$|\.)", re.I)
_DATASET_REFERENCE = re.compile(r"^[A-Za-z0-9_-]+/[A-Za-z0-9._-]+$")


class WorkerError(RuntimeError):
    """A manifest, setup or WanGP API error safe to report as shot status."""


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _canonical_manifest_hash(manifest: dict[str, Any]) -> str:
    unhashed = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    encoded = json.dumps(unhashed, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _worker_source_sha256(root: Path) -> str:
    path = root if root.is_file() else root / "worker.py"
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _meaningful(value: Any) -> bool:
    return value not in (None, "", [])


def validate_manifest(manifest: Any, worker_config: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise WorkerError("Unsupported or invalid manifest schema_version.")
    if not isinstance(manifest.get("request_id"), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{7,63}", manifest["request_id"]):
        raise WorkerError("Manifest request_id is invalid.")
    if manifest.get("manifest_sha256") != _canonical_manifest_hash(manifest):
        raise WorkerError("Manifest SHA-256 does not match its contents.")
    if not isinstance(manifest.get("worker_source_sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", manifest["worker_source_sha256"]):
        raise WorkerError("Manifest worker_source_sha256 is missing or invalid.")
    if not isinstance(worker_config, dict) or worker_config.get("schema_version") != SCHEMA_VERSION:
        raise WorkerError("worker-config.json has an unsupported schema_version.")
    if not isinstance(worker_config.get("install_runtime_dependencies", False), bool):
        raise WorkerError("worker-config.json install_runtime_dependencies must be a boolean.")
    if manifest.get("worker_config_sha256") != _canonical_json_sha256(worker_config):
        raise WorkerError("worker-config.json SHA-256 does not match the submitted manifest.")
    references = manifest.get("kaggle_references")
    if not isinstance(references, dict) or not isinstance(references.get("job_dataset_source"), str):
        raise WorkerError("Manifest is missing the per-job Kaggle dataset reference.")
    if references.get("job_dataset_version") != 1:
        raise WorkerError("Manifest does not pin the expected first per-job dataset version.")
    dataset_sources = references.get("dataset_sources")
    if not isinstance(dataset_sources, list) or any(
        not isinstance(source, str) or not _DATASET_REFERENCE.fullmatch(source)
        for source in dataset_sources
    ):
        raise WorkerError("Manifest dataset_sources must contain Kaggle owner/dataset-slug references.")
    configured_model_datasets = worker_config.get("model_datasets", [])
    manifest_model_datasets = references.get("model_datasets", configured_model_datasets)
    if (
        not isinstance(configured_model_datasets, list)
        or manifest_model_datasets != configured_model_datasets
        or any(
            not isinstance(item, dict)
            or set(item) != {"source", "version"}
            or not isinstance(item.get("source"), str)
            or not _DATASET_REFERENCE.fullmatch(item["source"])
            or not isinstance(item.get("version"), int)
            or isinstance(item.get("version"), bool)
            or item["version"] < 1
            or item["source"] not in dataset_sources
            for item in configured_model_datasets
        )
        or len({item["source"] for item in configured_model_datasets if isinstance(item, dict) and isinstance(item.get("source"), str)})
        != len(configured_model_datasets)
    ):
        raise WorkerError("Model datasets must be valid, versioned, attached Kaggle datasets declared in worker-config.json.")
    allowed_models = worker_config.get("supported_model_types")
    if not isinstance(allowed_models, list) or not allowed_models or any(not isinstance(item, str) or not item.strip() for item in allowed_models):
        raise WorkerError("Set the exact staged model_type values in worker-config.json.")

    shots = manifest.get("shots")
    if not isinstance(shots, list) or not 1 <= len(shots) <= 8:
        raise WorkerError("Manifest must contain 1-8 shots.")
    seen: set[str] = set()
    expected_groups: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], list[str]] = {}
    for shot in shots:
        if not isinstance(shot, dict):
            raise WorkerError("Manifest shots must be objects.")
        shot_id = shot.get("shot_id")
        template = shot.get("template")
        model_type = shot.get("model_type")
        settings = shot.get("settings")
        if not isinstance(shot_id, str) or not shot_id or shot_id in seen:
            raise WorkerError("Manifest contains a missing or duplicate shot_id.")
        if not isinstance(template, str) or not template.startswith("gen_video/"):
            raise WorkerError(f"Shot {shot_id} is outside the supported gen_video template subset.")
        if not isinstance(model_type, str) or model_type not in allowed_models:
            raise WorkerError(f"Shot {shot_id} uses a model_type not allowlisted in worker-config.json.")
        if not isinstance(settings, dict) or settings.get("model_type") != model_type or not settings.get("prompt"):
            raise WorkerError(f"Shot {shot_id} must have effective video settings with a prompt and matching model_type.")
        if str(settings.get("repeat_generation", 1)) != "1":
            raise WorkerError(f"Shot {shot_id} must request exactly one generation.")
        unsupported = [key for key, value in settings.items()
                       if key in {"image_guide", "image_mask", "video_guide", "video_mask", "video_source",
                                  "audio_guide", "audio_guide2", "audio_guide3"} and _meaningful(value)]
        if unsupported:
            raise WorkerError(f"Shot {shot_id} uses unsupported media settings: {', '.join(unsupported)}.")
        seen.add(shot_id)
        grouped.setdefault((template, model_type), []).append(shot_id)
    for (template, model_type), shot_ids in grouped.items():
        expected_groups.append({"template": template, "model_type": model_type, "shot_ids": shot_ids})
    if manifest.get("groups") != expected_groups:
        raise WorkerError("Manifest groups do not match the listed shot template/model identities.")
    return manifest


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise WorkerError(f"Cannot read {path.name}: {error}") from error


def _resolve_assets(settings: dict[str, Any], bundle_root: Path) -> dict[str, Any]:
    resolved = dict(settings)
    for key in SUPPORTED_MEDIA_SETTINGS:
        if key not in resolved:
            continue
        original = resolved[key]
        values = original if isinstance(original, list) else [original]
        local_values = []
        for value in values:
            if not _meaningful(value):
                local_values.append(value)
                continue
            if not isinstance(value, str) or not value.startswith("wangp-assets/"):
                raise WorkerError(f"{key} must reference a staged wangp-assets/ file.")
            path = (bundle_root / value).resolve()
            assets_root = (bundle_root / "wangp-assets").resolve()
            if not path.is_relative_to(assets_root) or not path.is_file():
                raise WorkerError(f"Staged input for {key} is missing or escapes the worker bundle.")
            local_values.append(str(path))
        resolved[key] = local_values if isinstance(original, list) else local_values[0]
    return resolved


def _extract_assets(dataset_root: Path, destination: Path, expected_assets: set[str] | None = None) -> Path:
    archive_path = dataset_root / ASSET_ARCHIVE
    asset_root = destination / "wangp-assets"
    asset_root.mkdir(parents=True, exist_ok=True)
    if not archive_path.is_file():
        if not expected_assets:
            return destination
        dataset_root = dataset_root.resolve()
        for asset in expected_assets:
            relative = Path(*asset.split("/"))
            if (relative.is_absolute() or ".." in relative.parts or "\\" in asset
                    or not relative.parts or relative.parts[0] != "wangp-assets"):
                raise WorkerError(f"Staged input path is unsafe: {asset}")
            candidates = (dataset_root / relative, dataset_root / "wangp-assets" / relative)
            present = []
            for candidate in candidates:
                if candidate.is_symlink():
                    raise WorkerError(f"Staged input is a symbolic link: {asset}")
                resolved = candidate.resolve()
                if resolved.is_relative_to(dataset_root) and resolved.is_file():
                    present.append(resolved)
            if len(present) != 1:
                raise WorkerError(f"Expected one Kaggle-mounted copy of staged input {asset}; found {len(present)}.")
            target = (destination / relative).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise WorkerError(f"Staged input path escapes its extraction directory: {asset}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(present[0], target)
        return destination
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                relative = Path(*member.filename.split("/"))
                if (relative.is_absolute() or ".." in relative.parts or "\\" in member.filename
                        or not relative.parts or relative.parts[0] != "wangp-assets"
                        or stat.S_ISLNK(member.external_attr >> 16)):
                    raise WorkerError(f"Asset archive contains an unsafe path: {member.filename}")
                target = (destination / relative).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise WorkerError(f"Asset archive path escapes its extraction directory: {member.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    except (OSError, zipfile.BadZipFile) as error:
        raise WorkerError(f"Cannot extract staged image assets: {error}") from error
    return destination


def _safe_error(error: BaseException) -> str:
    message = str(error) or error.__class__.__name__
    message = re.sub(r"(?i)\b(token|password|secret|credential|api[_ -]?key|authorization)\b"
                     r"(\s*[=:]\s*|\s+)[^\s,;]+", r"\1=[redacted]", message)
    return f"{error.__class__.__name__}: {message[:360]}"


def _install_runtime_dependencies() -> None:
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--quiet",
                *RUNTIME_REQUIREMENTS,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise WorkerError(f"Unable to install the pinned WanGP runtime dependencies: {type(error).__name__}.") from error
    if result.returncode:
        raise WorkerError(
            f"Pinned WanGP runtime dependency installation failed with exit code {result.returncode}; "
            "inspect the Kaggle kernel log."
        )


def _is_wangp_root(path: Path) -> bool:
    return (path / "wgp.py").is_file() and (path / "shared" / "api.py").is_file()


def _mounted_dataset_roots(input_root: str | Path) -> list[Path]:
    input_root = Path(input_root)
    if not input_root.is_dir():
        return []
    roots = []
    for child in sorted(input_root.iterdir()):
        if child.is_symlink() or not child.is_dir():
            continue
        if child.name == "datasets":
            for owner in sorted(child.iterdir()):
                if owner.is_symlink() or not owner.is_dir():
                    continue
                roots.extend(
                    dataset.resolve()
                    for dataset in sorted(owner.iterdir())
                    if not dataset.is_symlink() and dataset.is_dir()
                )
        else:
            roots.append(child.resolve())
    return roots


def _extract_wangp_source_archive(dataset_root: Path, destination: Path) -> Path:
    archive_path = dataset_root / SOURCE_ARCHIVE
    if archive_path.is_symlink() or not archive_path.is_file():
        raise WorkerError(f"Source dataset is missing {SOURCE_ARCHIVE}.")
    destination.mkdir(parents=True, exist_ok=False)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            if len(members) > MAX_SOURCE_ARCHIVE_FILES or sum(member.file_size for member in members) > MAX_SOURCE_ARCHIVE_BYTES:
                raise WorkerError("WanGP source archive exceeds the safe extraction limit.")
            for member in members:
                relative = Path(*member.filename.split("/"))
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or "\\" in member.filename
                    or not relative.parts
                    or stat.S_ISLNK(member.external_attr >> 16)
                ):
                    raise WorkerError(f"WanGP source archive contains an unsafe path: {member.filename}")
                target = (destination / relative).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise WorkerError(f"WanGP source archive path escapes its extraction directory: {member.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        raise WorkerError(f"Cannot safely extract {SOURCE_ARCHIVE}: {error}") from error
    if not _is_wangp_root(destination):
        raise WorkerError(f"{SOURCE_ARCHIVE} must contain wgp.py and shared/api.py at its root.")
    return destination


def _find_wangp_root(
    bundle_root: Path,
    configured: str = "",
    *,
    input_root: str | Path = "/kaggle/input",
    extraction_root: Path | None = None,
) -> Path:
    candidates: set[Path] = set()
    explicit = os.environ.get("WANGP_ROOT") or configured
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if not _is_wangp_root(root):
            raise WorkerError(f"WANGP_ROOT does not contain wgp.py and shared/api.py: {root}")
        return root
    search_roots = [bundle_root, Path(input_root), *_mounted_dataset_roots(input_root)]
    if bundle_root.is_dir():
        search_roots.extend(child for child in bundle_root.iterdir() if child.is_dir())
    for root in search_roots:
        if _is_wangp_root(root):
            candidates.add(root.resolve())
        archive_path = root / SOURCE_ARCHIVE
        if archive_path.is_file() and not archive_path.is_symlink():
            if extraction_root is None:
                raise WorkerError(f"{SOURCE_ARCHIVE} requires a temporary extraction directory.")
            extracted = _extract_wangp_source_archive(
                root,
                extraction_root / f"source-{len(candidates)}",
            )
            candidates.add(extracted.resolve())
    if len(candidates) != 1:
        raise WorkerError(
            f"Attach one WanGP source dataset containing {SOURCE_ARCHIVE} "
            "with wgp.py and shared/api.py at the archive root, or set worker-config.json's wangp_root."
        )
    return next(iter(candidates))


def _resolve_model_dataset_roots(
    model_datasets: list[dict[str, Any]],
    *,
    input_root: str | Path = "/kaggle/input",
) -> list[Path]:
    if not model_datasets:
        return []
    input_root = Path(input_root).resolve()
    roots = []
    for model_dataset in model_datasets:
        reference = model_dataset["source"]
        if not isinstance(reference, str) or not _DATASET_REFERENCE.fullmatch(reference):
            raise WorkerError("Model dataset reference must use Kaggle's owner/dataset-slug form.")
        owner, slug = reference.split("/", 1)
        candidates = [
            input_root / "datasets" / owner / slug,
            input_root / slug,
        ]
        mounted = [candidate for candidate in candidates if not candidate.is_symlink() and candidate.is_dir()]
        if not mounted:
            raise WorkerError(f"Configured model dataset {reference!r} is not mounted under Kaggle input.")
        if len(mounted) != 1:
            raise WorkerError(f"Configured model dataset {reference!r} has an ambiguous Kaggle input mount.")
        resolved = mounted[0].resolve()
        if not resolved.is_relative_to(input_root):
            raise WorkerError(f"Configured model dataset {reference!r} resolves outside Kaggle input.")
        roots.append(resolved)
    return roots


def _configure_checkpoint_paths(source_root: Path, model_roots: list[Path]) -> None:
    if not model_roots:
        return
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    from shared.utils import files_locator

    writable_cache = source_root / "ckpts"
    writable_cache.mkdir(parents=True, exist_ok=True)
    files_locator.set_checkpoints_paths([
        str(writable_cache),
        *(str(path) for path in model_roots),
        str(source_root),
    ])


def _copy_wangp_source(source: Path, destination: Path) -> None:
    ignored_names = {".git", ".copilot", ".venv", "venv", "__pycache__", "ffmpeg_bins",
                     "weights", "checkpoints", "pretrained_models", "hf_cache"}
    weight_suffixes = {".bin", ".ckpt", ".gguf", ".onnx", ".pt", ".pth", ".safetensors"}

    def ignore(_directory: str, names: list[str]) -> set[str]:
        return {
            name for name in names
            if name in ignored_names or name == "wgp_config.json" or name == ".env"
            or name.startswith(".env.") or Path(name).suffix.lower() in weight_suffixes
            or SOURCE_SECRET_FILE.search(name)
        }

    for path in source.rglob("*"):
        if path.is_symlink():
            raise WorkerError(f"WanGP source dataset contains a symbolic link: {path.name}")
    shutil.copytree(source, destination, ignore=ignore)


def _wan_session(root: Path, output_dir: Path):
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    try:
        from shared.api import WanGPSession
    except ImportError as error:
        raise WorkerError(f"Cannot import WanGP's headless API from {root}: {error}") from error
    return WanGPSession(root=root, config_path=output_dir / "wgp_config.json",
                        output_dir=output_dir, console_output=False)


def run_manifest(
    manifest_path: str | Path,
    *,
    output_dir: str | Path,
    source_root: str | Path | None = None,
    session_factory: Callable[..., Any] | None = None,
    input_root: str | Path | None = None,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    bundle_root = manifest_path.parent
    output_dir = Path(output_dir).resolve()
    manifest = _load_json(manifest_path)
    worker_config = _load_json(bundle_root / "worker-config.json")
    validate_manifest(manifest, worker_config)
    kaggle_input_root = input_root or os.environ.get("KAGGLE_INPUT", "/kaggle/input")
    if manifest["worker_source_sha256"] != _worker_source_sha256(Path(__file__).resolve()):
        raise WorkerError("Worker source SHA-256 does not match the submitted manifest.")
    shots = manifest["shots"]
    by_id = {shot["shot_id"]: shot for shot in shots}
    shot_results: dict[str, dict[str, Any]] = {
        shot["shot_id"]: {"shot_id": shot["shot_id"], "status": "error", "error": "Worker did not process this shot."}
        for shot in shots
    }

    def write_status(state: str, error: str | None = None) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "request_id": manifest["request_id"],
            "manifest_sha256": manifest["manifest_sha256"],
            "worker_source_sha256": manifest["worker_source_sha256"],
            "status": state,
            "shots": [dict(shot_results[shot["shot_id"]]) for shot in shots],
        }
        if error:
            payload["error"] = error
        _atomic_json(output_dir / STATUS_FILE, payload)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_status("running")
    session = None
    source_temp = None
    assets_temp = None
    startup_error = None
    try:
        model_roots = _resolve_model_dataset_roots(
            manifest["kaggle_references"].get("model_datasets", []),
            input_root=kaggle_input_root,
        )
        assets_temp = tempfile.TemporaryDirectory(prefix="wangp-showrunner-assets-")
        expected_assets = {
            value
            for shot in shots
            for key in SUPPORTED_MEDIA_SETTINGS
            for value in (shot.get("settings", {}).get(key) if isinstance(shot.get("settings", {}).get(key), list)
                          else [shot.get("settings", {}).get(key)])
            if isinstance(value, str) and value.startswith("wangp-assets/")
        }
        asset_root = _extract_assets(bundle_root, Path(assets_temp.name), expected_assets)
        source_temp = tempfile.TemporaryDirectory(prefix="wangp-showrunner-")
        root = Path(source_root).resolve() if source_root else _find_wangp_root(
            bundle_root,
            worker_config.get("wangp_root", ""),
            input_root=kaggle_input_root,
            extraction_root=Path(source_temp.name) / "extracted",
        )
        if not _is_wangp_root(root):
            raise WorkerError(f"WanGP source root is incomplete: {root}")
        if session_factory is None:
            writable_root = Path(source_temp.name) / "wangp"
            _copy_wangp_source(root, writable_root)
            root = writable_root
        if worker_config.get("install_runtime_dependencies", False):
            _install_runtime_dependencies()
        factory = session_factory or _wan_session
        session = factory(root=root, output_dir=output_dir)
        session.ensure_ready()
        _configure_checkpoint_paths(root, model_roots)
        for group in manifest["groups"]:
            for shot_id in group["shot_ids"]:
                shot = by_id[shot_id]
                try:
                    metadata = session.get_model_metadata(shot["model_type"])
                    if metadata is None:
                        raise WorkerError(f"WanGP does not recognize model_type {shot['model_type']}.")
                    outputs = metadata.get("main_output") or metadata.get("outputs") or []
                    if "video" not in outputs:
                        raise WorkerError(f"Model {shot['model_type']} is not declared as a video-output model by WanGP.")
                    settings = _resolve_assets(shot["settings"], asset_root)
                    result = session.run_task(settings)
                    if not result.success:
                        details = "; ".join(str(item) for item in (result.errors or []))
                        raise WorkerError(details or "WanGP headless generation did not complete successfully.")
                    videos = [Path(path).resolve() for path in result.generated_files
                              if Path(path).suffix.lower() in VIDEO_EXTENSIONS and Path(path).is_file()]
                    if len(videos) != 1:
                        raise WorkerError(f"WanGP returned {len(videos)} video files; exactly one is required per shot.")
                    suffix = videos[0].suffix.lower()
                    name = f"wangp-shot-{len(shot_results):04d}-{hashlib.sha256(shot_id.encode()).hexdigest()[:10]}{suffix}"
                    destination = output_dir / "videos" / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(videos[0], destination)
                    shot_results[shot_id] = {"shot_id": shot_id, "status": "done",
                                             "outputs": [destination.relative_to(output_dir).as_posix()]}
                except Exception as error:
                    shot_results[shot_id] = {"shot_id": shot_id, "status": "error", "error": _safe_error(error)}
                write_status("running")
    except Exception as error:
        startup_error = _safe_error(error)
        for shot in shots:
            current = shot_results[shot["shot_id"]]
            if current.get("error") == "Worker did not process this shot.":
                shot_results[shot["shot_id"]] = {"shot_id": shot["shot_id"], "status": "error", "error": startup_error}
    finally:
        if session is not None:
            try:
                session.close()
            except Exception as error:
                startup_error = startup_error or _safe_error(error)
        if source_temp is not None:
            source_temp.cleanup()
        if assets_temp is not None:
            assets_temp.cleanup()

    payload = {
        "schema_version": SCHEMA_VERSION,
        "request_id": manifest["request_id"],
        "manifest_sha256": manifest["manifest_sha256"],
        "worker_source_sha256": manifest["worker_source_sha256"],
        "shots": [shot_results[shot["shot_id"]] for shot in shots],
    }
    _atomic_json(output_dir / RESULTS_FILE, payload)
    write_status("complete", startup_error)
    return payload


def _find_manifest(input_root: str | Path = "/kaggle/input") -> Path | None:
    candidates = {Path(__file__).resolve().parent / MANIFEST_FILE, Path.cwd().resolve() / MANIFEST_FILE}
    candidates.update(
        (dataset / MANIFEST_FILE).resolve()
        for dataset in _mounted_dataset_roots(input_root)
        if (dataset / MANIFEST_FILE).is_file() and not (dataset / MANIFEST_FILE).is_symlink()
    )
    found = {path for path in candidates if path.is_file()}
    if not found:
        return None
    if len(found) != 1:
        raise WorkerError(f"Expected at most one {MANIFEST_FILE}; found {len(found)}.")
    return next(iter(found))


def main() -> None:
    working = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")).resolve()
    manifest_path = _find_manifest()
    if manifest_path is None:
        _atomic_json(working / STATUS_FILE, {
            "schema_version": SCHEMA_VERSION,
            "status": "ready",
            "message": f"No {MANIFEST_FILE} was attached; this is a template publication run.",
        })
        return
    run_manifest(manifest_path, output_dir=working)


if __name__ == "__main__":
    main()
