# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Checkpointed Kaggle CLI handoff for Showrunner shot batches."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = 1
RESULTS_FILE = "wangp-kaggle-results.json"
MANIFEST_FILE = "wangp-kaggle-manifest.json"
ASSET_ARCHIVE = "wangp-assets.zip"
DATASET_METADATA_FILE = "dataset-metadata.json"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm"}
_REQUEST_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{7,63}$")
_SECRET_FILE = re.compile(r"(?:^|[._-])(?:kaggle\.json|credentials?|secrets?|tokens?|api[_-]?keys?|passwords?)(?:$|[._-])|^\.env(?:$|\.)", re.I)
WORKER_CONFIG_FILE = "worker-config.json"
_SUPPORTED_MEDIA_SETTINGS = {"image_refs", "image_start", "image_end"}


def initialize_worker_template(destination: str | Path) -> Path:
    """Install the bundled versioned Kaggle worker without overwriting user edits."""
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        return destination
    source = Path(__file__).with_name("kaggle_worker")
    if not source.is_dir():
        raise KaggleError("The bundled Kaggle worker template is missing from this WanGP installation.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return destination


class KaggleError(RuntimeError):
    """A Kaggle CLI, manifest, or artifact contract error."""


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise KaggleError(f"Cannot read Kaggle job file {path.name}: {error}") from error


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _worker_digest(root: Path, code_file: str) -> str:
    """Hash the one file the Kaggle CLI actually submits as script_body."""
    path = (root / code_file).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise KaggleError(f"Worker code_file does not exist inside the template: {code_file}")
    return _hash_file(path)


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _job_dataset_ref(owner: str, kernel_id: str, production: Path, request_id: str, content_hash: str) -> str:
    identity = f"{kernel_id}\n{production.resolve()}\n{request_id}\n{content_hash}"
    suffix = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    return f"{owner}/wangp-showrunner-{suffix}"


def _archive_assets(dataset_dir: Path) -> None:
    asset_root = dataset_dir / "wangp-assets"
    archive_path = dataset_dir / ASSET_ARCHIVE
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        if asset_root.is_dir():
            for path in sorted(item for item in asset_root.rglob("*") if item.is_file()):
                archive.write(path, path.relative_to(dataset_dir).as_posix())


def _redact(text: str) -> str:
    return re.sub(
        r"(?i)\b(token|password|secret|credential|api[_ -]?key|authorization)\b"
        r"(\s*[=:]\s*|\s+)[^\s,;]+",
        r"\1=\2[redacted]",
        text,
    )[:800]


class KaggleCLI:
    """Small subprocess boundary, intentionally inheriting Kaggle CLI's local auth without reading it."""

    def __init__(self, runner: Callable = subprocess.run, which: Callable = shutil.which):
        self.runner, self.which = runner, which

    def ensure_available(self) -> None:
        if not self.which("kaggle"):
            raise KaggleError("Kaggle CLI is not installed or is not on PATH.")

    def run(self, *arguments: str, cwd: Path | None = None) -> str:
        executable = self.which("kaggle")
        if not executable:
            raise KaggleError("Kaggle CLI is not installed or is not on PATH.")
        command = " ".join(arguments[:2])
        try:
            result = self.runner([executable, *arguments], cwd=cwd, stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, timeout=120, check=False)
        except FileNotFoundError as error:
            raise KaggleError("Kaggle CLI is not installed or is not on PATH.") from error
        except subprocess.TimeoutExpired as error:
            raise KaggleError(f"Kaggle CLI timed out during `{command}`; check the existing job before retrying.") from error
        if result.returncode:
            details = _redact((result.stderr or result.stdout or "").strip())
            raise KaggleError(f"Kaggle CLI `{command}` failed with exit code {result.returncode}."
                              + (f" {details}" if details else " Check Kaggle CLI authentication and the kernel metadata."))
        return result.stdout or ""


def _metadata(kernel_dir: Path) -> dict[str, Any]:
    path = kernel_dir / "kernel-metadata.json"
    if not path.is_file():
        raise KaggleError(f"Worker directory must contain kernel-metadata.json: {kernel_dir}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise KaggleError(f"Worker kernel-metadata.json is invalid: {error}") from error
    if not isinstance(data, dict):
        raise KaggleError("Worker kernel-metadata.json must contain a JSON object.")
    for key in ("id", "title", "code_file", "language", "kernel_type"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise KaggleError(f"Worker kernel-metadata.json needs a non-empty {key}.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9._-]+", data["id"]):
        raise KaggleError("Worker kernel-metadata.json id must use the owner/kernel-slug form.")
    code = (kernel_dir / data["code_file"]).resolve()
    if not code.is_relative_to(kernel_dir.resolve()) or not code.is_file():
        raise KaggleError(f"Worker code_file does not exist: {data['code_file']}")
    return data


def _reference_snapshot(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = ("dataset_sources", "model_sources", "kernel_sources", "kernel_data_sources",
            "kernel_version", "kernel_version_number", "machine_shape", "enable_gpu", "enable_internet")
    return {key: metadata[key] for key in keys if key in metadata}


def _metadata_flag(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() == "true"


def _remote_kernel_version(text: str) -> int | None:
    match = re.search(r'"(?:versionNumber|version_number)"\s*:\s*(\d+)', text)
    if match is None:
        match = re.search(r"\bkernel\s+version\s*[:#]\s*(\d+)\b", text, re.I)
    return int(match[1]) if match else None


def _stage_assets(settings: dict[str, Any], source_root: Path, media_keys: set[str]) -> dict[str, Any]:
    """Copy only declared media settings into the bundle, replacing local paths with stable relative asset paths."""
    result = dict(settings)
    for key in media_keys & result.keys():
        values = result[key] if isinstance(result[key], list) else [result[key]]
        staged = []
        for value in values:
            if not isinstance(value, str) or not value:
                staged.append(value)
                continue
            source = Path(value).expanduser().resolve()
            if not source.is_file():
                raise KaggleError(f"Shot media input is missing or is not a file ({key}): {value}")
            suffix = source.suffix.lower()
            relative = f"wangp-assets/{_hash_file(source)}{suffix}"
            destination = source_root / relative
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            staged.append(relative)
        result[key] = staged if isinstance(result[key], list) else staged[0]
    return result


def keep_approved_take_selected(shot: dict[str, Any]) -> bool:
    """Whether an imported result must sit beside, rather than replace, the user's approved take."""
    takes = shot.get("takes") or []
    chosen = next((take for take in takes if take.get("id") == shot.get("chosen_take")), None) or (takes[-1] if takes else None)
    verdict = (chosen or {}).get("verdict") or {}
    return verdict.get("by") == "user" and verdict.get("ok") is True


def kaggle_render_dispatch(backend: str, shot_ids: list[str], resume: Callable[[], dict[str, Any] | None],
                           submit: Callable[[], dict[str, Any]]) -> dict[str, Any] | None:
    """Choose local or asynchronous Kaggle rendering, resuming an overlapping job before submitting."""
    if backend == "local":
        return None
    if backend != "kaggle":
        raise KaggleError(f"Unknown Showrunner render backend {backend!r}; choose 'local' or 'kaggle'.")
    if not shot_ids or len(shot_ids) > 8:
        raise KaggleError("Kaggle mode accepts one batch of 1-8 shots; split larger shoots and poll each batch before submitting the next.")
    existing = resume()
    if existing is not None:
        return {"job": existing, "resumed": True}
    return {"job": submit(), "resumed": False}


class KaggleJobs:
    """One active push per production/kernel, with durable local identity and output reconciliation."""

    def __init__(self, production_folder: Path, *, cli: KaggleCLI | None = None, lock_root: Path | None = None):
        self.root = Path(production_folder) / "kaggle"
        self.cli = cli or KaggleCLI()
        self.lock_root = Path(lock_root) if lock_root else self.root / ".kernel-locks"

    def _job_folder(self, request_id: str) -> Path:
        if not _REQUEST_ID.fullmatch(str(request_id)):
            raise KaggleError("request_id must be 8-64 letters, numbers, underscores or hyphens.")
        return self.root / request_id

    def _state_path(self, request_id: str) -> Path:
        return self._job_folder(request_id) / "state.json"

    def _lock_path(self, kernel_id: str) -> Path:
        return self.lock_root / f"{hashlib.sha256(kernel_id.encode('utf-8')).hexdigest()}.json"

    def _write_lock(self, state: dict[str, Any]) -> None:
        path = self._lock_path(state["kernel_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"request_id": state["request_id"], "production_folder": str(self.root.parent.resolve()),
                   "kernel_id": state["kernel_id"], "status": state["status"]}
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as error:
            current = _read_json(path)
            raise KaggleError(f"Kaggle kernel {state['kernel_id']!r} is reserved by job {current.get('request_id')!r} "
                              f"({current.get('status')}); poll and reconcile that job first.") from error
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _update_lock(self, state: dict[str, Any]) -> None:
        path = self._lock_path(state["kernel_id"])
        if not path.is_file():
            return
        current = _read_json(path)
        if current.get("request_id") == state["request_id"]:
            _write_json(path, {"request_id": state["request_id"], "production_folder": str(self.root.parent.resolve()),
                               "kernel_id": state["kernel_id"], "status": state["status"]})

    def _release_lock(self, state: dict[str, Any]) -> None:
        path = self._lock_path(state["kernel_id"])
        if path.is_file() and _read_json(path).get("request_id") == state["request_id"]:
            path.unlink()

    def state(self, request_id: str) -> dict[str, Any]:
        path = self._state_path(request_id)
        if not path.is_file():
            raise KaggleError(f"No Kaggle job {request_id!r} exists in this production.")
        return _read_json(path)

    def submit(self, kernel_dir: str | Path, request_id: str, shots: list[dict[str, Any]], media_keys: set[str]) -> dict[str, Any]:
        """Stage a preflighted batch, persist its identity before network I/O, then push once."""
        existing_path = self._state_path(request_id)
        if existing_path.is_file():
            existing = _read_json(existing_path)
            raise KaggleError(f"request_id {request_id!r} already exists with status {existing.get('status')}; inspect that job instead of submitting it again.")
        if not shots:
            raise KaggleError("A Kaggle batch must contain at least one shot.")
        if len(shots) > 8:
            raise KaggleError("A Kaggle batch is limited to 8 shots by this local adapter.")
        metadata_dir = Path(kernel_dir).expanduser().resolve()
        metadata = _metadata(metadata_dir)
        kernel_slug = metadata["id"].split("/", 1)[1]
        title = metadata["title"].strip().casefold()
        title_slug = re.sub(r"[^a-z0-9]+", "-", title).strip("-")
        if title != kernel_slug.casefold() and title_slug != kernel_slug.casefold():
            raise KaggleError("Kaggle kernel title must match the kernel id slug so status and output polling target the submitted kernel.")
        if not _metadata_flag(metadata.get("is_private"), default=True):
            raise KaggleError("Kaggle Showrunner workers must remain private; set is_private to true.")
        if "your-kaggle-username" in metadata["id"].casefold():
            raise KaggleError("Set the Kaggle username in kernel-metadata.json before submitting the bundled worker.")

        def contains_secret_key(value):
            if isinstance(value, dict):
                return any(re.search(r"(?i)(?:secret|token|password|credential|api[_-]?key)", str(key)) or contains_secret_key(item)
                           for key, item in value.items())
            if isinstance(value, list):
                return any(contains_secret_key(item) for item in value)
            return False

        worker_config_path = metadata_dir / WORKER_CONFIG_FILE
        if not worker_config_path.is_file():
            raise KaggleError(f"Worker directory must contain {WORKER_CONFIG_FILE} for the manifest contract.")
        worker_config = _read_json(worker_config_path)
        if not isinstance(worker_config, dict) or worker_config.get("schema_version") != SCHEMA_VERSION:
            raise KaggleError(f"{WORKER_CONFIG_FILE} has an unsupported schema_version.")
        install_runtime_dependencies = worker_config.get("install_runtime_dependencies", False)
        if not isinstance(install_runtime_dependencies, bool):
            raise KaggleError(f"{WORKER_CONFIG_FILE} install_runtime_dependencies must be a boolean.")
        if install_runtime_dependencies and not _metadata_flag(metadata.get("enable_internet")):
            raise KaggleError("Enable Kaggle kernel internet when worker-config.json requests runtime dependency installation.")
        allowed_models = worker_config.get("supported_model_types")
        if not isinstance(allowed_models, list) or not allowed_models or any(not isinstance(item, str) or not item.strip() for item in allowed_models):
            raise KaggleError(f"Add the exact validated model_type values to {WORKER_CONFIG_FILE} before submitting.")
        unsupported_models = sorted({str(shot.get("model_type") or "") for shot in shots} - set(allowed_models))
        if unsupported_models:
            raise KaggleError(f"Worker is not configured for model_type(s): {', '.join(unsupported_models)}.")
        if any((shot.get("settings") or {}).get("model_type") != shot.get("model_type") for shot in shots):
            raise KaggleError("Each shot's effective settings must use the same model_type as its manifest entry.")
        if any(str((shot.get("settings") or {}).get("repeat_generation", 1)) != "1" for shot in shots):
            raise KaggleError("The bundled worker supports exactly one generation per shot.")
        unsupported_media = set()
        for shot in shots:
            settings = shot.get("settings") or {}
            for key in media_keys - _SUPPORTED_MEDIA_SETTINGS:
                value = settings.get(key)
                if value not in (None, "", []):
                    unsupported_media.add(key)
        if unsupported_media:
            raise KaggleError(f"Bundled worker supports only image_refs, image_start and image_end media inputs; unsupported: {', '.join(sorted(unsupported_media))}.")
        if contains_secret_key(metadata) or contains_secret_key(worker_config):
            raise KaggleError("Worker metadata/config contains a credential-like field; use Kaggle's local credential store instead.")
        for path in metadata_dir.rglob("*"):
            if path.is_symlink():
                raise KaggleError(f"Worker directory contains a symbolic link ({path.name}); replace it with a regular file before staging.")
            if path.is_file() and _SECRET_FILE.search(path.name):
                raise KaggleError(f"Worker directory contains a credential-like file ({path.name}); remove it before staging.")
        reference_snapshot = _reference_snapshot(metadata)
        static_dataset_sources = metadata.get("dataset_sources", [])
        if not isinstance(static_dataset_sources, list) or any(not isinstance(source, str) or not source.strip() for source in static_dataset_sources):
            raise KaggleError("kernel-metadata.json dataset_sources must be an array of owner/dataset-slug references.")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9._-]+", source) for source in static_dataset_sources):
            raise KaggleError("Use the documented owner/dataset-slug form for dataset_sources; version suffixes are not supported.")
        model_datasets = worker_config.get("model_datasets", [])
        if not isinstance(model_datasets, list) or any(
            not isinstance(item, dict)
            or set(item) != {"source", "version"}
            or not isinstance(item.get("source"), str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9._-]+", item["source"])
            or not isinstance(item.get("version"), int)
            or isinstance(item.get("version"), bool)
            or item["version"] < 1
            for item in model_datasets
        ):
            raise KaggleError("worker-config.json model_datasets must contain source/version objects with Kaggle dataset references.")
        model_dataset_sources = [item["source"] for item in model_datasets]
        if len(set(model_dataset_sources)) != len(model_dataset_sources):
            raise KaggleError("worker-config.json model_datasets must not contain duplicate sources.")
        unattached_model_sources = sorted(set(model_dataset_sources) - set(static_dataset_sources))
        if unattached_model_sources:
            raise KaggleError(
                "Attach every worker-config.json model_datasets source in kernel-metadata.json dataset_sources: "
                + ", ".join(unattached_model_sources)
                + "."
            )
        model_sources = metadata.get("model_sources", [])
        if not isinstance(model_sources, list) or any(not isinstance(source, str) or not source.strip() for source in model_sources):
            raise KaggleError("kernel-metadata.json model_sources must be an array of references.")
        self.cli.ensure_available()
        for model_dataset in model_datasets:
            status, version = self._dataset_status(model_dataset["source"])
            if status != "ready" or version != model_dataset["version"]:
                raise KaggleError(
                    f"Model dataset {model_dataset['source']!r} must be ready at version "
                    f"{model_dataset['version']}; Kaggle reports {status!r} at version {version!r}."
                )
        active = []
        if self.root.is_dir():
            for state_file in self.root.glob("*/state.json"):
                item = _read_json(state_file)
                if item.get("status") not in {"reconciled", "failed", "cancelled"}:
                    active.append(item.get("request_id"))
        if active:
            raise KaggleError(f"Kaggle worker is already assigned to job {active[0]!r}; inspect or reconcile it before submitting another batch.")

        folder = self._job_folder(request_id)
        bundle = folder / "kernel"
        dataset_dir = folder / "dataset"
        worker_digest = _worker_digest(metadata_dir, metadata["code_file"])
        shutil.copytree(metadata_dir, bundle, ignore=shutil.ignore_patterns(".git", "__pycache__", ".ipynb_checkpoints", "*.pyc"))
        worker_config_hash = _canonical_json_sha256(worker_config)

        manifest_shots, groups = [], {}
        for shot in shots:
            entry = {key: shot[key] for key in ("shot_id", "template", "model_type", "settings")}
            entry.update({key: shot[key] for key in ("title", "section", "intent", "camera", "duration_s", "cast", "cast_references", "dialogue") if key in shot})
            entry["settings"] = _stage_assets(entry["settings"], dataset_dir, media_keys)
            manifest_shots.append(entry)
            groups.setdefault((entry["template"], entry["model_type"]), []).append(entry["shot_id"])
        content_identity = _canonical_json_sha256({
            "request_id": request_id,
            "worker_source_sha256": worker_digest,
            "worker_config_sha256": worker_config_hash,
            "references": reference_snapshot,
            "shots": manifest_shots,
        })
        owner = metadata["id"].split("/", 1)[0]
        dataset_ref = _job_dataset_ref(owner, metadata["id"], self.root.parent, request_id, content_identity)
        dataset_sources = list(dict.fromkeys([*static_dataset_sources, dataset_ref]))
        references = {
            **reference_snapshot,
            "dataset_sources": dataset_sources,
            "model_datasets": model_datasets,
            "job_dataset_source": dataset_ref,
            "job_dataset_version": 1,
        }
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "request_id": request_id,
            "created_at": time.time(),
            "kernel_id": metadata["id"],
            "worker_source_sha256": worker_digest,
            "worker_config_sha256": worker_config_hash,
            "kaggle_references": references,
            "groups": [{"template": template, "model_type": model_type, "shot_ids": ids}
                       for (template, model_type), ids in groups.items()],
            "shots": manifest_shots,
        }
        manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        manifest["manifest_sha256"] = manifest_sha256
        _write_json(dataset_dir / MANIFEST_FILE, manifest)
        _write_json(dataset_dir / WORKER_CONFIG_FILE, worker_config)
        _archive_assets(dataset_dir)
        _write_json(dataset_dir / DATASET_METADATA_FILE, {
            "title": f"WanGP Showrunner {content_identity[:10]}",
            "id": dataset_ref,
            "licenses": [{"name": "other"}],
            "description": "Private per-job WanGP Showrunner inputs. Uploaded media remains the uploader's responsibility.",
        })
        bundle_metadata = dict(metadata)
        bundle_metadata["dataset_sources"] = dataset_sources
        _write_json(bundle / "kernel-metadata.json", bundle_metadata)
        state = {
            "schema_version": SCHEMA_VERSION,
            "request_id": request_id,
            "kernel_id": metadata["id"],
            "manifest_sha256": manifest_sha256,
            "worker_source_sha256": worker_digest,
            "worker_config_sha256": worker_config_hash,
            "kaggle_references": references,
            "dataset_package": str(dataset_dir),
            "expected_dataset_version": 1,
            "dataset_version": None,
            "status": "dataset_submitting",
            "created_at": time.time(),
            "shot_settings": {shot["shot_id"]: {**shot["settings"], "template": shot["template"]} for shot in shots},
            "shot_status_before": {shot["shot_id"]: shot.get("status_before", "planned") for shot in shots},
            "shot_revision": {shot["shot_id"]: shot.get("revision_before", 0) for shot in shots},
            "shot_ids": [shot["shot_id"] for shot in shots],
            "reconciled": [],
        }
        self._write_lock(state)
        _write_json(self._state_path(request_id), state)
        try:
            self.cli.run("datasets", "create", "-p", str(dataset_dir), "--quiet", "--dir-mode", "skip", cwd=dataset_dir)
        except KaggleError as error:
            state["status"] = "unknown_dataset_create"
            _write_json(self._state_path(request_id), state)
            self._update_lock(state)
            return self._job_summary(state) | {"error": str(error)}
        state["status"] = "dataset_pending"
        state["dataset_created_at"] = time.time()
        _write_json(self._state_path(request_id), state)
        self._update_lock(state)
        return self._advance_dataset(state)

    def _dataset_status(self, reference: str) -> tuple[str, int | None]:
        output = self.cli.run("datasets", "status", "--format", "json", reference)
        try:
            payload = json.loads(output)
        except json.JSONDecodeError as error:
            raise KaggleError(f"Kaggle dataset status for {reference} was not valid JSON.") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("status"), str):
            raise KaggleError(f"Kaggle dataset status for {reference} omitted its status.")
        version = payload.get("current_version_number")
        if version is not None:
            try:
                version = int(version)
            except (TypeError, ValueError) as error:
                raise KaggleError(f"Kaggle dataset status for {reference} returned an invalid version number.") from error
        return payload["status"].casefold(), version

    def _push_kernel(self, state: dict[str, Any]) -> dict[str, Any]:
        bundle = self._job_folder(state["request_id"]) / "kernel"
        state["status"] = "kernel_submitting"
        _write_json(self._state_path(state["request_id"]), state)
        self._update_lock(state)
        try:
            arguments = ["kernels", "push"]
            bundle_metadata = _metadata(bundle)
            machine_shape = str(bundle_metadata.get("machine_shape") or "").strip()
            if machine_shape:
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", machine_shape):
                    raise KaggleError("kernel-metadata.json machine_shape must be a Kaggle accelerator identifier.")
                if not _metadata_flag(bundle_metadata.get("enable_gpu")):
                    raise KaggleError("kernel-metadata.json machine_shape requires enable_gpu=true.")
                arguments.extend(["--accelerator", machine_shape])
            arguments.extend(["-p", str(bundle)])
            push_output = self.cli.run(*arguments, cwd=bundle)
        except KaggleError as error:
            state["status"] = "unknown_after_push"
            state["kernel_submit_error"] = str(error)
            _write_json(self._state_path(state["request_id"]), state)
            self._update_lock(state)
            return self._job_summary(state) | {"error": str(error)}
        state["status"] = "submitted"
        state["submitted_at"] = time.time()
        state.pop("kernel_submit_error", None)
        state.pop("kernel_status_error", None)
        state["kernel_version"] = _remote_kernel_version(push_output)
        _write_json(self._state_path(state["request_id"]), state)
        self._update_lock(state)
        return self._job_summary(state)

    @staticmethod
    def _job_summary(state: dict[str, Any]) -> dict[str, Any]:
        keys = ("request_id", "kernel_id", "kernel_version", "dataset_version", "manifest_sha256", "status", "shot_ids", "kaggle_references")
        return {key: state[key] for key in keys if key in state}

    def _advance_dataset(self, state: dict[str, Any]) -> dict[str, Any]:
        reference = state["kaggle_references"]["job_dataset_source"]
        try:
            remote_status, version = self._dataset_status(reference)
        except KaggleError as error:
            if state["status"] in {"dataset_submitting", "unknown_dataset_create"} and re.search(r"\b404\b|not found", str(error), re.I):
                state["status"] = "unknown_dataset_create"
                state["dataset_error"] = f"Per-job Kaggle dataset is not visible yet; keep polling this same job before retrying: {error}"
                _write_json(self._state_path(state["request_id"]), state)
                self._update_lock(state)
                return self._job_summary(state) | {"error": state["dataset_error"]}
            if state["status"] != "unknown_dataset_create":
                state["status"] = "dataset_pending"
            state["dataset_error"] = str(error)
            _write_json(self._state_path(state["request_id"]), state)
            self._update_lock(state)
            return self._job_summary(state) | {"error": state["dataset_error"]}
        if remote_status in {"error", "failed"}:
            state["status"] = "failed"
            state["dataset_error"] = f"Kaggle dataset upload ended with status {remote_status}."
            _write_json(self._state_path(state["request_id"]), state)
            self._release_lock(state)
            return self._job_summary(state) | {"error": state["dataset_error"]}
        if remote_status != "ready":
            state["status"] = "dataset_pending" if state["status"] != "unknown_dataset_create" else "unknown_dataset_create"
            state.pop("dataset_error", None)
            _write_json(self._state_path(state["request_id"]), state)
            self._update_lock(state)
            return self._job_summary(state)
        expected = state["expected_dataset_version"]
        if version != expected:
            state["status"] = "failed"
            state["dataset_error"] = f"Expected unique per-job dataset version {expected}; Kaggle reports {version!r}."
            _write_json(self._state_path(state["request_id"]), state)
            self._release_lock(state)
            return self._job_summary(state) | {"error": state["dataset_error"]}
        state["dataset_version"] = version
        state.pop("dataset_error", None)
        _write_json(self._state_path(state["request_id"]), state)
        return self._push_kernel(state)

    @staticmethod
    def _remote_status(text: str) -> str:
        match = re.search(r"\bKernelWorkerStatus\.([a-z_-]+)\b", text, re.I)
        if match is None:
            match = re.search(r"\bstatus:\s*([a-z_-]+)\b", text, re.I)
        if match:
            status = match[1].casefold()
            normalized = {"complete": "complete", "completed": "complete", "running": "running", "starting": "running",
                          "queued": "queued", "pending": "queued", "cancelled": "cancelled", "canceled": "cancelled",
                          "error": "failed", "failed": "failed"}.get(status)
            if normalized:
                return normalized
        raise KaggleError("Kaggle returned an unrecognized kernel status; the job was not resubmitted.")

    def _read_results(self, request_id: str, state: dict[str, Any], output_dir: Path) -> list[dict[str, Any]]:
        result_path = output_dir / RESULTS_FILE
        if not result_path.is_file():
            raise KaggleError(f"Completed Kaggle kernel has no {RESULTS_FILE}; keep this job and inspect its output before retrying.")
        payload = _read_json(result_path)
        if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
            raise KaggleError(f"{RESULTS_FILE} has an unsupported schema_version.")
        if (payload.get("request_id") != request_id
                or payload.get("manifest_sha256") != state["manifest_sha256"]
                or payload.get("worker_source_sha256") != state["worker_source_sha256"]):
            raise KaggleError("Kaggle output identity does not match the submitted request; refusing to attach it.")
        results = payload.get("shots")
        if not isinstance(results, list):
            raise KaggleError(f"{RESULTS_FILE} needs a shots array.")
        expected, seen = set(state["shot_ids"]), set()
        for item in results:
            if not isinstance(item, dict) or item.get("shot_id") not in expected or item["shot_id"] in seen:
                raise KaggleError("Kaggle output contains an unknown or duplicate shot_id.")
            if item.get("status") not in {"done", "error", "failed"}:
                raise KaggleError(f"Kaggle output for {item['shot_id']} has an unsupported status.")
            seen.add(item["shot_id"])
            if item.get("status") == "done":
                files = item.get("outputs")
                if not isinstance(files, list) or len(files) != 1:
                    raise KaggleError(f"Kaggle output for {item['shot_id']} needs exactly one output file.")
                for filename in files:
                    path = (output_dir / str(filename)).resolve()
                    if not path.is_relative_to(output_dir.resolve()) or path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
                        raise KaggleError(f"Kaggle output for {item['shot_id']} names a missing or invalid video file.")
        if seen != expected:
            raise KaggleError("Kaggle output must report every submitted shot exactly once.")
        return results

    def status(self, request_id: str) -> dict[str, Any]:
        state = self.state(request_id)
        # Outputs already downloaded and identity-checked are final: a later CLI error (deleted
        # kernel, transient network/auth failure) must not discard them or strand the job.
        if state["status"] == "reconciled" or (state["status"] == "complete" and state.get("results")):
            return {key: state[key] for key in ("request_id", "kernel_id", "kernel_version", "dataset_version", "worker_source_sha256", "status", "shot_ids", "reconciled", "results")
                    if key in state}
        if state["status"] in {"dataset_submitting", "dataset_pending", "unknown_dataset_create"}:
            return self._advance_dataset(state)
        if state["status"] in {"failed", "cancelled"}:
            return self._job_summary(state) | ({"error": state["dataset_error"]} if state.get("dataset_error") else {})
        try:
            text = self.cli.run("kernels", "status", state["kernel_id"])
            current = self._remote_status(text)
        except KaggleError as error:
            state["status"] = "unknown_after_push"
            state["kernel_status_error"] = str(error)
            _write_json(self._state_path(request_id), state)
            self._update_lock(state)
            raise
        state["status"] = current
        state.pop("kernel_status_error", None)
        state["last_checked_at"] = time.time()
        if current == "complete":
            output_dir = self._job_folder(request_id) / "output"
            output_dir.mkdir(parents=True, exist_ok=True)
            try:
                self.cli.run("kernels", "output", state["kernel_id"], "-p", str(output_dir))
                state["results"] = self._read_results(request_id, state, output_dir)
                state["status"] = "complete"
            except KaggleError as error:
                state["status"] = "output_pending"
                state["output_error"] = str(error)
        elif current == "failed":
            state["status"] = "failed"
            self._release_lock(state)
        elif current == "cancelled":
            state["status"] = "cancelled"
            self._release_lock(state)
        else:
            self._update_lock(state)
        if current == "complete" and state["status"] != "reconciled":
            self._update_lock(state)
        _write_json(self._state_path(request_id), state)
        return {key: state[key] for key in ("request_id", "kernel_id", "kernel_version", "dataset_version", "worker_source_sha256", "status", "shot_ids", "kaggle_references") if key in state} | (
            {"results": state["results"]} if state.get("results") else {}) | (
            {"error": state["output_error"]} if state.get("output_error") else {})

    def result_files(self, request_id: str) -> list[tuple[dict[str, Any], Path]]:
        state = self.state(request_id)
        if state.get("status") != "complete" or not state.get("results"):
            raise KaggleError("Kaggle job has no verified completed results to reconcile.")
        output_dir = self._job_folder(request_id) / "output"
        return [(item, (output_dir / item["outputs"][0]).resolve()) for item in state["results"] if item.get("status") == "done"]

    def mark_reconciled(self, request_id: str, shot_id: str) -> None:
        state = self.state(request_id)
        state["reconciled"] = sorted(set(state.get("reconciled", [])) | {shot_id})
        done = {item["shot_id"] for item in state.get("results", []) if item.get("status") == "done"}
        failed = {item["shot_id"] for item in state.get("results", []) if item.get("status") != "done"}
        state["status"] = "reconciled" if done.issubset(state["reconciled"]) and failed.issubset(state["reconciled"]) else "complete"
        _write_json(self._state_path(request_id), state)
        if state["status"] == "reconciled":
            self._release_lock(state)

