"""Local page for choosing mixes, tagging them, and running the analysis."""

from __future__ import annotations

import os
import threading
import uuid
import webbrowser
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from psychoacoustics.analyze import AnalysisResult, TrackRequest, run_analysis
from psychoacoustics.plots import write_figures

AUDIO_EXTENSIONS = {".wav", ".aiff", ".aif", ".flac", ".mp3"}
ROOT = Path(__file__).resolve().parents[1]
JOBS: dict[str, dict[str, object]] = {}
JOBS_LOCK = threading.Lock()


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(ROOT / "templates"),
        static_folder=str(ROOT / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/scan")
    def scan():
        payload = request.get_json(silent=True) or {}
        folder = Path(str(payload.get("path", "")).strip()).expanduser()
        if not folder.is_dir():
            return jsonify({"error": "That folder does not exist on this computer."}), 400
        files = [
            str(path.resolve())
            for path in sorted(folder.rglob("*"))
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
        ]
        if not files:
            return jsonify({"error": "No wav, aiff, flac, or mp3 files were found in that folder."}), 400
        return jsonify({"files": files})

    @app.post("/api/upload")
    def upload():
        uploads = request.files.getlist("files")
        if not uploads:
            return jsonify({"error": "Choose at least one audio file."}), 400
        destination = ROOT / "workspace" / "uploads"
        destination.mkdir(parents=True, exist_ok=True)
        saved = []
        for item in uploads:
            if not item.filename:
                continue
            suffix = Path(item.filename).suffix.lower()
            if suffix not in AUDIO_EXTENSIONS:
                continue
            safe_name = Path(item.filename).name
            target = destination / safe_name
            if target.exists():
                target = destination / f"{target.stem}-{uuid.uuid4().hex[:6]}{target.suffix}"
            item.save(target)
            saved.append(str(target.resolve()))
        if not saved:
            return jsonify({"error": "None of those files look like audio."}), 400
        return jsonify({"files": saved})

    @app.post("/api/analyze")
    def analyze():
        payload = request.get_json(silent=True) or {}
        try:
            tracks = [
                TrackRequest(
                    path=str(item["path"]),
                    condition=str(item.get("condition", "")),
                    engineer_id=str(item.get("engineer_id", "")),
                    tags=str(item.get("tags", "")),
                    is_baseline=bool(item.get("is_baseline")),
                )
                for item in payload.get("tracks", [])
            ]
            output_dir = Path(str(payload.get("output_dir") or (ROOT / "output"))).expanduser()
        except (KeyError, TypeError) as exc:
            return jsonify({"error": f"The track list could not be read ({exc})."}), 400
        job_id = uuid.uuid4().hex
        with JOBS_LOCK:
            JOBS[job_id] = {"status": "running", "error": "", "result": None}
        thread = threading.Thread(target=_run_job, args=(job_id, tracks, output_dir), daemon=True)
        thread.start()
        return jsonify({"job_id": job_id})

    @app.get("/api/jobs/<job_id>")
    def job(job_id: str):
        with JOBS_LOCK:
            found = JOBS.get(job_id)
        if found is None:
            return jsonify({"error": "Unknown job."}), 404
        return jsonify(found)

    @app.get("/files/<path:filename>")
    def files(filename: str):
        # Results are served only from the output directory of a finished job.
        with JOBS_LOCK:
            allowed = []
            for item in JOBS.values():
                result = item.get("result")
                if isinstance(result, dict):
                    allowed.append(Path(result["output_dir"]).resolve())
        candidate = None
        for directory in reversed(allowed):
            possible = (directory / filename).resolve()
            if possible.is_file() and (possible == directory or directory in possible.parents):
                candidate = possible
                break
        if candidate is None:
            abort(404)
        return send_from_directory(candidate.parent, candidate.name)

    return app


def _run_job(job_id: str, tracks: list[TrackRequest], output_dir: Path) -> None:
    try:
        result = run_analysis(tracks, output_dir)
        figures = write_figures(result.rows, result.figure_dir)
        payload = _public_result(result, figures)
        with JOBS_LOCK:
            JOBS[job_id] = {"status": "done", "error": "", "result": payload}
    except Exception as exc:  # noqa: BLE001 — surface the message in the page
        with JOBS_LOCK:
            JOBS[job_id] = {"status": "error", "error": str(exc), "result": None}


def _public_result(result: AnalysisResult, figures: list[Path]) -> dict[str, object]:
    output = result.wide_csv.parent.resolve()

    def rel(path: Path) -> str:
        return str(path.resolve().relative_to(output))

    return {
        "output_dir": str(output),
        "wide_csv": rel(result.wide_csv),
        "long_csv": rel(result.long_csv),
        "descriptives_csv": rel(result.descriptives_csv),
        "figures": [rel(path) for path in figures],
    }


def main() -> None:
    app = create_app()
    url = "http://127.0.0.1:8741"
    if os.environ.get("OPEN_BROWSER", "1") != "0":
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=8741, debug=False, threaded=True)
