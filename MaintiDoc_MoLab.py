"""Open this marimo notebook in MoLab, attach a GPU, and run the cells in order."""
import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import re
    import shutil
    import subprocess
    from pathlib import Path
    from time import sleep
    from urllib.error import URLError
    from urllib.request import ProxyHandler, build_opener

    import marimo as mo

    return Path, ProxyHandler, URLError, build_opener, json, mo, os, re, shutil, sleep, subprocess


@app.cell
def _(mo):
    mo.md("""
    # MaintiDoc GPU evaluation

    Attach a GPU in MoLab's resource settings, save, and restart.
    Upload your evaluation bundle or the numbered files
    `maintidoc_molab_input.zip.part000`, `part001`, and so on. Place all
    the parts in the same directory as the configured `BUNDLE` path.
    Alternatively, extract the bundle so the configured project directory
    contains `README.md`, `pyproject.toml`, `uv.lock`, `src/`, `scripts/`,
    `evaluation/`, `data/processed/`, `models/`, and
    `tmp/benchmark-step6-expanded/` with `evidence.json` and `controls.json`.

    Use the same saved evidence, image files and GGUF as on Windows.
    The notebook patches the uploaded Python files, preserves the Windows run,
    and writes the comparison to a new directory. Only transfer files you
    have permission to use in MoLab.
    """)
    return


@app.cell
def _(Path):
    # Update these paths if your uploaded project uses a different layout.
    PROJECT = Path("maintidoc").resolve()
    BUNDLE = Path("maintidoc_molab_input.zip").resolve()
    EVIDENCE = Path("tmp/benchmark-step6-expanded/evidence.json")
    RUN_NAME = "benchmark-step6-gpu"
    TIMEOUT_SECONDS = 180
    return BUNDLE, EVIDENCE, PROJECT, RUN_NAME, TIMEOUT_SECONDS


@app.cell
def _(mo):
    setup_button = mo.ui.run_button(label="1. Prepare project and load both models")
    setup_button
    return (setup_button,)


@app.cell
def _(BUNDLE, EVIDENCE, PROJECT, Path, ProxyHandler, RUN_NAME, TIMEOUT_SECONDS, URLError,
      build_opener, json, mo, os, re, setup_button, shutil, sleep, subprocess):
    mo.stop(not setup_button.value)
    controls = EVIDENCE.with_name("controls.json")
    if not (PROJECT / "pyproject.toml").exists():
        if BUNDLE.is_file():
            shutil.unpack_archive(BUNDLE, PROJECT)
        else:
            parts = sorted(BUNDLE.parent.glob(f"{BUNDLE.name}.part[0-9][0-9][0-9]"))
            if parts:
                if any(part.name != f"{BUNDLE.name}.part{i:03d}" for i, part in enumerate(parts)):
                    raise ValueError("Upload every numbered bundle part, starting at part000.")
                from tempfile import TemporaryDirectory
                from zipfile import BadZipFile, ZipFile

                with TemporaryDirectory() as scratch:
                    combined = Path(scratch) / BUNDLE.name
                    with combined.open("wb") as target:
                        for part in parts:
                            with part.open("rb") as chunk:
                                shutil.copyfileobj(chunk, target)
                    try:
                        with ZipFile(combined) as archive:
                            archive.extractall(PROJECT)
                    except BadZipFile as error:
                        raise ValueError("The numbered bundle is incomplete or damaged. Check all parts.") from error
    required = (
        "README.md", "pyproject.toml", "uv.lock", "src/maintidoc", "evaluation",
        "scripts/rag_worker.py", "scripts/benchmark_maintidoc.py", "data/processed/images",
        "models/Modelfile", "models/MaintiDoc-Qwen35-2B-Q4_K_M.gguf", EVIDENCE, controls,
    )
    missing = [str(name) for name in required if not (PROJECT / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing in {PROJECT}: {', '.join(missing)}")
    gpu_info = subprocess.check_output(["nvidia-smi", "-L"], text=True).strip()
    if "GPU " not in gpu_info:
        raise RuntimeError("Attach a GPU and restart the notebook.")

    work = PROJECT / "tmp" / "molab"
    work.mkdir(parents=True, exist_ok=True)
    ollama_home = work / "ollama"
    ollama = shutil.which("ollama") or str(ollama_home / "bin" / "ollama")
    if not Path(ollama).is_file():
        archive = work / "ollama-linux-amd64.tar.zst"
        ollama_home.mkdir(exist_ok=True)
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(archive),
                        "https://ollama.com/download/ollama-linux-amd64.tar.zst"], check=True)
        subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(ollama_home)], check=True)
        archive.unlink()
    uv = shutil.which("uv") or str(work / "uv")
    if not Path(uv).is_file():
        subprocess.run(["sh", "-ec", "curl -fsSL https://astral.sh/uv/install.sh | sh"],
                       env={**os.environ, "UV_UNMANAGED_INSTALL": str(work)}, check=True)

    env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"}
    opener = build_opener(ProxyHandler({}))

    def ollama_tags():
        with opener.open("http://127.0.0.1:11434/api/tags", timeout=2) as response:
            return {row["name"] for row in json.load(response)["models"]}

    try:
        tags = ollama_tags()
    except (URLError, TimeoutError):
        with (work / "ollama.log").open("ab") as server_log:
            _server = subprocess.Popen([ollama, "serve"], env=env, stdin=subprocess.DEVNULL,
                                       stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(30):
            try:
                tags = ollama_tags()
                break
            except (URLError, TimeoutError):
                if _server.poll() is not None:
                    raise RuntimeError(f"Ollama stopped. See {work / 'ollama.log'}.") from None
                sleep(1)
        else:
            raise RuntimeError(f"Ollama did not start. See {work / 'ollama.log'}.")

    if "qwen3.5:2b" not in tags:
        subprocess.run([ollama, "pull", "qwen3.5:2b"], cwd=PROJECT, env=env, check=True)
    if "maintidoc-qwen:2b" not in tags:
        subprocess.run([ollama, "create", "maintidoc-qwen:2b", "-f", "models/Modelfile"],
                       cwd=PROJECT, env=env, check=True)

    worker = PROJECT / "scripts" / "rag_worker.py"
    worker_text = worker.read_text(encoding="utf-8")
    original = '"num_predict": 320, "num_gpu": 0'
    replacement = '"num_predict": 320'
    if original in worker_text:
        worker.write_text(worker_text.replace(original, replacement, 1), encoding="utf-8")
    elif not re.search(r'^LOCAL_ANSWER_OPTIONS = .*"num_predict": 320\}', worker_text, re.M):
        raise RuntimeError("Check LOCAL_ANSWER_OPTIONS in scripts/rag_worker.py and remove num_gpu: 0.")

    runner = PROJECT / "scripts" / "benchmark_maintidoc.py"
    runner_text, changes = re.subn(r"^TIMEOUT_S = \d+$", f"TIMEOUT_S = {TIMEOUT_SECONDS}",
                                  runner.read_text(encoding="utf-8"), flags=re.M)
    if changes != 1:
        raise RuntimeError("Check TIMEOUT_S in scripts/benchmark_maintidoc.py.")
    runner.write_text(runner_text, encoding="utf-8")

    run_dir = PROJECT / "tmp" / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot = run_dir / "evidence.json"
    original_snapshot = PROJECT / EVIDENCE
    if not snapshot.exists():
        shutil.copyfile(original_snapshot, snapshot)
    elif snapshot.read_bytes() != original_snapshot.read_bytes():
        raise RuntimeError("Evidence differs from the current run. Set a new RUN_NAME.")
    shutil.copyfile(PROJECT / controls, run_dir / "controls.json")

    subprocess.run([uv, "sync", "--locked", "--python", "3.12"], cwd=PROJECT, check=True)
    mo.md(f"**Ready.** {gpu_info}. Results will be written to `{run_dir}`.")
    return env, ollama, run_dir, uv


@app.cell
def _(mo):
    run_button = mo.ui.run_button(label="2. Validate and start the benchmark")
    run_button
    return (run_button,)


@app.cell
def _(PROJECT, env, mo, run_button, run_dir, subprocess, uv):
    mo.stop(not run_button.value)
    pipeline = '''
set -e
uv_bin="$1"
out="$2"
for phase in validate run report; do
  "$uv_bin" run --no-sync python -u scripts/benchmark_maintidoc.py "$phase" --run-dir "$out"
done
cd "$out"
"$uv_bin" run --no-project --python 3.12 python -m zipfile -c maintidoc_gpu_results.zip \
  summary.json model_results.json manual_review.json controls.json
'''
    if (run_dir / "summary.json").is_file():
        raise RuntimeError("This directory already has a report. Change RUN_NAME for a new run.")
    with (run_dir / "benchmark.log").open("ab") as log_file:
        job = subprocess.Popen(["bash", "-c", pipeline, "benchmark", uv, str(run_dir)],
                               cwd=PROJECT, env=env, stdin=subprocess.DEVNULL, stdout=log_file,
                               stderr=subprocess.STDOUT, start_new_session=True)
    mo.md("Benchmark started. Refresh the progress cell below while it runs.")
    return (job,)


@app.cell
def _(mo):
    refresh = mo.ui.run_button(label="3. Refresh progress and check GPU use")
    refresh
    return (refresh,)


@app.cell
def _(env, job, mo, ollama, refresh, run_dir, subprocess):
    mo.stop(not refresh.value)
    with (run_dir / "benchmark.log").open("r", encoding="utf-8", errors="replace") as log_file:
        tail = "".join(log_file.readlines()[-20:])
    processor = subprocess.run([ollama, "ps"], env=env, capture_output=True, text=True)
    report_zip = run_dir / "maintidoc_gpu_results.zip"
    download = (mo.download(data=report_zip.read_bytes(), filename=report_zip.name, label="Download results")
                if job.poll() == 0 and report_zip.is_file() else mo.md(""))
    mo.vstack([mo.md(f"Job exit code: `{job.poll()}` (`None` while running)."),
               download,
               mo.plain_text(processor.stdout or processor.stderr), mo.plain_text(tail)])
    return


if __name__ == "__main__":
    app.run()
