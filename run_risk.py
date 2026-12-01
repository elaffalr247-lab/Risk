"""Run the Colab notebook on local SDAIA Academy training data."""

import contextlib
import errno
import io
import json
import os
from pathlib import Path
import socket
import sys
import traceback
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "Another_copy_of_risk.ipynb"
RESULT = ROOT / "risk-executed.ipynb"
LABS = Path(os.environ.get("RISK_LABS_DIR", ROOT / ".local/ae-203-main/labs")).resolve()
PORT = 8765


def colab_setup_end(lines):
    """Identify the setup block by its final Colab dependency-install command."""
    for index, line in enumerate(lines):
        if line.strip() == "!pip install -q -r requirements-colab.txt":
            return index + 1
    return 0


def socket_mode():
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", PORT))
        except OSError as error:
            if error.errno not in {errno.EACCES, errno.EPERM, errno.EADDRINUSE}:
                raise
            return "in-process ASGI"
    return "localhost HTTP"


def local_api_fallback(stack):
    """Send SDK requests to the lab's FastAPI app when loopback is restricted."""
    import httpx
    import openai
    from starlette.testclient import TestClient
    import uvicorn

    original_openai = openai.OpenAI
    apps = {}

    class InProcessServer:
        started = True

        def __init__(self, config):
            apps[config.port] = stack.enter_context(TestClient(config.app))

        def run(self):
            pass

    def openai_client(**kwargs):
        def dispatch(request):
            app = apps[request.url.port]
            response = app.request(
                request.method,
                request.url.raw_path.decode("ascii"),
                content=request.read(),
                headers=dict(request.headers),
            )
            return httpx.Response(response.status_code, content=response.content,
                                  headers=dict(response.headers))

        kwargs["http_client"] = stack.enter_context(
            httpx.Client(transport=httpx.MockTransport(dispatch))
        )
        return original_openai(**kwargs)

    stack.enter_context(patch.object(uvicorn, "Server", InProcessServer))
    stack.enter_context(patch.object(openai, "OpenAI", openai_client))


def run(stack):
    if not (LABS / "data/reference/shapes.json").is_file():
        raise SystemExit(f"Missing AE-203 lab files at {LABS}. Set RISK_LABS_DIR to labs/.")
    os.environ.update({
        "LLM_PROVIDER": "scripted",
        "LLM_MODEL": "scripted-stand-in",
        "LLM_CACHE": "0",
        "LOCAL_BASE_URL": f"http://127.0.0.1:{PORT}/v1",
        "LOCAL_API_KEY": "not-needed",
        "HF_HUB_OFFLINE": "1",
    })
    sys.path.insert(0, str(LABS))
    # The notebook writes an example prompt file in its working directory.
    # Put generated files alongside the local training dependencies.
    os.chdir(LABS)
    mode = socket_mode()
    if mode == "in-process ASGI":
        local_api_fallback(stack)

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__"}
    print(f"Execution mode: scripted provider, {mode}")
    count = 0
    failed = False
    for number, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        count += 1
        lines = "".join(cell["source"]).splitlines(keepends=True)
        source = "".join(lines[colab_setup_end(lines):])
        stdout = io.StringIO()
        stderr = io.StringIO()
        cell["outputs"] = []
        cell["execution_count"] = count

        def flush_streams():
            for name, stream in (("stdout", stdout), ("stderr", stderr)):
                contents = stream.getvalue()
                if contents:
                    cell["outputs"].append({"output_type": "stream", "name": name, "text": contents})
                    stream.seek(0)
                    stream.truncate()

        def display(value):
            flush_streams()
            data = {"text/plain": str(value)}
            if hasattr(value, "to_html"):
                data["text/html"] = value.to_html()
            cell["outputs"].append({"output_type": "display_data", "data": data, "metadata": {}})

        namespace["display"] = display
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(compile(source, f"{NOTEBOOK.name} [cell {number}]", "exec"), namespace)
        except Exception as error:
            flush_streams()
            cell["outputs"].append({
                "output_type": "error",
                "ename": type(error).__name__,
                "evalue": str(error),
                "traceback": traceback.format_exc().splitlines(),
            })
            failed = True
            print(f"Cell {number}: {type(error).__name__}: {error}", file=sys.stderr)
        else:
            flush_streams()
            print(f"Cell {number}: completed", flush=True)
        if failed:
            for pending in notebook["cells"][number:]:
                if pending["cell_type"] == "code":
                    pending["outputs"] = []
                    pending["execution_count"] = None
            break

    tokenizer = getattr(namespace.get("llm"), "_tokenizer", None)
    notebook["metadata"]["local_run"] = {
        "code_cells_attempted": count,
        "completed": not failed,
        "provider": "scripted",
        "token_counting": "open tokenizer" if tokenizer else "character-based estimate",
        "transport": mode,
    }
    RESULT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    with contextlib.ExitStack() as stack:
        raise SystemExit(run(stack))
