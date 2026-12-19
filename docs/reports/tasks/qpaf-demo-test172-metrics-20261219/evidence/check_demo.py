"""Run from repo root with QPAF_DATA, PYTHONPATH=src and Playwright configured."""
from http.server import HTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading

from qpaf.pdf_evidence_demo import APP_DIR, DemoLibrary, historical_rankings, make_handler


def check(*cmd):
    print("Running", *cmd[1:], flush=True)
    subprocess.run(cmd, check=True)


check("node", "--check", "demo/pdf-evidence-search/app.js")
check(sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests",
      "-p", "test_pdf_evidence_demo.py", "-v")
library = DemoLibrary(Path(os.environ["QPAF_DATA"]))
if library.historical:
    raise SystemExit("Both original ranking files are needed for the online + historical checks.")
for variant in ("online", "historical"):
    print("Source:", variant, flush=True)
    if variant == "historical":
        library.historical = True
        library.rankings = historical_rankings(library.pages)
    handler = make_handler(library, library.documents, APP_DIR)
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            os.environ["DEMO_URL"] = f"http://127.0.0.1:{server.server_port}/"
            check("node", "tests/browser/pdf_evidence_demo.cjs")
            if variant == "online":
                check("node", "tests/browser/pdf_evidence_uploads.cjs")
                assert not library.uploads.files
        finally:
            server.shutdown()
            thread.join(5)
print("PASS: unit tests, both report sources, browser, responsive layout and uploads")
