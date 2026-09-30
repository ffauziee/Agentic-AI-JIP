import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent.reviewer_matching.storage import save_import
from tests.unit_tests.test_reviewer_adjudication import decision_args
from tests.unit_tests.test_reviewer_storage import batch, reviewer
from tests.unit_tests.test_reviewer_validation import synthetic_work

ROOT = Path(__file__).resolve().parents[2]
GUARD = """
import os, sys

def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        name = os.fsdecode(args[0]).replace('\\\\', '/').rsplit('/', 1)[-1]
        if name == '.env' or name.startswith('.env.'):
            raise AssertionError('dotenv open forbidden')
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise AssertionError('network forbidden')
sys.addaudithook(audit)
"""


def guarded_child(code, *args):
    environment = os.environ.copy()
    environment.pop("PYTHON_DOTENV_DISABLED", None)
    environment.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    return subprocess.run(
        [sys.executable, "-c", GUARD + code, *args],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize("module", ["reporting", "adjudication", "ingest"])
@pytest.mark.parametrize("action", ["import", "help"])
def test_standalone_import_and_help_never_open_dotenv(module, action):
    name = "agent.reviewer_matching." + module
    if action == "import":
        code = f"import importlib; importlib.import_module({name!r})"
    else:
        code = f"import runpy; sys.argv = [{name!r}, '--help']; runpy.run_module({name!r}, run_name='__main__')"
    result = guarded_child(code)
    assert result.returncode == 0, result.stderr
    if action == "help":
        assert "usage:" in result.stdout


@pytest.mark.parametrize("module", ["reporting", "adjudication", "ingest"])
def test_standalone_invocation_never_opens_dotenv(tmp_path, module):
    database = tmp_path / "SYNTHETIC.sqlite3"
    save_import(database, reviewer(), batch([synthetic_work()]))
    before = database.read_bytes()
    output = tmp_path / "report.html"
    if module == "reporting":
        args = ["--database", str(database), "--output", str(output)]
    elif module == "adjudication":
        args = decision_args(database)
    else:
        args = ["--registry", str(tmp_path / "missing.md"), "--reviewer", "24"]
    name = "agent.reviewer_matching." + module
    result = guarded_child(
        f"import runpy; sys.argv = [{name!r}] + sys.argv[1:]; runpy.run_module({name!r}, run_name='__main__')",
        *args,
    )
    assert result.returncode == (1 if module == "ingest" else 0), result.stderr
    assert '"status": "' in result.stdout
    if module != "adjudication":
        assert database.read_bytes() == before
    if module == "reporting":
        assert output.exists() and output.with_suffix(".csv").exists()


@pytest.mark.parametrize("studio_first", [False, True])
def test_lazy_package_export_and_studio_entry_remain_compiled(studio_first):
    setup = """
import pydantic_settings.sources.providers.dotenv as dotenv_source
dotenv_source.DotEnvSettingsSource._read_env_files = lambda self: {}
"""
    if studio_first:
        setup += "import importlib; importlib.import_module('agent.graph')\n"
    # Graph runtime settings are outside standalone isolation; do not read secrets.
    result = guarded_child(
        setup
        + """
from agent import graph
import importlib
studio = importlib.import_module('agent.graph').graph
from langgraph.graph.state import CompiledStateGraph
assert isinstance(graph, CompiledStateGraph)
assert studio is graph
from agent import graph as repeated
assert repeated is graph
"""
    )
    assert result.returncode == 0, result.stderr
