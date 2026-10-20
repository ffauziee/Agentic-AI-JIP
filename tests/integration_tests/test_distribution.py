"""Check a user-built wheel without building or downloading dependencies."""

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def wheel_path() -> Path:
    value = os.environ.get("AGENT_TEST_WHEEL")
    if not value:
        pytest.skip("Build a wheel and set AGENT_TEST_WHEEL to its absolute path")
    path = Path(value).resolve()
    assert path.is_file(), "AGENT_TEST_WHEEL must point to an existing wheel"
    return path


@pytest.mark.parametrize("prefix", ["agent", "langgraph/templates/agent"])
def test_wheel_contains_runtime_modules_and_resources(wheel_path: Path, prefix: str) -> None:
    source = ROOT / "src" / "agent"
    required = {path.relative_to(source).as_posix() for path in source.rglob("*.py")}
    for pattern in ("guidelines/*.md", "samples/*.json", "stopwords/*.json", "stopwords/LICENSE.txt"):
        required.update(
            path.relative_to(source).as_posix() for path in (source / "data").glob(pattern)
        )
    with zipfile.ZipFile(wheel_path) as archive:
        missing = {f"{prefix}/{name}" for name in required} - set(archive.namelist())
    assert not missing, f"Wheel is missing runtime files: {sorted(missing)}"


def test_wheel_imports_graphs_and_loads_resources_outside_checkout(
    wheel_path: Path, tmp_path: Path
) -> None:
    installed = tmp_path / "installed"
    with zipfile.ZipFile(wheel_path) as archive:
        archive.extractall(installed)
    configuration = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))
    assert configuration["graphs"]["desk_check"] == "agent.graph:graph"
    assert configuration["graphs"]["reviewer_matching"] == "agent.reviewer_matching.graph:graph"
    code = """
import importlib
import json
import os
import sys
from pathlib import Path

installed = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(installed))

def guard(event, arguments):
    if event == 'open' and isinstance(arguments[0], (str, bytes, os.PathLike)):
        name = os.fsdecode(arguments[0]).replace('\\\\', '/').rsplit('/', 1)[-1]
        if name == '.env' or name.startswith('.env.'):
            raise AssertionError('dotenv access forbidden')
    if event in ('socket.connect', 'socket.getaddrinfo'):
        raise AssertionError('network access forbidden')

sys.addaudithook(guard)
import pydantic_settings.sources.providers.dotenv as dotenv_source
dotenv_source.DotEnvSettingsSource._read_env_files = lambda self: {}

for prefix in ('agent', 'langgraph.templates.agent'):
    for suffix in ('desk_check.rules', 'reviewer_matching.baseline', 'reviewer_matching.stopwords'):
        module = importlib.import_module(prefix + '.' + suffix)
        assert Path(module.__file__).resolve().is_relative_to(installed)
    knowledge = importlib.import_module(prefix + '.desk_check.knowledge')
    assert knowledge.get_retriever().retrieve('scope').strip()
    stopwords = importlib.import_module(prefix + '.reviewer_matching.stopwords')
    assert stopwords.STOP_WORDS

for target in json.loads(sys.argv[2]).values():
    module_name, attribute = target.split(':', 1)
    module = importlib.import_module(module_name)
    assert Path(module.__file__).resolve().is_relative_to(installed)
    assert callable(getattr(module, attribute).invoke)

legacy = importlib.import_module('langgraph.templates.agent.graph')
assert Path(legacy.__file__).resolve().is_relative_to(installed)
assert callable(legacy.graph.invoke)
"""
    environment = os.environ.copy()
    environment.pop("GUIDELINES_DIR", None)
    environment.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(installed), json.dumps(configuration["graphs"])],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
