import runpy
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_root_dockerfile_is_a_copy():
    script = runpy.run_path(str(ROOT / "dev" / "scripts" / "root_dockerfile.py"))
    assert (ROOT / "Dockerfile").read_text(encoding="utf-8") == script["render"]()
