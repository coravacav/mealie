"""Writes the Dockerfile in the repository's root, a copy of docker/Dockerfile with each FROM on one line."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[2]

HEADER = """\
# A copy of docker/Dockerfile for deployments that build the image from this
# repository's root, and that read each FROM as one line. Do not edit it:
# change docker/Dockerfile, then run `python dev/scripts/root_dockerfile.py`.
"""


def render() -> str:
    source = (ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    return HEADER + re.sub(r"(?m)^(FROM .*?)[ \t]*\\\n[ \t]*", r"\1 ", source)


if __name__ == "__main__":
    (ROOT / "Dockerfile").write_text(render(), encoding="utf-8")
