"""Check a package's release tag before anything is published.

A tag names a package under ``packages/`` and its version, for example
``conf-fiber-v0.1.0``. This script checks that the version matches the package's
``pyproject.toml`` and looks the version up on PyPI, so that a version already
uploaded, for instance by hand, is not uploaded again. It writes ``package``,
``version`` and ``on_pypi`` to the step's outputs and exits non-zero when the
tag and the version disagree.

Run by ``.github/workflows/release.yml``. To try it locally::

    GITHUB_REF_NAME=conf-fiber-v0.1.0 GITHUB_OUTPUT=out.txt python .github/release_check.py
"""

from __future__ import annotations

import os
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path


def on_pypi(name: str, version: str) -> bool:
    """Whether PyPI already has this version of the distribution."""
    url = f"https://pypi.org/pypi/{name}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.status == 200
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return False
        raise


def main() -> int:
    tag = os.environ["GITHUB_REF_NAME"]
    package, sep, tag_version = tag.rpartition("-v")
    pyproject = Path("packages") / package / "pyproject.toml"
    if not sep or not package or not pyproject.is_file():
        print(f"Tag {tag} does not name a package under packages/.")
        return 1
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    version = project["version"]
    if version != tag_version:
        print(f"Tag {tag} does not match version {version} in {pyproject.as_posix()}.")
        return 1
    published = on_pypi(project["name"], version)
    state = "already on PyPI, so it is not uploaded again" if published else "not on PyPI yet"
    print(f"{project['name']} {version}: {state}.")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write(f"package={package}\n")
        out.write(f"version={version}\n")
        out.write(f"on_pypi={'true' if published else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
