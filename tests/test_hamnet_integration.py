from __future__ import annotations

import sys
from pathlib import Path

from hambench.integrations import hamnet as hamnet_integration


def test_get_hamnet_schema_version_bootstraps_local_repo_from_non_repo_cwd(monkeypatch, tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    hamnet_src = str((repo_root / "hamnet").resolve())
    repo_root_str = str(repo_root.resolve())

    monkeypatch.chdir(tmp_path)
    hamnet_integration.get_hamnet_schema_version.cache_clear()
    for name in list(sys.modules):
        if name == "hamnet" or name.startswith("hamnet."):
            sys.modules.pop(name, None)

    monkeypatch.setattr(
        sys,
        "path",
        [item for item in sys.path if item not in {hamnet_src, repo_root_str}],
        raising=False,
    )

    assert hamnet_src not in sys.path
    version = hamnet_integration.get_hamnet_schema_version()

    assert version
    assert hamnet_src in sys.path
