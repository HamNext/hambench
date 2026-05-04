from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hambench.runner import adapters
from hambench.runner.adapters import run_hamkit_postprocess


def _write_minimal_hamkit_inputs(tmp_path: Path) -> tuple[Path, Path]:
    prediction_path = tmp_path / "prediction_hamiltonian.npy"
    graph_path = tmp_path / "graph_data.npz"
    np.save(prediction_path, np.zeros((4, 14 * 14), dtype=np.float32))
    np.savez(
        graph_path,
        z=np.asarray([14, 14], dtype=np.int64),
        pos=np.zeros((2, 3), dtype=np.float32),
        edge_index=np.asarray([[0, 1], [1, 0]], dtype=np.int64),
        nbr_shift=np.zeros((2, 3), dtype=np.float32),
        inv_edge_idx=np.asarray([1, 0], dtype=np.int64),
        cell=np.eye(3, dtype=np.float32),
        cell_shift=np.zeros((2, 3), dtype=np.int64),
    )
    return prediction_path, graph_path


def test_run_hamkit_postprocess_uses_case_local_subprocess(tmp_path: Path, monkeypatch) -> None:
    prediction_path, graph_path = _write_minimal_hamkit_inputs(tmp_path)
    output_dir = tmp_path / "physics"
    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        request_path = Path(cmd[cmd.index("--request") + 1])
        result_path = Path(cmd[cmd.index("--result") + 1])
        captured["cmd"] = list(cmd)
        captured["cwd"] = kwargs.get("cwd")
        captured["env"] = dict(kwargs.get("env") or {})
        captured["request"] = json.loads(request_path.read_text(encoding="utf-8"))
        result_path.write_text(
            json.dumps(
                {
                    "status": "success",
                    "result": {
                        "outputs": {"band": str(Path(kwargs["cwd"]).resolve() / "Out" / "Band_Structure")},
                        "report_path": str(Path(kwargs["cwd"]).resolve() / "report.json"),
                        "backend_used": "pyatb",
                        "diagnostics": {"boltz_transport": {"window_policy": "raise"}},
                    },
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("hambench.runner.adapters.subprocess.run", fake_run)

    result = run_hamkit_postprocess(
        prediction_hamiltonian_path=prediction_path,
        graph_data_path=graph_path,
        structure_path=None,
        output_dir=output_dir,
        ham_type="openmx",
        tasks=["band"],
        model_id="demo",
    )

    assert captured["cwd"] == str(output_dir.resolve())
    assert captured["request"] == {
        "prediction_hamiltonian_path": str(prediction_path.resolve()),
        "graph_data_path": str(graph_path.resolve()),
        "structure_path": None,
        "output_dir": str(output_dir.resolve()),
        "ham_type": "openmx",
        "tasks": ["band"],
        "model_id": "demo",
    }
    assert "hambench.runner.hamkit_worker" in list(captured["cmd"])
    repo_root = Path(__file__).resolve().parents[2]
    assert str((repo_root / "hambench").resolve()) in str(dict(captured["env"])["PYTHONPATH"])
    assert result.outputs["band"] == str(output_dir.resolve() / "Out" / "Band_Structure")
    assert result.report_path == (output_dir.resolve() / "report.json")
    assert result.backend_used == "pyatb"
    assert result.diagnostics == {"boltz_transport": {"window_policy": "raise"}}
    assert result.errors == []


def test_run_hamkit_postprocess_returns_hamkit_partial_errors(tmp_path: Path, monkeypatch) -> None:
    prediction_path, graph_path = _write_minimal_hamkit_inputs(tmp_path)

    def fake_run(cmd, **kwargs):
        result_path = Path(cmd[cmd.index("--result") + 1])
        result_path.write_text(
            json.dumps(
                {
                    "status": "success",
                    "result": {
                        "outputs": {"band": str(Path(kwargs["cwd"]).resolve() / "Out" / "Band_Structure")},
                        "report_path": str(Path(kwargs["cwd"]).resolve() / "report.json"),
                        "backend_used": "pyatb",
                        "errors": [{"task": "chern", "error": "integrator failed"}],
                    },
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("hambench.runner.adapters.subprocess.run", fake_run)

    result = run_hamkit_postprocess(
        prediction_hamiltonian_path=prediction_path,
        graph_data_path=graph_path,
        structure_path=None,
        output_dir=tmp_path / "physics",
        ham_type="openmx",
        tasks=["band", "chern"],
        model_id="demo",
    )

    assert result.errors == [{"task": "chern", "error": "integrator failed"}]


def test_run_hamkit_postprocess_raises_on_subprocess_error(tmp_path: Path, monkeypatch) -> None:
    prediction_path, graph_path = _write_minimal_hamkit_inputs(tmp_path)

    def fake_run(cmd, **kwargs):
        result_path = Path(cmd[cmd.index("--result") + 1])
        result_path.write_text(
            json.dumps(
                {
                    "status": "failed",
                    "error": "MPI missing",
                    "traceback": "traceback text",
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr("hambench.runner.adapters.subprocess.run", fake_run)

    with pytest.raises(RuntimeError, match="MPI missing"):
        run_hamkit_postprocess(
            prediction_hamiltonian_path=prediction_path,
            graph_data_path=graph_path,
            structure_path=None,
            output_dir=tmp_path / "physics",
            ham_type="openmx",
            tasks=["band"],
            model_id="demo",
        )


def test_hamkit_fermi_guess_defaults_to_auto_unless_explicit() -> None:
    class _FermiConfig:
        fermi_energy: object = 0.0

    class _Config:
        fermi_energy = _FermiConfig()

    cfg = _Config()
    adapters._apply_default_hamkit_fermi_guess(cfg, {})
    assert cfg.fermi_energy.fermi_energy == "Auto"

    explicit = _Config()
    explicit.fermi_energy = _FermiConfig()
    options = {"fermi_energy": {"fermi_energy": 0.0}}
    adapters._configure_hamkit_fermi_options(explicit, options)
    adapters._apply_default_hamkit_fermi_guess(explicit, options)
    assert explicit.fermi_energy.fermi_energy == 0.0


def test_hamkit_fermi_guess_normalizes_lowercase_auto() -> None:
    class _FermiConfig:
        fermi_energy: object = 0.0

    class _Config:
        fermi_energy = _FermiConfig()

    cfg = _Config()
    adapters._configure_hamkit_fermi_options(cfg, {"fermi_energy": {"fermi_energy": "auto"}})
    assert cfg.fermi_energy.fermi_energy == "Auto"


def test_hamkit_boltz_window_policy_is_forwarded() -> None:
    class _BoltzConfig:
        electron_num: object = None
        transport_coeff_cal: bool = False
        effective_mass_cal: bool = False
        transport_method: str = ""
        grid: tuple[int, int, int] = (1, 1, 1)
        delta_mu_range: tuple[float, float] = (0.0, 0.0)
        mu_step: float = 0.0
        temperature_range: tuple[float, float] = (0.0, 0.0)
        temperature_step: float = 0.0
        eta: float = 0.0
        window_policy: str = "none"
        relax_time: float = 0.0
        def_pot: float = 0.0
        young_mod: float = 0.0

    class _Config:
        boltz_transport = _BoltzConfig()

    cfg = _Config()
    adapters._configure_hamkit_task_options(
        cfg,
        {"boltz_transport": {"window_policy": "shrink", "electron_num": 6}},
        electron_num=None,
    )

    assert cfg.boltz_transport.window_policy == "shrink"
    assert cfg.boltz_transport.electron_num == 6.0

    alias_cfg = _Config()
    adapters._configure_hamkit_task_options(
        alias_cfg,
        {"transport": {"window_policy": "warn", "electron_num": 7}},
        electron_num=None,
    )

    assert alias_cfg.boltz_transport.window_policy == "warn"
    assert alias_cfg.boltz_transport.electron_num == 7.0


def test_hamkit_boltz_defaults_are_preserved_when_not_configured() -> None:
    class _BoltzConfig:
        electron_num: object = None
        transport_coeff_cal: bool = True
        effective_mass_cal: bool = False
        transport_method: str = "CRTA"
        grid: tuple[int, int, int] = (8, 8, 8)
        delta_mu_range: tuple[float, float] = (-5.0, 5.0)
        mu_step: float = 0.1
        temperature_range: tuple[float, float] = (300.0, 300.0)
        temperature_step: float = 50.0
        eta: float = 0.1
        window_policy: str = "none"
        relax_time: float = 10.0
        def_pot: float = 2.0
        young_mod: float = 240.0

    class _Config:
        boltz_transport = _BoltzConfig()

    cfg = _Config()
    adapters._configure_hamkit_task_options(cfg, {}, electron_num=8)

    assert cfg.boltz_transport.electron_num == 8.0
    assert cfg.boltz_transport.effective_mass_cal is False
    assert cfg.boltz_transport.delta_mu_range == (-5.0, 5.0)
    assert cfg.boltz_transport.window_policy == "none"


def test_hamkit_task_options_forward_non_metric_sections() -> None:
    class _BandConfig:
        fermi_energy: object = 0.0
        kpoint_mode: str = "line"
        mp_grid: tuple[int, int, int] | None = None

    class _Config:
        band = _BandConfig()

    cfg = _Config()
    adapters._configure_hamkit_task_options(
        cfg,
        {"band": {"fermi_energy": "auto", "kpoint_mode": "mp", "mp_grid": "4,4,4"}},
        electron_num=None,
    )

    assert cfg.band.fermi_energy == "Auto"
    assert cfg.band.kpoint_mode == "mp"
    assert cfg.band.mp_grid == (4, 4, 4)


def test_hamkit_auto_occ_band_defaults_cover_new_occ_band_tasks() -> None:
    class _OccConfig:
        occ_band: object = 1

    class _Config:
        nspin: int = 1

        def __init__(self) -> None:
            self.jdos = _OccConfig()
            self.shift_current = _OccConfig()
            self.wilson_loop = _OccConfig()

    cfg = _Config()
    adapters._configure_hamkit_task_options(
        cfg,
        {"jdos": {"occ_band": "auto"}},
        electron_num=10,
    )

    assert cfg.jdos.occ_band == 5
    assert cfg.shift_current.occ_band == 5
    assert cfg.wilson_loop.occ_band == 5


def test_try_build_pymatgen_kpath_prefers_hinuma(monkeypatch, tmp_path: Path) -> None:
    graph_path = tmp_path / "graph_data.npz"
    np.savez(graph_path, dummy=np.array([1], dtype=np.int64))

    monkeypatch.setattr(adapters, "_load_structure_for_kpath", lambda **kwargs: object())

    class _FakeHighSymmKpath:
        calls: list[str] = []

        def __init__(self, structure, path_type="setyawan_curtarolo"):
            _ = structure
            self.__class__.calls.append(path_type)
            if path_type == "hinuma":
                self.kpath = {
                    "path": [["G", "X"]],
                    "kpoints": {"G": [0.0, 0.0, 0.0], "X": [0.5, 0.0, 0.0]},
                }
            else:
                raise AssertionError(f"unexpected fallback call: {path_type}")

    monkeypatch.setattr("pymatgen.symmetry.bandstructure.HighSymmKpath", _FakeHighSymmKpath)

    result = adapters._try_build_pymatgen_kpath(structure_path=None, graph_data_path=graph_path)

    assert result is not None
    assert result["convention"] == "hinuma"
    assert result["kpoint_label"] == ["G", "X"]
    assert _FakeHighSymmKpath.calls == ["hinuma"]


def test_try_build_pymatgen_kpath_falls_back_to_latimer_munro(monkeypatch, tmp_path: Path) -> None:
    graph_path = tmp_path / "graph_data.npz"
    np.savez(graph_path, dummy=np.array([1], dtype=np.int64))

    monkeypatch.setattr(adapters, "_load_structure_for_kpath", lambda **kwargs: object())

    class _FakeHighSymmKpath:
        calls: list[str] = []

        def __init__(self, structure, path_type="setyawan_curtarolo"):
            _ = structure
            self.__class__.calls.append(path_type)
            if path_type == "hinuma":
                raise RuntimeError("seekpath failed")
            if path_type == "latimer_munro":
                self.kpath = {
                    "path": [["G", "Y"]],
                    "kpoints": {"G": [0.0, 0.0, 0.0], "Y": [0.0, 0.5, 0.0]},
                }
                return
            raise AssertionError(f"unexpected fallback call: {path_type}")

    monkeypatch.setattr("pymatgen.symmetry.bandstructure.HighSymmKpath", _FakeHighSymmKpath)

    result = adapters._try_build_pymatgen_kpath(structure_path=None, graph_data_path=graph_path)

    assert result is not None
    assert result["convention"] == "latimer_munro"
    assert result["kpoint_label"] == ["G", "Y"]
    assert _FakeHighSymmKpath.calls == ["hinuma", "latimer_munro"]


def test_load_structure_for_kpath_falls_back_to_graph_when_structure_path_is_not_parseable(tmp_path: Path) -> None:
    graph_path = tmp_path / "graph_data.npz"
    np.savez(
        graph_path,
        z=np.asarray([14, 14], dtype=np.int64),
        pos=np.asarray([[0.0, 0.0, 0.0], [1.2, 1.2, 1.2]], dtype=np.float64),
        cell=np.eye(3, dtype=np.float64) * 5.0,
        units={"length": "Angstrom"},
    )
    openmx_dat = tmp_path / "openmx.dat"
    openmx_dat.write_text("DATA.PATH /tmp/DFT_DATA19\n", encoding="utf-8")

    structure = adapters._load_structure_for_kpath(structure_path=openmx_dat, graph_data_path=graph_path)

    assert structure is not None
    assert len(structure) == 2
