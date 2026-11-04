"""Settings must follow the project location, independent of the launch folder.

Use only the tiny config directory for relocation checks, without loading data,
connecting to DolphinDB, or running factor calculations.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SETTINGS_FILE = PROJECT_ROOT / "config" / "settings.py"

_SETTINGS_PROBE = """
import importlib.util
import json
from pathlib import Path
import sys

settings_file = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("portable_config_under_test", settings_file)
settings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(settings)
print(json.dumps({
    "settings_file": str(Path(settings.__file__).resolve()),
    "PROJECT_ROOT": str(settings.PROJECT_ROOT),
    "DATA_RAW": str(settings.DATA_RAW),
    "DATA_PROCESSED": str(settings.DATA_PROCESSED),
    "OUTPUT": str(settings.OUTPUT),
    "PREDICTION_HORIZONS": settings.PREDICTION_HORIZONS,
    "PREDICTION_HORIZON": settings.PREDICTION_HORIZON,
    "horizons_are_tuple": isinstance(settings.PREDICTION_HORIZONS, tuple),
}, ensure_ascii=True))
"""


def _read_settings(settings_file, cwd):
    # A fresh isolated interpreter avoids sys.path/config cache from other tests
    # and proves that settings do not obtain their root from the launch folder.
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _SETTINGS_PROBE, str(settings_file)],
        cwd=str(cwd), check=True, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=20,
    )
    return json.loads(result.stdout)


def _assert_project_paths(actual, project_root):
    expected_root = project_root.resolve()
    assert Path(actual["settings_file"]) == expected_root / "config" / "settings.py"
    assert Path(actual["PROJECT_ROOT"]) == expected_root
    assert Path(actual["DATA_RAW"]) == expected_root / "data" / "raw"
    assert Path(actual["DATA_PROCESSED"]) == expected_root / "data" / "processed"
    assert Path(actual["OUTPUT"]) == expected_root / "output"


def _copy_config_only(project_root):
    config = project_root / "config"
    config.mkdir(parents=True)
    shutil.copy2(SETTINGS_FILE, config / "settings.py")
    original_init = SETTINGS_FILE.with_name("__init__.py")
    if original_init.exists():
        shutil.copy2(original_init, config / "__init__.py")
    return config / "settings.py"


def test_project_root_comes_from_settings_location():
    actual = _read_settings(SETTINGS_FILE, PROJECT_ROOT)
    _assert_project_paths(actual, SETTINGS_FILE.resolve().parents[1])


def test_paths_ignore_an_unrelated_working_directory(tmp_path):
    foreign_cwd = tmp_path / "unrelated launch folder"
    foreign_cwd.mkdir()
    actual = _read_settings(SETTINGS_FILE, foreign_cwd)
    _assert_project_paths(actual, PROJECT_ROOT)
    assert Path(actual["PROJECT_ROOT"]) != foreign_cwd.resolve()


def test_copied_project_uses_its_own_data_and_output_locations(tmp_path):
    copied_root = tmp_path / "USB E volume" / "中文 项目" / "gtja191"
    copied_settings = _copy_config_only(copied_root)
    actual = _read_settings(copied_settings, tmp_path)
    _assert_project_paths(actual, copied_root)
    assert Path(actual["PROJECT_ROOT"]) != PROJECT_ROOT


def test_moving_project_changes_all_paths_without_editing_settings(tmp_path):
    original_root = tmp_path / "USB E volume" / "gtja191"
    moved_root = tmp_path / "USB G volume" / "nested folder" / "gtja191"
    original_settings = _copy_config_only(original_root)
    original_bytes = original_settings.read_bytes()
    _assert_project_paths(_read_settings(original_settings, tmp_path), original_root)
    moved_root.parent.mkdir(parents=True)
    # Verify both final absolute targets before moving this small directory.
    sandbox_root = tmp_path.resolve()
    assert original_root.resolve().is_relative_to(sandbox_root)
    assert moved_root.resolve().is_relative_to(sandbox_root)
    original_root.rename(moved_root)
    moved_settings = moved_root / "config" / "settings.py"
    assert moved_settings.read_bytes() == original_bytes
    _assert_project_paths(_read_settings(moved_settings, tmp_path), moved_root)


def test_only_five_and_ten_day_prediction_horizons_are_configured():
    actual = _read_settings(SETTINGS_FILE, PROJECT_ROOT)
    assert actual["horizons_are_tuple"]
    assert actual["PREDICTION_HORIZONS"] == [5, 10]
    assert actual["PREDICTION_HORIZON"] == 5
