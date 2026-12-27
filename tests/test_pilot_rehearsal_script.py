import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from dataset.manifest import file_digest
from dataset.pilot_metadata import SESSION_FIELDS, SIGNER_FIELDS, TAKE_FIELDS

PROJECT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which("powershell.exe")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="Windows PowerShell is required")

HARNESS = """
$ErrorActionPreference = 'Stop'
. $env:PILOT_TEST_HELPER
$responses = [System.Collections.Generic.Queue[string]]::new()
foreach ($response in ($env:PILOT_TEST_INPUT | ConvertFrom-Json)) { $responses.Enqueue($response) }
function Read-Host {
    param([string]$Prompt)
    if ($responses.Count -eq 0) { throw "Unexpected prompt: $Prompt" }
    return $responses.Dequeue()
}
if ($env:PILOT_TEST_SELECTION) {
    function Invoke-PilotPython {
        param($Python, $Arguments, $InputCode, $OnFailure)
        if ($InputCode) { return ($env:PILOT_TEST_SELECTION | ConvertFrom-Json) }
        Write-Host ("MOCK CLI " + ($Arguments | ConvertTo-Json -Compress))
        if ($Arguments[3] -eq 'replay') { return @{ decoded_frames = 3 } }
        return @{ quality_target_met = $true }
    }
}
try {
    if ($env:PILOT_TEST_EMPTY_ARG) {
        Invoke-PilotPython -Python 'must-not-be-launched.exe' -Arguments @('--ledgers', '')
    } else {
        Start-PilotRehearsal
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
"""


@pytest.fixture
def rehearsal(tmp_path):
    root = tmp_path / "restricted pilot folder"
    for name in ("ledgers", "media", "replays", "annotations", "results"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for name, fields in (
        ("signers", SIGNER_FIELDS), ("sessions", SESSION_FIELDS), ("takes", TAKE_FIELDS),
    ):
        (root / "ledgers" / f"{name}.csv").write_text(",".join(fields) + "\n", encoding="utf-8")
    return root


def run_helper(rehearsal, *responses, selection=None, empty_argument=False):
    runner = rehearsal.parent / "run_helper_test.ps1"
    runner.write_text(HARNESS, encoding="ascii")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(runner)],
        env=os.environ | {
            "PILOT_TEST_HELPER": str(PROJECT / "scripts/start_pilot_rehearsal.ps1"),
            "PILOT_TEST_INPUT": json.dumps([str(rehearsal), *responses]),
            "PILOT_TEST_SELECTION": json.dumps(selection) if selection else "",
            "PILOT_TEST_EMPTY_ARG": "1" if empty_argument else "",
        },
        capture_output=True, text=True, cwd=rehearsal.parent, timeout=30,
    )
    return result.returncode, result.stdout + result.stderr


def require_project_venv():
    if not (PROJECT / ".venv/Scripts/python.exe").is_file():
        pytest.skip("Project virtual environment is required for the native preflight")


def test_missing_items_are_reported_before_sample_prompt(rehearsal):
    (rehearsal / "ledgers/sessions.csv").unlink()
    (rehearsal / "results").rmdir()
    code, output = run_helper(rehearsal)
    assert code == 1
    assert "folder results" in output and "file ledgers/sessions.csv" in output


@pytest.mark.parametrize("sample", ["", "   ", "../bad"])
def test_blank_or_invalid_sample_rejected_before_python(rehearsal, sample):
    code, output = run_helper(rehearsal, sample)
    assert code == 1
    assert "Sample ID missing or invalid" in output


def test_python_argument_guard_rejects_empty_value(rehearsal):
    code, output = run_helper(rehearsal, empty_argument=True)
    assert code == 1
    assert "command argument is empty" in output


def test_unknown_sample_uses_real_ledger_validator(rehearsal):
    if not (PROJECT / ".venv/Scripts/python.exe").is_file():
        pytest.skip("Project virtual environment is required for the native preflight")
    code, output = run_helper(rehearsal, "not-registered")
    assert code == 1
    assert "Selected sample is missing from takes.csv" in output
    assert "Check the sample_id" in output


@pytest.fixture
def selection():
    # Mock only the preflight response. The on-disk ledgers have headers and no records.
    return {"label_id": "HELLO", "is_video": True, "extensions": [".mov"], "media_sha256": "0" * 64}


def test_missing_recording_stops_before_replay(rehearsal, selection):
    require_project_venv()
    code, output = run_helper(rehearsal, "take-a", "D", selection=selection)
    assert code == 1
    assert "No original found" in output and "MOCK CLI" not in output


def test_unsupported_recording_stops_before_replay(rehearsal, selection):
    require_project_venv()
    (rehearsal / "media/take-a.txt").touch()
    code, output = run_helper(rehearsal, "take-a", "D", selection=selection)
    assert code == 1
    assert "Unsupported extension '.txt'" in output and "MOCK CLI" not in output


@pytest.fixture
def licensed_take(rehearsal, selection):
    videos = sorted((PROJECT / "dataset/raw/include").rglob("*.mov"))
    if not videos:
        pytest.skip("Licensed Phase 5.2 MOV is unavailable")
    original = rehearsal / "media/take-a.MOV"
    shutil.copyfile(videos[0], original)
    return selection | {"media_sha256": file_digest(original)}


@pytest.mark.parametrize(("annotation", "message", "expected_code"), [
    ("", "Dynamic validation is pending", 0),
    ("take-a-r01.json", "Annotation file missing", 1),
    ("take-a-r01.txt", "Enter a .json filename", 1),
])
def test_dynamic_validation_stops_without_a_sidecar(rehearsal, licensed_take, annotation, message, expected_code):
    code, output = run_helper(rehearsal, "take-a", "D", annotation, selection=licensed_take)
    assert code == expected_code
    assert message in output
    assert '"replay"' in output and "take-a.MOV" in output
    assert '"check-dynamic"' not in output


def test_static_forwards_reviewed_values_and_uses_new_replay_names(rehearsal, licensed_take):
    static = licensed_take | {"label_id": "1"}
    names = []
    for _ in range(2):
        code, output = run_helper(rehearsal, "take-a", "S", "0", "1", selection=static)
        assert code == 0, output
        commands = [json.loads(line.removeprefix("MOCK CLI ")) for line in output.splitlines()
                    if line.startswith("MOCK CLI ")]
        replay, check = commands
        assert check[3:8] == ["check-static", "--frame-index", "0", "--expected-hands", "1"]
        assert replay[-1] == check[-1]
        assert "still needs human review" in output
        names.append(replay[-1])
    assert names[0] != names[1]
