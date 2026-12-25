import pytest

from main import main
from src.utils.config import ROOT

HAS_DATA = (ROOT / "datasets/raw/Dataset_6_Stage0_No_Result_No_ScreeningScore.xlsx").exists()


def test_doctor_runs():
    assert main(["doctor"]) in (0, 1)


def test_unknown_profile_is_reported(tmp_path, capsys):
    assert main(["audit", "--profile", "nope", "--results-dir", str(tmp_path)]) == 2
    assert "Unknown profile" in capsys.readouterr().out


@pytest.mark.skipif(not HAS_DATA, reason="datasets not present")
def test_audit_command_on_real_d6(tmp_path):
    assert main(["audit", "--datasets", "D6", "--results-dir", str(tmp_path / "r"), "--reports-dir", str(tmp_path / "rep")]) == 0
    assert list((tmp_path / "r" / "audit").glob("leakage_audit__v*.csv")) and list((tmp_path / "rep").glob("dataset_audit_report__*.md"))
