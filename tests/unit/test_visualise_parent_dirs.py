"""The HTML evaluation report is saved even when its folder does not exist yet."""

from collectra.evaluator.base import EvaluationReport
from collectra.evaluator.visualise import generate_evaluation_html


def test_an_empty_report_is_saved_into_a_missing_folder(tmp_path):
    path = tmp_path / "missing" / "nested" / "report.html"
    generate_evaluation_html(EvaluationReport([], {}, 0.5), path)
    assert "No evaluation data" in path.read_text(encoding="utf-8")
