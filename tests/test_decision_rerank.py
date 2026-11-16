"""tools/decision-rerank: Kev's /v1/systemone answer becomes a score, or an error, never a default."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "decision-rerank"))
import serve  # noqa: E402


def test_kev_probability_reads_noul():
    resp = {"answers": {"answer": {"type": "noul", "noul": 0.985}}, "usage": {}}
    assert serve.kev_probability(resp) == 0.985


@pytest.mark.parametrize("resp", [{"answers": {}}, {"answers": {"answer": {"noul": 1.5}}},
                                  {"answers": {"answer": {"noul": None}}}, {"error": "x"}])
def test_kev_probability_refuses_a_missing_or_bad_value(resp):
    with pytest.raises(ValueError):
        serve.kev_probability(resp)
