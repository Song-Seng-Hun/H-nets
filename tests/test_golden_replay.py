"""Golden contract replays must detect corrupted output snapshots too."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import hnets.golden_replay as replay
from hnets import run_default_golden_suite


def test_torch_free_subprocess():
    root=str(Path(__file__).resolve().parents[1])
    code=f"import sys;sys.path.insert(0,{root!r});import hnets;import hnets.golden_replay;from hnets import run_default_golden_suite,ReplayCaseResult,DetectorCheckResult,ReplaySuiteReport;assert 'torch' not in sys.modules"
    subprocess.run([sys.executable,'-I','-B','-c',code],check=True)


def test_default_suite_passes_deterministically_with_explicit_denominators():
    a=run_default_golden_suite(seed=17);b=run_default_golden_suite(seed=17)
    assert a==b and a.passed
    d=a.to_dict();json.dumps(d,allow_nan=False)
    assert d['tracks']['open_loop']=={'passed':7,'total':7}
    assert d['tracks']['virtual_clock']=={'passed':3,'total':3}
    assert d['tracks']['detector_sensitivity']=={'caught':9,'total':9,'catch_rate':1.}
    assert all(c.passed for c in a.cases) and all(c.caught and c.observed_failures for c in a.detector_checks)
    assert len(d['limitations'])>=3
    missed=replace(a.detector_checks[0],caught=False,observed_failures=())
    bad=replace(a,detector_checks=(missed,*a.detector_checks[1:]))
    assert not bad.passed and not bad.to_dict()['passed']
    with pytest.raises(ValueError):run_default_golden_suite(seed=True)


@pytest.mark.parametrize('checker',['_check_retrieval','_check_tasks','_check_canary','_check_emissions'])
def test_blind_detector_fails_suite_instead_of_false_pass(monkeypatch,checker):
    monkeypatch.setattr(replay,checker,lambda *args,**kw:())
    report=run_default_golden_suite()
    assert not report.passed
    assert report.to_dict()['tracks']['detector_sensitivity']['caught']<len(report.detector_checks)
