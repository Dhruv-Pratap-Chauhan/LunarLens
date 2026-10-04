import run_demo


class RecordingPipeline:
    calls = []

    def __init__(self, device=None):
        pass

    def run(self, **kwargs):
        RecordingPipeline.calls.append(kwargs)
        return {}


def _run(monkeypatch, argv):
    RecordingPipeline.calls = []
    monkeypatch.setattr(run_demo, "LunarRegistrationPipeline", RecordingPipeline)
    run_demo.main(["--source", "s.png", "--reference", "r.png", *argv])
    assert len(RecordingPipeline.calls) == 1
    return RecordingPipeline.calls[0]


def test_tuning_flags_reach_the_pipeline(monkeypatch):
    kw = _run(monkeypatch, ["--clahe-clip", "4.5", "--ransac-thresh", "1.5",
                            "--no-mc-dropout", "--hierarchical"])
    assert kw["clahe_clip"] == 4.5
    assert kw["ransac_thresh"] == 1.5
    assert kw["enable_mc_dropout"] is False
    assert kw["enable_hierarchical"] is True


def test_defaults_keep_mc_dropout_on_and_hierarchical_off(monkeypatch):
    kw = _run(monkeypatch, [])
    assert kw["enable_mc_dropout"] is True
    assert kw["enable_hierarchical"] is False
    assert kw["clahe_clip"] == 3.0
    assert kw["ransac_thresh"] is None  # pipeline falls back to config.RANSAC_THRESHOLD
