from ad_diag.util import mode


def test_full_mode_is_not_final_authorized(monkeypatch):
    monkeypatch.setenv("AD_DIAG_RUN_MODE", "full")
    assert mode() == "full"


def test_invalid_mode_rejected(monkeypatch):
    monkeypatch.setenv("AD_DIAG_RUN_MODE", "invalid")
    try:
        mode()
    except ValueError:
        return
    assert False
