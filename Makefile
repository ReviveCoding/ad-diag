.PHONY: setup smoke standard full final report verify
setup:
	python -m venv .venv && .venv/bin/pip install -e '.[full]'
smoke:
	AD_DIAG_RUN_MODE=smoke .venv/bin/ad-diag run-all --profile smoke
standard:
	AD_DIAG_RUN_MODE=standard .venv/bin/ad-diag run-all --profile standard
full:
	AD_DIAG_RUN_MODE=full .venv/bin/ad-diag run-all --profile full
final:
	AD_DIAG_RUN_MODE=locked .venv/bin/ad-diag final lock && AD_DIAG_RUN_MODE=locked .venv/bin/ad-diag final evaluate
report:
	.venv/bin/ad-diag report build
verify:
	.venv/bin/ad-diag evidence verify
