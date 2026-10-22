def pytest_configure(config):
    # Slow tests still run by default; deselect them with `-m "not slow"`.
    config.addinivalue_line("markers", "slow: long-running Phase 0 exit checks (run by default)")
