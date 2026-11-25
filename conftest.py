"""Root pytest configuration: every test runs behind the network guard
(pytest_network_guard.py).  pytester is for that plugin's own tests."""
pytest_plugins = ['pytest_network_guard', 'pytester']
