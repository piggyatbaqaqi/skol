"""Root pytest configuration: every test runs behind the network guard
(pytest_network_guard.py) and with the operator's .skol_env shielded
(pytest_skol_env_guard.py).  pytester is for the network guard's own
tests."""
pytest_plugins = ['pytest_network_guard', 'pytest_skol_env_guard',
                  'pytester']
