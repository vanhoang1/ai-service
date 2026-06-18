"""
dashboard_test/tabs/test_control.py — Legacy shim.

Preserved so any import of _p_test.render() continues to work.
All logic now lives in test_center.py.
"""
from dashboard_test.tabs.test_center import render  # noqa: F401
