"""Adds the --run-model option to pytest."""

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-model", action="store_true",
                     help="also run the test that uses the real YOLO model")


def pytest_configure(config):
    config.addinivalue_line("markers", "model: needs the real YOLO model")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-model"):
        for item in items:
            if "model" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="needs --run-model"))
