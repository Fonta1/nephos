from importlib.metadata import version

import nephos


def test_package_is_installed() -> None:
    assert version(nephos.__name__)
