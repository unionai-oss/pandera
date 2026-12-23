"""Tests for ``pandera.external_config``."""

import os
import subprocess
import sys

import pytest

PYSPARK_VARIABLES = ("SPARK_LOCAL_IP", "PYARROW_IGNORE_TIMEZONE")


def _pyspark_installed() -> bool:
    return subprocess.run(
        [sys.executable, "-c", "import pyspark"],
        capture_output=True,
    ).returncode == 0


@pytest.mark.skipif(
    _pyspark_installed(), reason="pyspark is installed, so the variables are expected"
)
def test_import_does_not_set_pyspark_variables_without_pyspark():
    """Importing pandera must not leave pyspark's environment variables behind.

    ``PYARROW_IGNORE_TIMEZONE`` changes how pyarrow converts every zoned
    datetime for the rest of the process, so a leaked value silently shifts
    those values by their UTC offset.
    """
    env = {
        key: value for key, value in os.environ.items() if key not in PYSPARK_VARIABLES
    }
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, pandera.pandas;"
            "print(*(os.environ.get(name, '<unset>') for name in"
            f" {PYSPARK_VARIABLES!r}))",
        ],
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["<unset>", "<unset>"]
