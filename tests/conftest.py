# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

import os

# This fork rejects commercial LLM endpoints unless GRAPHRAG_LOCAL_ONLY is
# explicitly disabled. Upstream unit tests build OpenAI and Azure configs on
# purpose, so opt those tests out here. Guardrail tests set the variable
# themselves.
os.environ["GRAPHRAG_LOCAL_ONLY"] = "false"


def pytest_addoption(parser):
    parser.addoption(
        "--run_slow", action="store_true", default=False, help="run slow tests"
    )
    parser.addoption(
        "--run-cache-benchmark",
        action="store_true",
        default=False,
        help="run cache performance benchmarks",
    )
