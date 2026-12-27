from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import ConfigFactory

from meditate.analyst import ANALYST_PROMPT, ANALYST_SCHEMA, run_analysis
from meditate.config import Config, default_config_text, load_config
from meditate.provider import AnthropicProvider, schema_prompt_bytes
from meditate.util import MeditateError, canonical_json_bytes

SCHEMA: dict[str, Any] = {"type": "object", "required": ["schema_version"]}


def _sent(config: Config, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The request one completion makes, captured in place of the network call."""

    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-test-key")
    requests: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> SimpleNamespace:
        requests.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="{}")],
            stop_reason="end_turn",
            model="synthetic-model",
            usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        )

    provider = AnthropicProvider(config)
    provider.client = SimpleNamespace(messages=SimpleNamespace(create=create))  # type: ignore[assignment]
    provider.complete(system="Consolidate the rules.", payload="{}", schema=SCHEMA)
    return requests[0]


def test_schema_stays_out_of_the_prompt_by_default(
    config_factory: ConfigFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _targets = config_factory()
    request = _sent(config, monkeypatch)
    assert request["system"] == "Consolidate the rules."
    assert request["output_config"]["format"]["schema"] == SCHEMA
    assert schema_prompt_bytes(config, SCHEMA) == 0


def test_schema_in_prompt_states_the_schema_and_still_requests_it(
    config_factory: ConfigFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _targets = config_factory()
    config = replace(config, llm=replace(config.llm, schema_in_prompt=True))
    request = _sent(config, monkeypatch)
    system = request["system"]
    assert system.startswith("Consolidate the rules.")
    assert json.loads(system.rsplit("\n", 1)[1]) == SCHEMA
    assert request["output_config"]["format"]["schema"] == SCHEMA
    added = len(system.encode("utf-8")) - len(b"Consolidate the rules.")
    assert schema_prompt_bytes(config, SCHEMA) == added


def test_schema_in_prompt_counts_against_the_input_budget(
    config_factory: ConfigFactory,
) -> None:
    config, _targets = config_factory()
    provider = SimpleNamespace(name="anthropic", model="synthetic-model")
    without = (
        len(ANALYST_PROMPT.encode("utf-8"))
        + len(canonical_json_bytes({"stage": "semantic_analysis"}))
        + len(canonical_json_bytes(ANALYST_SCHEMA))
    )
    limited = replace(
        config, llm=replace(config.llm, schema_in_prompt=True, max_input_tokens=without)
    )
    with pytest.raises(MeditateError) as error:
        run_analysis(limited, None, {}, provider=provider)  # type: ignore[arg-type]
    assert error.value.code == "input_budget_exceeded"


def test_schema_in_prompt_is_a_documented_boolean(tmp_path: Any) -> None:
    text = default_config_text()
    assert "schema_in_prompt = false" in text
    path = tmp_path / "meditate.toml"
    path.write_text(text.replace("schema_in_prompt = false", "schema_in_prompt = true"))
    path.chmod(0o600)
    assert load_config(path).llm.schema_in_prompt is True
    path.write_text(text.replace("schema_in_prompt = false", 'schema_in_prompt = "yes"'))
    with pytest.raises(MeditateError):
        load_config(path)
