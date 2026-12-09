import pytest

from quant_agent.adapters.project1_capabilities import (
    get_project1_capability,
    list_project1_capabilities,
)


def test_catalog_includes_core_quant_research_capabilities() -> None:
    ids = {item.capability_id for item in list_project1_capabilities()}
    assert {"ic.cross_sectional", "ic.rank", "ic.inference", "conditional.state_ic",
            "decay.ic", "falsification.placebo", "validation.oos_split"} <= ids


def test_exposed_only_is_not_claimed_to_be_every_project1_capability() -> None:
    all_items = list_project1_capabilities()
    exposed = list_project1_capabilities(exposed_only=True)
    assert len(exposed) < len(all_items)
    assert all(item.exposed_by_bridge for item in exposed)


def test_unknown_capability_raises_key_error() -> None:
    with pytest.raises(KeyError, match="Unknown Project 1 capability"):
        get_project1_capability("not.real")
