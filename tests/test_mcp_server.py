"""MCP server tests, using the SDK's in-memory client (no process, no network)."""

import pandas as pd
import pytest

pytest.importorskip("mcp")

from mcp.shared.memory import create_connected_server_and_client_session as connect  # noqa: E402

import mcp_server.server as server  # noqa: E402


@pytest.fixture
def anyio_backend():

    return "asyncio"


@pytest.fixture
def data_dir(tmp_path, monkeypatch):

    pd.DataFrame({
        "age": [20 + (i % 30) for i in range(40)],
        "income": [(i % 25) * 1000 for i in range(40)],
        "Email": [f"user{i}@example.com" for i in range(40)],
        "approved": ["yes", "no"] * 20,
    }).to_csv(tmp_path / "people.csv", index=False)

    (tmp_path / "notes.txt").write_text("not a dataset")

    monkeypatch.setattr(server, "DATA_DIR", tmp_path.resolve())
    monkeypatch.setitem(server._state, "df", None)
    monkeypatch.setitem(server._state, "name", None)

    return tmp_path


async def _call(client, tool, **arguments):

    result = await client.call_tool(tool, arguments)

    return "".join(part.text for part in result.content)


@pytest.mark.anyio
async def test_server_lists_the_analysis_tools(data_dir):

    async with connect(server.mcp._mcp_server) as client:

        names = {t.name for t in (await client.list_tools()).tools}

    assert names == {
        "list_datasets", "load_dataset", "dataset_overview", "column_details",
        "top_correlations", "check_target_leakage", "train_models",
    }


@pytest.mark.anyio
async def test_list_load_and_analyse_a_dataset(data_dir):

    async with connect(server.mcp._mcp_server) as client:

        assert (await _call(client, "list_datasets")) == "people.csv"
        assert "40 rows, 4 columns" in await _call(client, "load_dataset", filename="people.csv")
        assert "Rows: 40" in await _call(client, "dataset_overview")
        assert "age & income" in await _call(client, "top_correlations", n=1)
        assert "mean" in await _call(client, "column_details", column="age")


@pytest.mark.anyio
async def test_tools_need_a_loaded_dataset_first(data_dir):

    async with connect(server.mcp._mcp_server) as client:

        assert "No dataset loaded" in await _call(client, "dataset_overview")


@pytest.mark.anyio
async def test_personal_data_stays_hidden_over_mcp_too(data_dir):

    async with connect(server.mcp._mcp_server) as client:

        await _call(client, "load_dataset", filename="people.csv")

        text = await _call(client, "column_details", column="Email") + await _call(client, "dataset_overview")

    assert "@example.com" not in text and "personal data" in text


@pytest.mark.anyio
@pytest.mark.parametrize("bad", ["../secret.csv", "/etc/passwd", "notes.txt", "missing.csv"])
async def test_files_outside_the_data_folder_or_of_other_types_are_refused(data_dir, bad):

    async with connect(server.mcp._mcp_server) as client:

        assert "Could not load" in await _call(client, "load_dataset", filename=bad)


@pytest.mark.anyio
async def test_training_works_over_mcp(data_dir):

    async with connect(server.mcp._mcp_server) as client:

        await _call(client, "load_dataset", filename="people.csv")

        text = await _call(client, "train_models", target="approved")

    assert "Best model" in text and "Baseline" in text


@pytest.mark.anyio
async def test_the_ready_made_prompt_is_available(data_dir):

    async with connect(server.mcp._mcp_server) as client:

        prompts = {p.name for p in (await client.list_prompts()).prompts}

        result = await client.get_prompt("analyse_dataset", {"filename": "people.csv", "target": "approved"})

    assert prompts == {"analyse_dataset"}
    assert "people.csv" in result.messages[0].content.text


def test_resolve_path_blocks_traversal(data_dir):

    assert server.resolve_dataset_path("people.csv").name == "people.csv"

    for bad in ["../x.csv", "sub/../../x.csv", "notes.txt"]:

        with pytest.raises(ValueError):
            server.resolve_dataset_path(bad)


def test_command_line_transport_choices():

    with pytest.raises(SystemExit):
        server.main(["--transport", "carrier-pigeon"])
