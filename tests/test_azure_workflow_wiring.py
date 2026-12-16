from pathlib import Path


def test_core_bot_workflows_wire_azure_credentials() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    workflows = (
        "test_bot.yaml",
        "test_bot_basic.yaml",
        "run_bot_on_tournament.yaml",
        "run_bot_on_minibench.yaml",
        "run_bot_on_metaculus_cup.yaml",
    )

    for filename in workflows:
        text = (repo_root / ".github" / "workflows" / filename).read_text()
        assert "AZURE_OPENAI_API_KEY: ${{ secrets.AZURE_OPENAI_API_KEY }}" in text
        assert "AZURE_OPENAI_ENDPOINT: ${{ vars.AZURE_OPENAI_ENDPOINT || secrets.AZURE_OPENAI_ENDPOINT }}" in text
        assert "AKASHML_API_KEY:" not in text
