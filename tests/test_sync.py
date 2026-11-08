import tomlkit

from agy_provider import sync
from agy_provider.client import ModelInfo

BASE_TOML = """\
# MaiBot model config
[inner]
version = "1.0.0"

[[api_providers]]
name = "OpenAI"  # foreign provider
base_url = "https://api.openai.com/v1"
api_key = "sk-xxx"
client_type = "openai"

[[models]]
model_identifier = "gpt-4o"
name = "gpt4o"
api_provider = "OpenAI"

[model_task_config.replyer]
model_list = ["gpt4o"]
"""


def model(model_id, images=True):
    return ModelInfo(
        model_id=model_id,
        display_name=model_id,
        supports_images=images,
        supports_thinking=False,
        max_tokens=0,
        max_output_tokens=0,
        remaining_fraction=1.0,
        reset_time="",
    )


def run(path, models, **kwargs):
    params = {"provider_name": "Antigravity", "prefix": "agy-", "base_url": "https://agy.test", "timeout": 300}
    params.update(kwargs)
    return sync.sync_model_config(path, models=models, **params)


def write_config(tmp_path, text=BASE_TOML):
    config = tmp_path / "config"
    config.mkdir(exist_ok=True)
    path = config / "model_config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def models_by_name(path):
    doc = tomlkit.parse(path.read_text(encoding="utf-8"))
    return {str(m["name"]): m for m in doc["models"]}


def test_creates_provider_and_models_keeping_foreign(tmp_path):
    path = write_config(tmp_path)
    stats = run(path, [model("gemini-2.5-flash"), model("claude-sonnet-4-5", images=False)])
    assert stats["changed"] and stats["added"] == 2

    text = path.read_text(encoding="utf-8")
    assert "# MaiBot model config" in text and "# foreign provider" in text
    doc = tomlkit.parse(text)
    providers = {p["name"]: p for p in doc["api_providers"]}
    assert providers["OpenAI"]["client_type"] == "openai"
    agy = providers["Antigravity"]
    assert agy["client_type"] == "antigravity"
    assert agy["base_url"] == "https://agy.test"

    models = models_by_name(path)
    assert set(models) == {"gpt4o", "agy-gemini-2.5-flash", "agy-claude-sonnet-4-5"}
    assert models["agy-gemini-2.5-flash"]["visual"] is True
    assert models["agy-claude-sonnet-4-5"]["visual"] is False
    assert models["agy-gemini-2.5-flash"]["model_identifier"] == "gemini-2.5-flash"
    assert list(doc["model_task_config"]["replyer"]["model_list"]) == ["gpt4o"]

    backups = list((path.parent / "old").glob("model_config_agy_*.toml"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == BASE_TOML
    assert not list(path.parent.glob("*.tmp-*"))


def test_second_identical_run_has_no_changes(tmp_path):
    text = BASE_TOML.replace(
        "[model_task_config", '[[models]]\nmodel_identifier = "o1"\nname = "o1"\napi_provider = "OpenAI"\n\n[model_task_config'
    )
    path = write_config(tmp_path, text)
    assert run(path, [model("gemini-2.5-flash")])["changed"]
    after_first = path.read_text(encoding="utf-8")
    for _ in range(3):
        again = run(path, [model("gemini-2.5-flash")])
        assert not again["changed"]
        assert again["reason"] == "沒有變更"
    # file untouched and no extra backups / blank lines accumulate
    assert path.read_text(encoding="utf-8") == after_first
    assert "\n\n\n" not in after_first
    assert len(list((path.parent / "old").glob("*.toml"))) == 1


def test_preserves_user_extra_params_on_resync(tmp_path):
    path = write_config(tmp_path)
    run(path, [model("gemini-2.5-flash")])
    text = path.read_text(encoding="utf-8").replace(
        "extra_params = {}", 'extra_params = {thinking_level = "high"}'
    )
    text = text.replace("price_in = 0.0", "price_in = 1.5")
    path.write_text(text, encoding="utf-8")

    stats = run(path, [model("gemini-2.5-flash", images=False), model("gemini-3-pro")])
    assert stats["changed"] and stats["added"] == 1
    entry = models_by_name(path)["agy-gemini-2.5-flash"]
    assert entry["extra_params"]["thinking_level"] == "high"
    assert entry["price_in"] == 1.5
    assert entry["visual"] is False  # refreshed from the model list


def test_removes_stale_but_keeps_referenced(tmp_path):
    path = write_config(tmp_path)
    run(path, [model("gemini-a"), model("gemini-b"), model("gemini-c")])
    text = path.read_text(encoding="utf-8").replace('model_list = ["gpt4o"]', 'model_list = ["gpt4o", "agy-gemini-b"]')
    path.write_text(text, encoding="utf-8")

    stats = run(path, [model("gemini-c")])
    assert stats["changed"]
    assert stats["removed"] == 1
    assert stats["kept"] == 1
    assert set(models_by_name(path)) == {"gpt4o", "agy-gemini-b", "agy-gemini-c"}


def test_refuses_same_name_provider_with_other_client_type(tmp_path):
    path = write_config(tmp_path)
    stats = run(path, [model("gemini-2.5-flash")], provider_name="OpenAI")
    assert not stats["changed"]
    assert "client_type" in stats["reason"]
    assert path.read_text(encoding="utf-8") == BASE_TOML


def test_skips_name_clash_with_foreign_model(tmp_path):
    path = write_config(tmp_path)
    stats = run(path, [model("4o")], prefix="gpt")
    assert stats["skipped"] == ["gpt4o"]
    assert models_by_name(path)["gpt4o"]["api_provider"] == "OpenAI"


def test_missing_file_and_bad_toml(tmp_path):
    missing = run(tmp_path / "nope.toml", [model("gemini-a")])
    assert not missing["changed"] and "找不到" in missing["reason"]
    bad = write_config(tmp_path, "this is = = not toml")
    assert "格式錯誤" in run(bad, [model("gemini-a")])["reason"]


def test_find_model_config_walks_up(tmp_path):
    root = tmp_path / "MaiBot"
    data_dir = root / "data" / "plugins" / "agy"
    data_dir.mkdir(parents=True)
    config = root / "config"
    config.mkdir()
    (config / "model_config.toml").write_text("", encoding="utf-8")
    # bot_config.toml missing -> not recognized as a MaiBot config dir
    assert sync.find_model_config(data_dir) is None
    (config / "bot_config.toml").write_text("", encoding="utf-8")
    assert sync.find_model_config(data_dir) == (config / "model_config.toml").resolve()


def test_find_model_config_override(tmp_path):
    target = tmp_path / "custom.toml"
    assert sync.find_model_config(tmp_path, str(target)) is None
    target.write_text("", encoding="utf-8")
    assert sync.find_model_config(tmp_path, str(target)) == target


def test_select_models_and_describe():
    models = [model("a"), model("b")]
    assert sync.select_models(models, []) == models
    assert [m.model_id for m in sync.select_models(models, ["b", " "])] == ["b"]
    assert "新增 2" in sync.describe_sync({"changed": True, "added": 2, "removed": 0})
    assert "沒有變更" in sync.describe_sync({"changed": False, "reason": "沒有變更"})
