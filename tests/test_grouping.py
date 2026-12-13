from torch import nn

from fisher_diagnostics import auto_group_layers


def test_sequential_modules_form_groups():
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    groups = auto_group_layers(model)
    assert set(groups) == {"0", "2"}
    assert groups["0"] == ["0.weight", "0.bias"]


def test_transformer_blocks_are_grouped_together():
    layer = nn.TransformerEncoderLayer(
        d_model=8, nhead=2, dim_feedforward=16, batch_first=True
    )
    model = nn.TransformerEncoder(layer, num_layers=2)
    groups = auto_group_layers(model)
    assert "layers.0" in groups
    assert "layers.1" in groups
    assert "layers.0.self_attn.in_proj_weight" in groups["layers.0"]
    assert "layers.0.linear2.weight" in groups["layers.0"]


def test_custom_pattern_preserves_prefix_and_has_fallback():
    model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
    groups = auto_group_layers(model, layer_pattern=r"(?:^|\.)\d+\.")
    assert "0" in groups
    assert "1" in groups
