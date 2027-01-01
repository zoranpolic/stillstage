import pytest


@pytest.fixture(autouse=True)
def _stable_mock_weights(request, monkeypatch, tmp_path_factory):
    """Mocked cutout models have no weight files; give each model name one stable stand-in file.

    Real runs locate weights through rembg and never reuse layers prepared without one. Tests that
    exercise that lookup opt out with @pytest.mark.real_weight_lookup.
    """
    if request.node.get_closest_marker('real_weight_lookup'):
        return
    from stillstage import prep
    home = tmp_path_factory.getbasetemp() / 'stand-in-weights'
    home.mkdir(exist_ok=True)

    def lookup(name):
        path = home / (name + '.onnx')
        if not path.exists():
            path.write_bytes(name.encode())
        return str(path)
    monkeypatch.setattr(prep, '_existing_weight_path', lookup)

