"""Public synthetic fixtures for conservative camera-only fallback."""
import json
import numpy as np
import pytest
from PIL import Image
from stillstage.risk import alpha_risk, risk_decision, stage_original_scene


def test_clear_opaque_shape():
    a = np.array([[0, 255], [255, 8]], dtype=np.uint8)
    stats = alpha_risk(a, a > 8)
    assert stats['foreground_pixels'] == stats['kept_pixels'] == 2
    assert stats['semi_pixels'] == stats['dropped_pixels'] == 0
    assert not risk_decision(stats)['fallback']


def test_furry_alpha_is_conservative():
    a = np.array([[255, 128], [128, 255]], dtype=np.uint8)
    stats = alpha_risk(a, np.ones_like(a))
    assert stats['semi_fraction'] == .5
    assert risk_decision(stats)['fallback']
    assert 'high_semitransparency' in risk_decision(stats)['reasons']


def test_dropped_fragments_and_exclusions():
    a = np.full((2, 5), 255, dtype=np.uint8)
    kept = np.ones_like(a)
    kept[0, 0] = 0
    stats = alpha_risk(a, kept)
    assert stats['dropped_mass_fraction'] == .1
    assert risk_decision(stats)['fallback']
    # The caller zeros exclusions before collecting risk; they incur no penalty.
    a[0, 0] = 0
    assert alpha_risk(a, kept)['dropped_mass_fraction'] == 0
    assert not risk_decision(alpha_risk(a, kept))['fallback']


def test_alpha_boundaries_and_no_mutation():
    a = np.array([[8, 9, 246, 247, 255]], dtype=np.uint8)
    before = a.copy()
    stats = alpha_risk(a, np.ones_like(a))
    assert stats['semi_pixels'] == 2
    assert stats['foreground_pixels'] == 4
    np.testing.assert_array_equal(a, before)


@pytest.mark.parametrize('stats', [None, {}, {'available': False},
    alpha_risk(np.zeros((2, 2)), np.zeros((2, 2))),
    {'available': True, 'foreground_pixels': 1, 'semi_fraction': float('nan'), 'dropped_mass_fraction': 0}])
def test_unknown_is_conservative(stats):
    result = risk_decision(stats)
    assert result['fallback'] and result['unknown'] and result['score'] == 1


def test_forced_disabled_and_smear():
    stats = alpha_risk(np.full((2, 2), 255), np.ones((2, 2)))
    assert risk_decision(stats, True)['fallback']
    assert risk_decision(stats, smear=True)['fallback']
    assert not risk_decision(None, False, smear=True)['fallback']


@pytest.mark.parametrize('safe', ['yes', None, 0, 1, [], {}])
def test_invalid_safe_rejected(safe):
    with pytest.raises(ValueError):
        risk_decision(None, safe)


@pytest.mark.parametrize('a,k', [(np.zeros((2, 2)), np.zeros((2, 3))),
    (np.array([[-1]]), np.ones((1, 1))), (np.array([[256]]), np.ones((1, 1))),
    (np.array([[float('nan')]]), np.ones((1, 1)))])
def test_invalid_alpha_rejected(a, k):
    with pytest.raises(ValueError):
        alpha_risk(a, k)


def test_stage_preserves_pixels_and_framing_without_mutation(tmp_path):
    pixels = np.random.default_rng(7).integers(0, 256, (11, 13, 4), dtype=np.uint8)
    src = tmp_path / 'synthetic.png'
    Image.fromarray(pixels).save(src)
    scene = {'actors': [{'bbox': [1, 2, 3, 4], 'prop': False}], 'risk': {'score': 1}}
    output = tmp_path / 'camera'
    result = stage_original_scene(src, scene, output)
    np.testing.assert_array_equal(np.array(Image.open(output / 'plate.png')), pixels)
    assert result['actors'] == []
    assert result['framing_actors'] == scene['actors']
    assert result['W'] == 13 and result['H'] == 11
    assert json.loads((output / 'scene.json').read_text()) == result
    result['framing_actors'][0]['bbox'][0] = 9
    assert scene['actors'][0]['bbox'][0] == 1
    with pytest.raises(FileExistsError):
        stage_original_scene(src, scene, output)
    np.testing.assert_array_equal(np.array(Image.open(output / 'plate.png')), pixels)


def test_stage_refuses_even_empty_existing_directory(tmp_path):
    src = tmp_path / 'synthetic.png'
    Image.new('RGB', (3, 3)).save(src)
    output = tmp_path / 'existing'
    output.mkdir()
    with pytest.raises(FileExistsError):
        stage_original_scene(src, {}, output)
    assert list(output.iterdir()) == []


def test_thresholds_are_inclusive_and_policy_configurable(monkeypatch):
    from stillstage import risk
    stats = {'available': True, 'foreground_pixels': 100,
             'semi_fraction': .35, 'dropped_mass_fraction': 0}
    assert risk.risk_decision(stats)['fallback']
    stats.update(semi_fraction=0, dropped_mass_fraction=.08)
    assert risk.risk_decision(stats)['fallback']
    monkeypatch.setattr(risk, 'DROPPED_MASS_THRESHOLD', .1)
    decision = risk.risk_decision(stats)
    assert not decision['fallback']
    assert decision['score'] == pytest.approx(.8)


def test_stage_preserves_existing_framing_actors(tmp_path):
    src = tmp_path / 'synthetic.png'
    Image.new('RGB', (3, 3), (12, 24, 48)).save(src)
    scene = {'actors': [], 'framing_actors': [{'bbox': [0, 0, 2, 2]}]}
    result = stage_original_scene(src, scene, tmp_path / 'camera')
    assert result['framing_actors'] == scene['framing_actors']


def test_legacy_pixel_fraction_adapter_and_metric_basis():
    decision = risk_decision({'soft_fraction': .1, 'dropped_fraction': .09})
    assert decision['fallback'] and not decision['unknown']
    assert decision['metric_basis'] == 'foreground_pixel_fractions'
    assert 'dropped_foreground_pixels' in decision['reasons']
    assert 'dropped_foreground_mass' not in decision['reasons']
    clear = risk_decision({'soft_fraction': 0, 'dropped_fraction': 0})
    assert not clear['fallback'] and clear['score'] == 0
    furry = risk_decision({'soft_fraction': .35, 'dropped_fraction': 0})
    assert furry['fallback'] and 'high_semitransparency' in furry['reasons']


@pytest.mark.parametrize('stats', [
    {'soft_fraction': -.1, 'dropped_fraction': 0},
    {'soft_fraction': 0, 'dropped_fraction': 1.1},
    {'soft_fraction': float('nan'), 'dropped_fraction': 0},
    {'soft_fraction': 0, 'dropped_fraction': float('inf')},
    {'soft_fraction': 0}, {'dropped_fraction': 0},
    {'available': False, 'soft_fraction': 0, 'dropped_fraction': 0},
])
def test_legacy_adapter_invalid_is_unknown(stats):
    decision = risk_decision(stats)
    assert decision['fallback'] and decision['unknown']
    assert decision['metric_basis'] == 'foreground_pixel_fractions'


def test_alpha_schema_keeps_mass_basis_and_precedence():
    stats = alpha_risk(np.full((2, 2), 255), np.ones((2, 2)))
    assert risk_decision(stats)['metric_basis'] == 'alpha_mass'
    stats.update(soft_fraction=1, dropped_fraction=1)
    assert not risk_decision(stats)['fallback']
    stats['semi_fraction'] = None
    assert risk_decision(stats)['unknown']
