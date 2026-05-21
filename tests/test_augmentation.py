"""Tests for fine-defect augmentation hyp generation."""

from pathlib import Path

from app.services.augmentation_service import (
    resolve_augmentation_values,
    prepare_run_hyp,
    BASE_HYP,
)


def test_resolve_augmentation_symmetric_defaults():
    vals = resolve_augmentation_values({})
    assert vals['degrees'] == 180.0
    assert vals['flipud'] == 0.5


def test_resolve_augmentation_fixed_orientation():
    vals = resolve_augmentation_values({
        'part_rotationally_symmetric': False,
        'part_vertically_symmetric': False,
    })
    assert vals['degrees'] == 0.0
    assert vals['flipud'] == 0.0


def test_prepare_run_hyp_writes_degrees_and_flipud(tmp_path):
    if not BASE_HYP.is_file():
        return
    path = prepare_run_hyp(
        tmp_path,
        'test_run',
        {'part_rotationally_symmetric': False, 'part_vertically_symmetric': True},
    )
    assert path is not None
    text = path.read_text(encoding='utf-8')
    assert 'degrees: 0' in text or 'degrees: 0.0' in text
    assert 'flipud: 0.5' in text
