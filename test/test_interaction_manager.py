from __future__ import annotations

import pytest

from src.interaction import InteractionManager


def test_starts_active_and_allows_actions():
    manager = InteractionManager()
    assert manager.state == "ACTIVE"
    assert manager.actions_allowed is True


def test_first_confirmed_fist_enters_paused():
    manager = InteractionManager()
    update = manager.update("FIST")
    assert update.state == "PAUSED"
    assert update.actions_allowed is False
    assert update.entered_paused is True
    assert update.entered_active is False


def test_held_fist_toggles_only_once():
    manager = InteractionManager()
    manager.update("FIST")
    for _ in range(20):
        update = manager.update("FIST")
    assert update.state == "PAUSED"
    assert update.entered_paused is False
    assert update.entered_active is False


@pytest.mark.parametrize("release_gesture", ["OPEN", "PINCH", "UNKNOWN", "NO HAND"])
def test_non_fist_rearms_next_fist(release_gesture):
    manager = InteractionManager()
    manager.update("FIST")
    release = manager.update(release_gesture)
    assert release.state == "PAUSED"
    assert release.actions_allowed is False
    resume = manager.update("FIST")
    assert resume.state == "ACTIVE"
    assert resume.actions_allowed is True
    assert resume.entered_active is True


def test_fist_can_resume_while_paused():
    manager = InteractionManager()
    manager.update("FIST")
    manager.update("OPEN")
    update = manager.update("FIST")
    assert update.state == "ACTIVE"
    assert update.actions_allowed is True


def test_transition_flags_are_emitted_only_on_transition_frames():
    manager = InteractionManager()
    assert manager.update("FIST").entered_paused is True
    assert manager.update("FIST").entered_paused is False
    assert manager.update("OPEN").entered_active is False
    assert manager.update("FIST").entered_active is True


def test_reset_restores_initial_state_and_edge_history():
    manager = InteractionManager()
    manager.update("FIST")
    manager.reset()
    assert manager.state == "ACTIVE"
    update = manager.update("FIST")
    assert update.entered_paused is True
