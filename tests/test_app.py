"""Tests for application-level simulation controls."""

import numpy as np


def test_pause_toggle_stops_physics_and_resume_restarts_it():
    from ar_fluid.app import Application

    app = Application()

    class SolverSpy:
        def __init__(self):
            self.gravity_calls = 0
            self.step_calls = 0

        def set_gravity(self, *args):
            self.gravity_calls += 1

        def step(self):
            self.step_calls += 1

    app._solver = SolverSpy()
    app.toggle_pause()
    app._update_physics()

    assert app.is_paused is True
    assert app._solver.gravity_calls == 0
    assert app._solver.step_calls == 0

    app.toggle_pause()
    app._update_physics()

    assert app.is_paused is False
    assert app._solver.gravity_calls == 1
    assert app._solver.step_calls == 1


def test_reset_resumes_paused_simulation():
    from ar_fluid.app import Application

    app = Application()

    class SolverSpy:
        def reset(self):
            self.reset_called = True

    app._solver = SolverSpy()
    app.is_paused = True
    app.reset()

    assert app.is_paused is False
    assert app._solver.reset_called is True


def test_paused_status_is_displayed(monkeypatch):
    from ar_fluid.rendering import ui_overlay

    drawn_text = []
    monkeypatch.setattr(
        ui_overlay.cv2,
        "putText",
        lambda frame, text, *args: drawn_text.append(text),
    )

    overlay = ui_overlay.UIOverlay()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    overlay.draw_status(frame, "", num_hands=0, is_paused=True)

    assert drawn_text == ["PAUSED | Press P to resume"]
