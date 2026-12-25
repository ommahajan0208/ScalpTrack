"""Content identity and real Streamlit uploader/rerender regressions, without pretrained inference."""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.analysis_state import current_analysis, invalidate_analysis, make_analysis_key


def key(content=b"first photo", **overrides):
    args = {
        "roi_xyxy": (0, 0, 128, 128),
        "model_artifact_sha256": "a" * 64,
        "preprocessing_version": "geometry-v1",
        "policy_id": "policy-v1",
        **overrides,
    }
    return make_analysis_key(content, **args)


def test_same_content_has_same_identity_independent_of_filename():
    files = [("old.png", b"same pixels"), ("renamed.png", b"same pixels")]
    assert key(files[0][1]) == key(files[1][1])
    assert key(b"first photo") != key(b"replacement photo")
    assert key(roi_xyxy=[0, 0, 128, 128]) == key()


@pytest.mark.parametrize("change", [
    {"roi_xyxy": (1, 0, 128, 128)},
    {"model_artifact_sha256": "b" * 64},
    {"preprocessing_version": "geometry-v2"},
    {"policy_id": "policy-v2"},
])
def test_inference_change_invalidates_results(change):
    state = {"analysis": {"analysis_key": key(), "value": {"old": True}}, "unrelated": 3}
    assert current_analysis(state, key(**change)) is None
    assert state == {"unrelated": 3}


def test_length_delimited_fields_are_unambiguous():
    assert key(preprocessing_version="ab", policy_id="c") != key(preprocessing_version="a", policy_id="bc")


def test_input_removal_and_legacy_state_are_cleared():
    state = {"analysis": {"analysis_key": key(), "value": {}}, "analysis_key": "old", "analysis_name": "same.png"}
    assert current_analysis(state, None) is None
    assert state == {}
    state = {"analysis": {"result": "legacy format"}, "analysis_name": "same.png"}
    assert current_analysis(state, key()) is None
    assert state == {}
    invalidate_analysis(state)  # callback is idempotent


def test_unrelated_rerun_preserves_current_analysis():
    result = {"result": "current"}
    state = {"analysis": {"analysis_key": key(), "value": result}, "other_widget": True}
    assert current_analysis(state, key()) is result
    assert "analysis" in state


def png_bytes(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return stream.getvalue()


@pytest.fixture
def ui(monkeypatch, cfg, hair_rgb, tmp_path):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from scalptrack.pipeline import analyze_image

    app_dir = Path(__file__).resolve().parents[1] / "app"
    monkeypatch.syspath_prepend(str(app_dir))
    import engine

    st.cache_resource.clear()
    resources = engine.Resources(
        cfg, {"model_id": "same-model-id", "classes": ["psoriasis"]}, 0.05, 0.5, None,
        model_artifact_sha256="a" * 64,
    )
    calls = []
    failure = []

    def analyze(rgb, res, *, roi=None, coordinate_transform=None):
        calls.append(rgb.copy())
        if failure:
            raise failure[0]
        result = analyze_image(rgb, roi, None, cfg, run_faces=False)
        result["classification"].update(
            status="ok", predicted_label="psoriasis", class_scores={"psoriasis": 0.8},
            condition_threshold=0.05, confidence_label="possible match",
        )
        return {"result": result, "verdict": "match", "top_score": 0.8, "p_healthy": 0.0,
                "similarity": 0.9, "overlay": rgb}

    monkeypatch.setattr(engine, "load_resources", lambda: resources)
    monkeypatch.setattr(engine, "resource_identity", lambda: (
        engine.deep.config_hash(cfg), resources.model_artifact_sha256, cfg["deep"]["weights_sha256"],
    ))
    monkeypatch.setattr(engine, "analyze", analyze)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(png_bytes(hair_rgb))
    second.write_bytes(png_bytes(255 - hair_rgb))
    monkeypatch.setattr(engine, "sample_images", lambda _: {"First": first, "Second": second})
    app = AppTest.from_file(str(app_dir / "streamlit_app.py")).run(timeout=30)
    assert not app.exception
    yield app, resources, calls, failure, engine
    st.cache_resource.clear()


def has_results(app):
    assert not app.exception, [node.value for node in app.exception]
    return any("Your results" in node.value for node in app.markdown)


def upload_and_analyze(app, data):
    app.file_uploader(key="scalp_upload").set_value(("same.png", data, "image/png")).run()
    assert not has_results(app)
    app.button[0].click().run()
    assert has_results(app)


def test_native_uploader_replacement_same_filename_never_renders_old_results(ui, hair_rgb):
    app, _, calls, _, _ = ui
    upload_and_analyze(app, png_bytes(hair_rgb))
    old_classification = app.session_state["analysis"]["value"]["result"]["classification"].copy()
    app.run()  # an unrelated rerun retains the current result and does not reanalyze
    assert has_results(app)
    assert len(calls) == 1
    app.file_uploader[0].set_value(("same.png", png_bytes(255 - hair_rgb), "image/png")).run()
    assert not has_results(app)
    assert "analysis" not in app.session_state
    app.button[0].click().run()
    assert has_results(app)
    assert len(calls) == 2
    assert np.array_equal(calls[-1], 255 - hair_rgb)
    # Reanalyzing unchanged input preserves scoring behavior.
    app.file_uploader[0].set_value(("renamed.png", png_bytes(hair_rgb), "image/png")).run()
    app.button[0].click().run()
    assert app.session_state["analysis"]["value"]["result"]["classification"] == old_classification


@pytest.mark.parametrize("replacement", [None, ("same.png", b"corrupt", "image/png")])
def test_removed_or_invalid_upload_clears_results(ui, hair_rgb, replacement):
    app, _, _, _, _ = ui
    upload_and_analyze(app, png_bytes(hair_rgb))
    app.file_uploader[0].set_value(replacement).run()
    assert not has_results(app)
    assert "analysis" not in app.session_state


def test_changed_sample_clears_results(ui):
    app, _, calls, _, _ = ui
    app.selectbox(key="scalp_sample").select("First").run()
    app.button[0].click().run()
    assert has_results(app)
    app.selectbox(key="scalp_sample").select("Second").run()
    assert not has_results(app)
    assert len(calls) == 1


def test_roi_change_invalidates_and_new_content_resets_controls(ui, hair_rgb):
    app, _, calls, _, _ = ui
    upload_and_analyze(app, png_bytes(hair_rgb))
    app.number_input(key='roi_x0').set_value(16).run()
    assert not has_results(app)
    app.button[0].click().run()
    assert app.session_state['analysis']['value']['result']['roi_xyxy'] == [16, 0, 128, 128]
    app.number_input(key='roi_x1').set_value(16).run()
    assert not has_results(app)
    assert app.error
    assert len(calls) == 2
    app.file_uploader[0].set_value(('same.png', png_bytes(255 - hair_rgb), 'image/png')).run()
    assert app.number_input(key='roi_x0').value == 0
    assert app.number_input(key='roi_x1').value == 128
    assert not has_results(app)


@pytest.mark.parametrize("field", ["model_artifact_sha256", "policy_id", "preprocessing_version"])
def test_rerender_rechecks_inference_identity(ui, hair_rgb, field):
    app, resources, _, _, _ = ui
    upload_and_analyze(app, png_bytes(hair_rgb))
    setattr(resources, field, "b" * 64 if field == "model_artifact_sha256" else "changed-v2")
    app.run()
    assert not has_results(app)
    assert "analysis" not in app.session_state


def test_model_replacement_reloads_resources_even_with_same_model_id(ui, hair_rgb, monkeypatch):
    app, resources, _, _, engine = ui
    upload_and_analyze(app, png_bytes(hair_rgb))
    loads = []

    def load():
        loads.append(resources.model_artifact_sha256)
        return resources

    monkeypatch.setattr(engine, "load_resources", load)
    resources.model_artifact_sha256 = "b" * 64
    app.run()
    assert not has_results(app)
    assert loads == ["b" * 64]
    assert resources.bundle["model_id"] == "same-model-id"
    app.run()
    assert loads == ["b" * 64]


@pytest.mark.parametrize("failure_type", ["upload", "unexpected"])
def test_failed_analysis_removes_results_and_legacy_keys(ui, hair_rgb, failure_type):
    app, _, _, failure, engine = ui
    upload_and_analyze(app, png_bytes(hair_rgb))
    app.session_state["analysis_name"] = "legacy.png"
    app.session_state["analysis_key"] = "legacy"
    failure.append(engine.UploadError("Fixture failure") if failure_type == "upload" else RuntimeError("unexpected"))
    app.button[0].click().run()
    assert not has_results(app)
    for name in ("analysis", "analysis_name", "analysis_key"):
        assert name not in app.session_state


@pytest.mark.parametrize('verdict', ['ambiguous', 'no_match', 'ood', 'unavailable'])
def test_abstentions_render_without_condition_specific_information(ui, hair_rgb, verdict):
    from scalptrack.decision_policy import decide, legacy_policy

    app, _, _, _, _ = ui
    upload_and_analyze(app, png_bytes(hair_rgb))
    scores = {'psoriasis': .9, 'contact_dermatitis': .8}
    if verdict == 'no_match':
        scores = dict.fromkeys(scores, .1)
    decision = decide(scores, {'similarity': .1 if verdict == 'ood' else .9},
                      {'eligible': verdict != 'unavailable'}, legacy_policy(dict.fromkeys(scores, .5), .5))
    record = app.session_state['analysis']
    analysis = record['value']
    analysis.update(verdict=decision['verdict'], top_score=decision['top_score'])
    analysis['result']['classification'].update(decision, verdict=verdict, class_scores=scores)
    app.session_state['analysis'] = record
    app.run()
    assert has_results(app)
    rendered = '\n'.join(node.value for node in app.markdown)
    assert 'No condition reported' in rendered
    assert 'Pattern resembling' not in rendered
    assert 'Typical signs' not in rendered
    assert 'strong match' not in rendered
    if verdict == 'ambiguous':
        assert 'Research candidate set (unranked)' in rendered
