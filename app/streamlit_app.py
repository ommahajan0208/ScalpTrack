"""ScalpTrack web app: upload a scalp photo and get an explained, honest analysis.

Run from the project root:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hashlib
import html
import time
from pathlib import Path

import engine
import streamlit as st
from analysis_state import current_analysis, invalidate_analysis, make_analysis_key
from condition_info import CONDITIONS, GENERAL_ROUTINE, RED_FLAGS
from PIL import Image, ImageDraw

from scalptrack.io_utils import ROIError, decode_upload, map_roi

# Imported lazily by the app module so the pipeline's capability vocabulary is
# shared with the CLI/export paths without duplicating status logic here.
from scalptrack.pipeline import capability_badges

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="ScalpTrack · Scalp analysis", page_icon="🩺", layout="wide")


# --------------------------------------------------------------------------- helpers


def html_block(markup: str) -> None:
    """Render HTML. Lines are left-stripped so Markdown never treats indented HTML as a code block."""
    st.markdown("\n".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def bullet_list(items, warn: bool = False) -> str:
    cls = "st-list warn" if warn else "st-list"
    return f'<ul class="{cls}">' + "".join(f"<li>{html.escape(i)}</li>" for i in items) + "</ul>"


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


@st.cache_resource(show_spinner=False)
def resources(identity: tuple[str, str | None, str | None]) -> engine.Resources:
    loaded = engine.load_resources()
    if not loaded.model_error and (
        engine.deep.config_hash(loaded.cfg) != identity[0]
        or loaded.model_artifact_sha256 != identity[1]
        or loaded.cfg["deep"]["weights_sha256"] != identity[2]
    ):
        loaded.model_error = "Model assets changed while loading. Please rerun the app."
    return loaded


def clear_analysis() -> None:
    invalidate_analysis(st.session_state)


html_block(f"<style>{(APP_DIR / 'assets' / 'style.css').read_text(encoding='utf-8')}</style>")
RES = resources(engine.resource_identity())

# --------------------------------------------------------------------------- header

html_block("""
<div class="st-topbar">
  <div class="st-brand"><div class="st-mark">S</div>ScalpTrack</div>
  <div class="st-pill">Research preview · not a medical device</div>
</div>
<div class="st-hero">
  <div class="st-eyebrow">Explainable scalp analysis</div>
  <h1>Understand what your scalp<br/>photo is showing.</h1>
  <p>Upload a clear close-up of your scalp. ScalpTrack compares it with ten scalp conditions using a
  pretrained MobileNetV2 network. It first checks that the photo looks like a scalp image, and it tells
  you when it isn't sure. You also get general care guidance and advice on when a dermatologist should
  take a look.</p>
</div>
""")

if RES.model_error:
    clear_analysis()
    html_block(
        f'<div class="st-note alert"><b>The analysis model is not available.</b> {html.escape(RES.model_error)}'
        "<br/>Prepare local weights with <code>python scripts/prepare_weights.py</code>. "
        "With audited data and a saved v2 split, run <code>python scripts/rebuild_deep_bundle.py</code>.</div>"
    )
    st.stop()

def capture_guide() -> None:
    with st.expander("How to take scalp photos", expanded=True):
        st.markdown(
            """
            - **Take 2 or 3 views of the same area.** Start with a wider shot, then take a straight-on
              close-up and an angled close-up if hair hides the area. Use Compare angles to review the photos together.
            - **Use soft, even light.** Keep the scalp visible and in focus. Retake shots with glare,
              deep shadows, or blur.
            - **Repeat your setup.** Use the same camera and lens, skip digital zoom and filters, and
              record your distance for each view so you can repeat it. Move close enough to see
              the scalp clearly while keeping it in focus.
            - **Ordinary uploads need no calibration.** The app shows hair width in pixels.
              Physical measurements require a documented pixel scale.
            """
        )


def compare_angles() -> None:
    st.subheader("Compare angles")
    st.caption("Choose 2 or 3 photos of the same scalp spot. Each photo is analysed separately.")
    photos = st.file_uploader(
        "Photos of the same scalp spot",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        key="angle_uploads",
    )
    if not 2 <= len(photos) <= 3:
        st.session_state.pop("angle_results", None)
        if photos:
            st.warning("Choose 2 or 3 photos to compare.")
        return

    payloads = [photo.getvalue() for photo in photos]
    keys = tuple(
        make_analysis_key(data, None, RES.model_artifact_sha256, RES.preprocessing_version, RES.policy_id)
        for data in payloads
    )
    if len(set(keys)) != len(keys):
        st.session_state.pop("angle_results", None)
        st.warning("Choose different photos of the same spot. The upload contains an identical copy.")
        return

    record = st.session_state.get("angle_results")
    if record and record["keys"] != keys:
        st.session_state.pop("angle_results", None)
        record = None

    if st.button("Analyse angles", type="primary"):
        views = []
        with st.spinner("Analysing each photo..."):
            for data in payloads:
                image = None
                try:
                    image = engine.decode_upload(data)
                    result = engine.analyze(image, RES)["result"]
                    views.append({
                        "preview": image,
                        "classification": result["classification"],
                        "quality_flags": result["quality"]["flags"],
                    })
                except engine.UploadError as exc:
                    views.append({"preview": image, "error": str(exc)})
        record = {"keys": keys, "views": views}
        st.session_state["angle_results"] = record

    if record is None:
        return

    views = record["views"]
    decisions = [
        (cls["verdict"], cls.get("reported_label") if cls["verdict"] == "match" else None)
        for view in views if (cls := view.get("classification")) and cls["verdict"] != "unavailable"
    ]
    if len(decisions) != len(views):
        st.info("Comparison incomplete. Replace any photo that could not be analysed.")
    elif len(set(decisions)) > 1:
        st.warning("Results vary by angle.")
    elif decisions[0][0] == "match":
        st.info("Same research match across views.")
    else:
        st.info("The model abstained across all views.")

    labels = {
        "no_match": "No condition reported",
        "ambiguous": "Several conditions passed their thresholds",
        "ood": "Photo did not pass the similarity check",
        "unavailable": "Classification unavailable",
    }
    for col, view, photo in zip(st.columns(len(views)), views, photos, strict=True):
        with col:
            st.text(photo.name)
            if view["preview"] is not None:
                st.image(view["preview"], width="stretch")
            if "error" in view:
                st.error(view["error"])
                continue
            cls = view["classification"]
            if cls["verdict"] == "match":
                label = cls["reported_label"]
                name = CONDITIONS.get(label, {}).get("name", label.replace("_", " ").title())
                st.write(f"Research match: {name} ({pct(cls['top_score'])})")
            else:
                st.write(labels[cls["verdict"]])
            flags = view["quality_flags"]
            if flags:
                st.warning(", ".join(flag.replace("_", " ") for flag in flags))
            else:
                st.caption("No image-quality flags.")

    st.caption("Agreement is a comparison of research results. It does not confirm a condition or scalp health.")


mode = st.radio("Analysis mode", ["Single photo", "Compare angles"], horizontal=True)
if mode == "Compare angles":
    compare_angles()
    capture_guide()
    st.stop()

st.session_state.pop("angle_results", None)

# --------------------------------------------------------------------------- upload

left, right = st.columns([1.05, 1], gap="large")
with left:
    with st.container(border=True, key="upload_card"):
        html_block("""
        <h3 style="margin:0 0 4px">1 · Upload a scalp photo</h3>
        <div class="sub" style="color:var(--muted);font-size:.88rem;margin-bottom:6px">JPG or PNG, up to 15 MB.
        The photo is processed in memory and is not stored.</div>""")
        upload = st.file_uploader(
            "Scalp photo", type=["jpg", "jpeg", "png", "webp", "bmp"], label_visibility="collapsed",
            key="scalp_upload", on_change=clear_analysis,
        )
        samples = engine.sample_images(RES)
        sample_choice = None
        if samples and upload is None:
            sample_choice = st.selectbox(
                "Or try a sample image from the dataset's held-out test set",
                ["—"] + list(samples),
                help="Images the model never saw during training or model selection.",
                key="scalp_sample", on_change=clear_analysis,
            )
        if upload is not None:
            source_name, source_bytes = upload.name, upload.getvalue()
        elif sample_choice and sample_choice != "—":
            source_name, source_bytes = f"sample · {sample_choice}", samples[sample_choice].read_bytes()
        else:
            source_name, source_bytes = None, None
    capture_guide()

image = None
analysis_key = None
with right:
    if source_bytes is not None:
        try:
            image = engine.decode_upload(source_bytes)
        except engine.UploadError as exc:
            clear_analysis()
            st.session_state.pop('roi_source', None)
            html_block(f'<div class="st-note alert"><b>We could not use this file.</b> {html.escape(str(exc))}</div>')
        if image is not None:
            native = decode_upload(source_bytes, max_side_px=engine.MAX_DECODED_PIXELS)
            h, w = native.shape[:2]
            source_digest = hashlib.sha256(source_bytes).hexdigest()
            if st.session_state.get('roi_source') != source_digest:
                clear_analysis()
                st.session_state['roi_source'] = source_digest
                for name, value in zip(('roi_x0', 'roi_y0', 'roi_x1', 'roi_y1'), (0, 0, w, h)):
                    st.session_state[name] = value
            with st.expander('Optional region of interest (native decoded pixels)'):
                st.caption(f'EXIF-corrected image: {w} x {h} px. Maximum coordinates are exclusive. Default: full image.')
                values = [st.number_input(label, min_value=0, max_value=limit, step=1, key=key,
                                          on_change=clear_analysis)
                          for label, key, limit in [('Left (x0)', 'roi_x0', w), ('Top (y0)', 'roi_y0', h),
                                                    ('Right (x1)', 'roi_x1', w), ('Bottom (y1)', 'roi_y1', h)]]
            try:
                transform = map_roi(native.shape, image.shape, tuple(values))
            except ROIError as exc:
                clear_analysis()
                st.error(str(exc))
                st.stop()
            roi = tuple(transform['normalized_roi_xyxy'])
            analysis_key = make_analysis_key(
                source_bytes, roi, RES.model_artifact_sha256,
                RES.preprocessing_version, RES.policy_id,
            )
            current_analysis(st.session_state, analysis_key)
            # Original coordinates are also provenance: a subpixel change after resizing must not retain old metadata.
            previous_transform = st.session_state.get('roi_transform')
            if previous_transform != transform:
                clear_analysis()
            st.session_state['roi_transform'] = transform
            preview = Image.fromarray(image.copy())
            x0, y0, x1, y1 = roi
            ImageDraw.Draw(preview).rectangle((x0, y0, x1 - 1, y1 - 1), outline='yellow', width=2)
            st.image(preview, caption=f"{source_name} · {image.shape[1]}×{image.shape[0]} px (analysed size); yellow: selected ROI", width="stretch")
            st.caption('Classification and measurements use the selected ROI. MobileNetV2 then resizes the short side to 256 and center crops 224 pixels.')
            if roi != (0, 0, image.shape[1], image.shape[0]):
                st.warning('ROI research mode: existing classification thresholds have not been validated on crops.')
            if st.button("Analyse my scalp", type="primary", width="stretch"):
                steps = [
                    "Checking image quality",
                    "Detecting hair and scalp regions",
                    "Extracting colour, edge and texture features",
                    "Comparing with the trained model",
                ]
                with st.status("Analysing your photo…", expanded=True) as status:
                    for s in steps[:-1]:
                        st.write(f"· {s}")
                    t0 = time.perf_counter()
                    try:
                        value = engine.analyze(image, RES, roi=roi, coordinate_transform=transform)
                        clear_analysis()
                        st.session_state["analysis"] = {"analysis_key": analysis_key, "value": value}
                        st.write(f"· {steps[-1]}")
                        status.update(label=f"Analysis complete in {time.perf_counter() - t0:.1f} s", state="complete", expanded=False)
                    except engine.UploadError as exc:
                        clear_analysis()
                        status.update(label="Analysis failed", state="error")
                        st.error(str(exc))
                    except Exception:  # noqa: BLE001 - never show a stack trace to the user
                        clear_analysis()
                        status.update(label="Analysis failed", state="error")
                        engine.LOGGER.exception("analysis_failed stage=streamlit")
                        st.error("Something went wrong while analysing this image. Please try another photo. Check the local logs for details.")
    else:
        clear_analysis()
        st.session_state.pop('roi_source', None)
        html_block("""
        <div class="st-card" style="min-height: 330px; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center;">
          <div class="st-mark" style="width:56px;height:56px;font-size:1.6rem;margin-bottom:14px;">S</div>
          <h3>Your preview will appear here</h3>
          <div class="sub" style="max-width:340px;">Results take about a second. Nothing is uploaded to a server
          beyond this app, and nothing is saved.</div>
        </div>""")

analysis = current_analysis(st.session_state, analysis_key)
if analysis is None:
    html_block("""
    <div class="st-footer">ScalpTrack is an experimental computer-vision project. It is not a medical device and does not
    provide a diagnosis. Always consult a qualified healthcare professional about health concerns.</div>""")
    st.stop()

# --------------------------------------------------------------------------- results

r = analysis["result"]
cls = r["classification"]
scores: dict = cls["class_scores"]
top_key = cls["predicted_label"]
info = CONDITIONS.get(top_key, {}) if analysis["verdict"] == "match" else {}
verdict = analysis["verdict"]
top = analysis["top_score"]
quality = r["quality"]
condition_threshold = cls.get("condition_threshold", RES.condition_thresholds.get(top_key, RES.threshold))

st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
st.markdown("## 2 · Your results")

ring_color = {"match": "#B83255", "no_match": "#0E7C7B", "ood": "#8A93A5", "unavailable": "#8A93A5", "ambiguous": "#8A93A5"}[verdict]
ring_value = top
deg = int(360 * (ring_value or 0))
if verdict == "ood":
    tag = '<span class="st-tag tag-slate">Photo not recognised</span>'
    title = "The research similarity check rejected this photo"
    body = (
        "Its visual features did not pass the research similarity gate "
        f"(similarity {analysis['similarity']:.2f} against a minimum of {RES.ood_threshold:.2f}). So no condition is "
        "reported. Try a sharp, well-lit close-up of the scalp, with the hair parted so the skin is visible."
    )
elif verdict == "match":
    tag = '<span class="st-tag tag-rose">Potential concern detected</span>'
    title = f"Pattern resembling {html.escape(info.get('name', top_key))}"
    body = (
        f"{html.escape(info.get('summary', ''))} Its match score for this condition is "
        f"<b>{pct(top)}</b>, meeting its class-specific threshold of {pct(condition_threshold)}. "
        "Exactly one class passed the reporting checks. This remains a research result."
    )
elif verdict == "ambiguous":
    tag = '<span class="st-tag tag-slate">Ambiguous research result</span>'
    title = "Several conditions passed their thresholds"
    body = "No single condition is reported. Research candidate set (unranked): " + html.escape(
        ", ".join(sorted(cls.get("accepted_labels", [])))) + ". This result cannot confirm health."
elif verdict == "no_match":
    tag = '<span class="st-tag tag-slate">No condition reported</span>'
    title = "No enabled condition passed its threshold"
    body = "The model abstained. This result cannot confirm health or rule out a condition."

else:
    tag = '<span class="st-tag tag-slate">Classification unavailable</span>'
    title = "Classification could not be completed"
    body = html.escape(cls.get("reason", ""))

html_block(f"""
<div class="st-verdict {verdict}">
  <div class="ring" style="background: conic-gradient({ring_color} {deg}deg, #EFECE5 {deg}deg);"><span>{pct(ring_value)}</span></div>
  <div>{tag}<h2>{title}</h2><p>{body}</p></div>
</div>""")

# Supporting research paths are shown independently from the learned condition
# result.  This keeps segmentation, measurements, depth and ROI detection from
# being read as clinical validation of the classifier.
badges = capability_badges(r)
badge_rows = "".join(
    f'<div class="st-bar"><div class="row"><span>{html.escape(b["capability"])}</span>'
    f'<span><b style="color:var(--ink)">{html.escape(str(b["status"]))}</b> · '
    f'{html.escape(str(b["reason"])[:120])}</span></div></div>'
    for b in badges
)
html_block(f"""
<div class="st-card" style="margin-top:14px">
  <h3>Capabilities used</h3>
  <div class="sub">Classification is the learned inference result. The other entries are supporting research
  capabilities and are not clinically validated.</div>
  {badge_rows}
</div>""")

html_block(f"""
<div class="st-note info"><b>Research reporting.</b> Healthy reporting is disabled.
{html.escape(cls.get('score_semantics', 'Research scores; no validated confidence scale.'))}.
No condition reported does not mean healthy.</div>""")

if quality["flags"]:
    flags = ", ".join(f.replace("_", " ") for f in quality["flags"])
    html_block(f'<div class="st-note warn"><b>Photo quality warning:</b> {html.escape(flags)}. Results may be less reliable. '
               "A sharper, evenly lit close-up gives better results.</div>")
if r["faces"].get("n_faces"):
    html_block('<div class="st-note warn"><b>A face was detected.</b> ScalpTrack works best on close-ups of the scalp. '
               "Whole-head photos are analysed as a whole and may be less reliable.</div>")

hc, sw = r["hair_count"], r["shaft_width"]
width_txt = "—" if sw["median_px"] is None else f"{sw['median_px']:.1f} px"
html_block(f"""
<div class="st-stats">
  <div class="st-stat"><div class="st-label">{'Matched pattern' if verdict == 'match' else 'Result'}</div><div class="v" style="font-size:1.1rem">{html.escape(info.get('name', '—').split(' (')[0])}</div><div class="d">{html.escape(info.get('category', ''))}</div></div>
  <div class="st-stat"><div class="st-label">Pattern match</div><div class="v">{pct(top)}</div><div class="d">{('class threshold ' + pct(condition_threshold)) if verdict == 'match' else 'research score only'}</div></div>
  <div class="st-stat"><div class="st-label">Image quality</div><div class="v">{'Good' if quality['measurement_eligible'] and not quality['flags'] else 'Check'}</div><div class="d">sharpness {quality['laplacian_var']:.0f} (Laplacian var.)</div></div>
  <div class="st-stat"><div class="st-label">Hair crossings</div><div class="v">{hc['value'] if hc['value'] is not None else '—'}</div><div class="d">along the counting line · {html.escape(hc['status'])}</div></div>
</div>""")

tab_overview, tab_measure, tab_plan, tab_outlook, tab_doctor, tab_about = st.tabs(
    ["Overview", "Hair measurements", "Care plan", "What to expect", "When to see a doctor", "About this result"]
)

with tab_overview:
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        signs = bullet_list(info.get("signs", []))
        if info:
            html_block(f"""
        <div class="st-card"><div class="st-label">{html.escape(info.get('category', ''))}</div>
        <h3>{html.escape(info.get('name', top_key))}</h3>
        <p style="color:var(--ink-soft);line-height:1.6">{html.escape(info.get('summary', ''))}</p>
        <div class="st-label" style="margin-top:14px">Typical signs</div>{signs}</div>""")
        else:
            html_block("""<div class="st-card"><h3>No condition reported</h3><p style="color:var(--ink-soft);line-height:1.6">
            There is no condition-specific information for this photo. If you have symptoms, a dermatologist can assess them.</p></div>""")
    with c2:
        bars = "".join(
            f'<div class="st-bar {"top" if i == 0 else ""}"><div class="row"><span>{html.escape(CONDITIONS.get(k, {}).get("name", k).split(" (")[0])}</span>'
            f'<span>{pct(v)}</span></div><div class="track"><div class="fill" style="width:{100 * v:.1f}%"></div></div></div>'
            for i, (k, v) in enumerate(scores.items())
        )
        html_block(f"""<div class="st-card"><h3>Match score for every condition</h3>
        <div class="sub">Research scores for comparison only. Each class has its own enabled flag and threshold.
        Reporting requires an eligible input, the OOD check, and exactly one accepted class.
        Scores are not clinical disease probabilities or validated confidence values.</div>{bars}</div>""")

with tab_measure:
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        st.image(analysis["overlay"], caption="Rose: hair candidates · Cyan: bright flake candidates · Gold: counting line", width="stretch")
    with c2:
        cov = r["coverage"]
        rows = [
            ("Hair crossings on the counting line", hc["value"] if hc["value"] is not None else "unavailable", hc["status"]),
            ("Separate hair-like strands", r["hair_components"]["value"] if r["hair_components"]["value"] is not None else "unavailable", r["hair_components"]["status"]),
            ("Apparent shaft width", width_txt, sw["status"]),
            ("Shaft width in micrometres", "unavailable", sw.get("physical_status", "unavailable")),
            ("Hair-covered area", pct(cov.get("hair_coverage_fraction")), "exploratory"),
            ("Visible scalp area", pct(cov.get("visible_scalp_fraction")), "exploratory"),
            ("Bright flake-candidate area", pct(cov.get("flake_candidate_coverage")), "exploratory"),
        ]
        table = "".join(
            f'<div class="st-bar"><div class="row"><span>{html.escape(a)}</span><span><b style="color:var(--ink)">{html.escape(str(b))}</b> · {html.escape(c)}</span></div></div>'
            for a, b, c in rows
        )
        html_block(f"""<div class="st-card"><h3>Measurements from this photo</h3>
        <div class="sub">Computed automatically from the image in pixels. Without a ruler or calibration in the photo there is no
        physical scale, so these are relative, exploratory values, not clinical measurements.</div>{table}</div>""")
        html_block("""<div class="st-note info"><b>How to read this.</b> "Crossings" counts hair-like strands crossing one line
        drawn across the photo. It is not your total hair count or density. Flake candidates are bright spots, and glare can look
        the same. These values are most useful for comparing photos of the same area taken the same way over time.</div>""")

with tab_plan:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if verdict == "match" and info:
            html_block(f"""<div class="st-card"><div class="st-label">For a pattern like {html.escape(info['name'].split(' (')[0])}</div>
            <h3>Care suggestions</h3>{bullet_list(info['care'])}</div>""")
        else:
            html_block("""<div class="st-card"><h3>Care suggestions</h3><div class="sub">No condition matched, so these are
            general scalp-care basics rather than condition-specific advice.</div>""" + bullet_list(GENERAL_ROUTINE["daily"][:3]) + "</div>")
        html_block(f'<div class="st-card"><h3>Diet & nutrition</h3><div class="sub">General guidance for healthy hair, not a treatment.</div>{bullet_list(GENERAL_ROUTINE["nutrition"])}</div>')
    with c2:
        html_block(f'<div class="st-card"><div class="st-label">Suggested routine</div><h3>Daily</h3>{bullet_list(GENERAL_ROUTINE["daily"])}</div>')
        html_block(f'<div class="st-card"><h3>Weekly</h3>{bullet_list(GENERAL_ROUTINE["weekly"])}</div>')

with tab_outlook:
    expectation = info.get("expectations", "") if verdict == "match" else (
        "Without a matched condition there is no condition-specific outlook. If symptoms are present, a clinician's "
        "assessment is the reliable next step."
    )
    html_block(f"""<div class="st-card"><h3>What you may reasonably expect</h3>
    <div class="sub">Typical courses vary widely between people. Nothing here is a promise of results.</div>
    <div class="st-timeline">
      <div class="st-step"><b>Now</b><span>Start the gentle routine, and stop any product that seems to irritate your scalp.
      Take a baseline photo of the same area, in the same light.</span></div>
      <div class="st-step"><b>Typical course</b><span>{html.escape(expectation)}</span></div>
      <div class="st-step"><b>Every 4–6 weeks</b><span>Re-photograph the same area the same way and compare.
      Re-run this analysis if you find it helpful, but judge change by your symptoms and photos, not by the score alone.</span></div>
      <div class="st-step"><b>If things are not improving</b><span>Stop self-care experiments and book an appointment
      with a dermatologist.</span></div>
    </div></div>""")

with tab_doctor:
    urgency = info.get("urgency", "If symptoms persist") if verdict == "match" else "If you have symptoms"
    advice = info.get("doctor", "") if verdict == "match" else "See a doctor or dermatologist if you have scalp symptoms, whatever this tool says."
    html_block(f"""<div class="st-card"><div class="st-label">Dermatologist visit</div>
    <h3>{html.escape(urgency)}</h3><p style="color:var(--ink-soft);line-height:1.6">{html.escape(advice)}</p></div>""")
    html_block(f'<div class="st-card"><h3>See a doctor promptly if you notice</h3>{bullet_list(RED_FLAGS, warn=True)}</div>')

with tab_about:
    if cls.get('input'):
        st.write('Classification input', cls['input'])
        st.caption(f"Model artifact: {cls.get('model_artifact_sha256')}; policy: {cls.get('policy_id')}; verdict: {verdict}")
    rules = cls.get('reporting_policy', {})
    enabled = [label for label, spec in rules.get('classes', {}).items() if spec.get('enabled')]
    disabled = [label for label, spec in rules.get('classes', {}).items() if not spec.get('enabled')]
    st.write('Enabled classes for this input domain', enabled)
    st.write('Disabled classes for this input domain', disabled)
    st.caption('Copy groups are not verified patients. Selective accuracy requires coverage from the same evaluation set.')
    tm = RES.test_metrics or {}
    html_block(f"""<div class="st-card"><h3>How this result was produced</h3>
    <p style="color:var(--ink-soft);line-height:1.6">Each photo is turned into a 1280-number visual description by a
    MobileNetV2 network pretrained on ImageNet. A classifier trained on the public Kaggle "Hair Diseases" dataset
    then scores {html.escape(str(len(RES.bundle['classes'])))} conditions. The training images were checked for duplicates,
    and copies of the same photo were kept together in one split. Reporting checks input-domain eligibility,
    OOD similarity and class-specific thresholds, then abstains unless exactly one class passes.
    Scores and enabled reporting classes follow the saved policy for this input domain.</p>
    <div class="st-label" style="margin-top:12px">Limitations you should know</div>
    {bullet_list([
        (f"The exposed historical copy-group test benchmark scored {pct(tm.get('accuracy'))} head accuracy. "
         "This is historical regression evidence, not independent confirmation."
         if tm else "Independent performance and coverage must be read from the report bound to this artifact; no accuracy is inferred from model training."),
        "The labels come from the dataset publisher, not from clinical diagnosis, and some conditions look very similar.",
        "Healthy reporting is disabled; the model cannot confirm that a scalp is healthy.",
        "Photos unlike the training images (other lighting, other skin and hair types, whole-head shots) may give unreliable results.",
        "Hair measurements are in pixels. Physical units such as micrometres or hairs per cm² need calibrated imaging.",
        "This is an educational research project, not a medical device. It does not diagnose, and its guidance is general.",
    ], warn=True)}</div>""")

html_block("""
<div class="st-footer">ScalpTrack is an experimental computer-vision project. It is not a medical device, does not provide a
diagnosis and does not replace professional advice. Care suggestions are general information. Always consult a qualified healthcare
professional about any health concern. Photos are processed in memory and are not stored.</div>""")
