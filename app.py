import hashlib
import os
import tempfile
import time

import cv2
import streamlit as st
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

st.set_page_config(page_title="VideoMind", page_icon="🎬", layout="wide")
st.title("🎬 VideoMind")
st.subheader("AI-Powered Semantic Search Engine for Videos")
st.write("Upload a video and search for relevant visual moments using a natural-language description.")
st.info("Prototype scope: this version ranks sampled frames. It does not yet understand complete action sequences or create separate clips.")


@st.cache_resource(show_spinner="Loading pretrained CLIP model...")
def load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return model, processor, device


def extract_frames(video_bytes, suffix, interval_seconds=1, max_frames=120):
    """Extract sampled RGB frames and their timestamps."""
    temp_path = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            temp.write(video_bytes)
            temp_path = temp.name

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            return [], 0.0, "OpenCV could not open this video."

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not fps or fps <= 0:
            return [], 0.0, "Could not determine the video's frame rate."

        duration = total_frames / fps if total_frames and total_frames > 0 else 0.0
        step = max(1, int(round(fps * interval_seconds)))
        frame_data = []
        frame_number = 0

        while len(frame_data) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_number % step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frame_data.append({"image": Image.fromarray(rgb), "timestamp": frame_number / fps})
            frame_number += 1

        if not frame_data:
            return [], duration, "No frames could be extracted from this video."
        return frame_data, duration, None

    except Exception as exc:
        return [], 0.0, f"Video processing failed: {exc}"
    finally:
        if cap is not None:
            cap.release()
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def normalize_features(features):
    return features / features.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def make_image_embeddings(frame_data, model, processor, device, batch_size=8):
    """Encode sampled frames in CLIP's shared image-text embedding space."""
    if not frame_data:
        return torch.empty((0, model.config.projection_dim), dtype=torch.float32)

    images = [item["image"] for item in frame_data]
    batches = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            inputs = processor(images=batch, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            vision_output = model.vision_model(pixel_values=pixel_values)
            features = model.visual_projection(vision_output.pooler_output)
            batches.append(normalize_features(features).detach().cpu())
    return torch.cat(batches, dim=0)


def search_frames(query, frame_data, image_embeddings, model, processor, device):
    """Rank sampled frames by cosine similarity to a text query."""
    if not query.strip():
        return []

    inputs = processor(text=[query], return_tensors="pt", padding=True, truncation=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        text_output = model.text_model(**inputs)
        text_features = model.text_projection(text_output.pooler_output)
        text_features = normalize_features(text_features).detach().cpu()

    scores = (image_embeddings @ text_features.T).squeeze(-1).numpy()
    results = [
        {"image": item["image"], "timestamp": float(item["timestamp"]), "score": float(score)}
        for item, score in zip(frame_data, scores)
    ]
    results.sort(key=lambda row: row["score"], reverse=True)
    return results


def format_timestamp(seconds):
    minutes = int(seconds // 60)
    remaining_seconds = seconds % 60
    return f"{minutes:02d}:{remaining_seconds:05.2f}"


uploaded = st.file_uploader("1. Upload a video", type=["mp4", "mov", "avi", "mkv"])
query = st.text_input(
    "2. Describe the scene you want to find",
    placeholder="Example: Two people are sitting while another person enters the room",
)

left, right = st.columns(2)
with left:
    interval = st.selectbox(
        "Frame sampling interval",
        options=[1, 2, 3],
        index=0,
        format_func=lambda value: f"Every {value} second(s)",
        help="Smaller intervals inspect more frames but take longer.",
    )
with right:
    top_k = st.slider("Number of results to display", 1, 10, 5)

search_clicked = st.button("🔎 Search Video", type="primary", use_container_width=True)

if uploaded is not None:
    video_bytes = uploaded.getvalue()
    video_hash = hashlib.sha256(video_bytes).hexdigest()
    suffix = os.path.splitext(uploaded.name)[1].lower() or ".mp4"

    with st.expander("Preview uploaded video", expanded=False):
        st.video(video_bytes)

    if search_clicked:
        if not query.strip():
            st.warning("Enter a text query before searching.")
        else:
            try:
                model, processor, device = load_clip()
                cache_key = f"{video_hash}_{interval}"
                cached = st.session_state.get("video_cache")

                if not cached or cached.get("key") != cache_key:
                    with st.spinner("Extracting video frames..."):
                        frames, duration, error = extract_frames(video_bytes, suffix, interval_seconds=interval)
                    if error:
                        st.error(error)
                        st.stop()

                    with st.spinner(f"Creating CLIP embeddings for {len(frames)} sampled frames..."):
                        embeddings = make_image_embeddings(frames, model, processor, device)

                    st.session_state["video_cache"] = {
                        "key": cache_key,
                        "frames": frames,
                        "embeddings": embeddings,
                        "duration": duration,
                    }

                cached = st.session_state["video_cache"]
                start_time = time.perf_counter()
                with st.spinner("Searching for relevant frames..."):
                    results = search_frames(
                        query, cached["frames"], cached["embeddings"], model, processor, device
                    )
                query_latency = time.perf_counter() - start_time

                st.session_state["search_results"] = results
                st.session_state["last_query"] = query
                st.session_state["query_latency"] = query_latency
                st.session_state["last_video_hash"] = video_hash

            except Exception as exc:
                st.error(f"Something went wrong: {exc}")
                st.caption("If this is the first run, check your internet connection because the pretrained CLIP model must be downloaded once.")

    if (
        st.session_state.get("last_video_hash") == video_hash
        and st.session_state.get("search_results") is not None
    ):
        results = st.session_state["search_results"]
        current_query = st.session_state.get("last_query", "")
        latency = st.session_state.get("query_latency", 0.0)
        cached = st.session_state.get("video_cache", {})

        st.success(f"Search complete for: “{current_query}”")
        st.caption(
            f"Frames indexed: {len(cached.get('frames', []))} · "
            f"Video duration: {cached.get('duration', 0.0):.1f} seconds · "
            f"Query ranking time: {latency:.3f} seconds"
        )

        if not results:
            st.info("No results were produced. Try a different text description.")
        else:
            st.subheader("Top matching frames")
            for rank, result in enumerate(results[:top_k], start=1):
                col_image, col_details = st.columns([2, 1])
                with col_image:
                    st.image(
                        result["image"],
                        caption=f"Result {rank} · {format_timestamp(result['timestamp'])}",
                        use_container_width=True,
                    )
                with col_details:
                    st.markdown(f"### Result {rank}")
                    st.write(f"**Timestamp:** {format_timestamp(result['timestamp'])}")
                    st.write(f"**Cosine similarity:** {result['score']:.4f}")
                    st.caption("Similarity is not a probability or an accuracy percentage.")
                    if st.button(
                        f"▶ Play from {format_timestamp(result['timestamp'])}",
                        key=f"play_{video_hash}_{rank}_{result['timestamp']}",
                    ):
                        st.video(video_bytes, start_time=int(result["timestamp"]))
                st.divider()
else:
    st.caption("Upload an MP4, MOV, AVI, or MKV video to begin.")

st.caption("Built with Python, Streamlit, OpenCV, PyTorch, Hugging Face Transformers and CLIP.")

