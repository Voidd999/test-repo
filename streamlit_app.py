import io
import hashlib
import os
import tempfile
from typing import Dict, List, Optional, Tuple

import streamlit as st
from inference_sdk import InferenceHTTPClient
from PIL import Image, ImageDraw


ROOM_MODEL_ID = "room-segmentation-frntt/1"
DOOR_WINDOW_MODEL_ID = "door-detection-model/2"

ROOM_API_URL = "https://outline.roboflow.com"
DOOR_WINDOW_API_URL = "https://detect.roboflow.com"

SUPPORTED_IMAGE_TYPES = ["png", "jpg", "jpeg", "webp"]


@st.cache_resource
def get_clients(api_key: str) -> Tuple[InferenceHTTPClient, InferenceHTTPClient]:
    room_client = InferenceHTTPClient(api_url=ROOM_API_URL, api_key=api_key)
    door_window_client = InferenceHTTPClient(api_url=DOOR_WINDOW_API_URL, api_key=api_key)
    return room_client, door_window_client


def pil_to_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def save_temp_image(image: Image.Image) -> str:
    temp_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    image.save(temp_file.name)
    temp_file.close()
    return temp_file.name


def safe_box(
    prediction: Dict, image_width: int, image_height: int
) -> Optional[Tuple[int, int, int, int]]:
    try:
        cx = float(prediction["x"])
        cy = float(prediction["y"])
        width = float(prediction["width"])
        height = float(prediction["height"])
    except (KeyError, TypeError, ValueError):
        return None

    if width <= 0 or height <= 0:
        return None

    x1 = max(0, int(cx - width / 2))
    y1 = max(0, int(cy - height / 2))
    x2 = min(image_width, int(cx + width / 2))
    y2 = min(image_height, int(cy + height / 2))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def infer_predictions(
    client: InferenceHTTPClient, model_id: str, image: Image.Image
) -> List[Dict]:
    temp_path = save_temp_image(image)
    try:
        result = client.infer(temp_path, model_id=model_id)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    return result.get("predictions", [])


def draw_predictions(
    image: Image.Image,
    predictions: List[Dict],
    color: str,
    allowed_classes: Optional[List[str]] = None,
) -> Tuple[Image.Image, Dict[str, int], List[Dict]]:
    allowed = {c.lower() for c in allowed_classes} if allowed_classes else None

    output = image.copy().convert("RGB")
    draw = ImageDraw.Draw(output)
    width, height = output.size
    counts: Dict[str, int] = {}
    filtered_predictions: List[Dict] = []

    for pred in predictions:
        pred_class = str(pred.get("class", "")).lower()
        if allowed and pred_class not in allowed:
            continue

        box = safe_box(pred, width, height)
        if box is None:
            continue
        x1, y1, x2, y2 = box

        counts[pred_class] = counts.get(pred_class, 0) + 1
        filtered_predictions.append(pred)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1, max(0, y1 - 14)), pred_class, fill=color)

    return output, counts, filtered_predictions


def run_simple_detection(
    image: Image.Image,
    mode: str,
    room_client: InferenceHTTPClient,
    door_window_client: InferenceHTTPClient,
    color: str,
) -> Tuple[Image.Image, Dict[str, int]]:
    if mode == "Room Detection":
        predictions = infer_predictions(room_client, ROOM_MODEL_ID, image)
        overlay, counts, _ = draw_predictions(image, predictions, color, allowed_classes=["room"])
        return overlay, counts

    if mode == "Doors and Windows Detection":
        predictions = infer_predictions(door_window_client, DOOR_WINDOW_MODEL_ID, image)
        overlay, counts, _ = draw_predictions(
            image, predictions, color, allowed_classes=["door", "window"]
        )
        return overlay, counts

    room_preds = infer_predictions(room_client, ROOM_MODEL_ID, image)
    dw_preds = infer_predictions(door_window_client, DOOR_WINDOW_MODEL_ID, image)

    overlay, room_counts, _ = draw_predictions(image, room_preds, color, allowed_classes=["room"])
    overlay, dw_counts, _ = draw_predictions(
        overlay, dw_preds, color, allowed_classes=["door", "window"]
    )

    combined = dict(room_counts)
    for key, value in dw_counts.items():
        combined[key] = combined.get(key, 0) + value
    return overlay, combined


def run_room_to_door_pipeline(
    image: Image.Image,
    room_client: InferenceHTTPClient,
    door_window_client: InferenceHTTPClient,
    room_color: str,
    door_color: str,
) -> Dict:
    room_predictions = infer_predictions(room_client, ROOM_MODEL_ID, image)
    room_overlay, room_counts, room_preds_filtered = draw_predictions(
        image, room_predictions, room_color, allowed_classes=["room"]
    )

    room_overlay = room_overlay.convert("RGB")
    room_crops_output = []
    width, height = image.size
    total_doors_windows = 0

    for idx, room_pred in enumerate(room_preds_filtered, start=1):
        room_box = safe_box(room_pred, width, height)
        if room_box is None:
            continue
        x1, y1, x2, y2 = room_box
        room_crop = image.crop((x1, y1, x2, y2)).convert("RGB")

        door_predictions = infer_predictions(door_window_client, DOOR_WINDOW_MODEL_ID, room_crop)
        crop_overlay, counts, _ = draw_predictions(
            room_crop, door_predictions, door_color, allowed_classes=["door", "window"]
        )
        room_total = sum(counts.values())
        total_doors_windows += room_total

        room_crops_output.append(
            {
                "room_index": idx,
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                "door_window_counts": counts,
                "total_door_window_detections": room_total,
                "crop_original": room_crop,
                "crop_overlay": crop_overlay,
            }
        )

    return {
        "stage1_overlay": room_overlay,
        "room_counts": room_counts,
        "total_rooms": room_counts.get("room", 0),
        "total_room_crops_processed": len(room_crops_output),
        "total_doors_windows_across_rooms": total_doors_windows,
        "room_results": room_crops_output,
    }


def render_detection_counts(counts: Dict[str, int]) -> None:
    if not counts:
        st.info("No detections for the selected model and filters.")
        return

    st.subheader("Detection Counts")
    metrics_columns = st.columns(min(len(counts), 4))
    for idx, (label, value) in enumerate(sorted(counts.items())):
        metrics_columns[idx % len(metrics_columns)].metric(label=label.title(), value=value)

    st.json(counts)


def main() -> None:
    st.set_page_config(
        page_title="Floor Plan Detection Studio",
        page_icon=None,
        layout="wide",
    )

    st.title("Floor Plan Detection Studio")
    st.caption(
        "Analyze floor plans using room and door/window models with a standard workflow "
        "and a room-to-door pipeline."
    )

    default_key = os.getenv("ROBOFLOW_API_KEY", "")
    api_key = st.sidebar.text_input(
        "Roboflow API Key",
        value=default_key,
        type="password",
        help="Required for model inference. Set ROBOFLOW_API_KEY env var to auto-fill.",
    )
    room_color = st.sidebar.selectbox("Room Box Color", ["red", "green", "blue", "yellow"], index=0)
    door_color = st.sidebar.selectbox(
        "Door/Window Box Color", ["blue", "green", "red", "yellow"], index=0
    )

    if not api_key:
        st.warning("Enter a valid Roboflow API key in the sidebar to run detections.")
        st.stop()

    try:
        room_client, door_window_client = get_clients(api_key)
    except Exception as exc:
        st.error(f"Unable to initialize inference clients: {exc}")
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload Floor Plan Image",
        type=SUPPORTED_IMAGE_TYPES,
        accept_multiple_files=False,
    )
    if uploaded_file is None:
        st.info("Upload a floor plan image to begin.")
        st.stop()

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Failed to read uploaded image: {exc}")
        st.stop()

    uploaded_bytes = uploaded_file.getvalue()
    image_token = hashlib.sha256(uploaded_bytes).hexdigest()
    if st.session_state.get("active_image_token") != image_token:
        st.session_state["active_image_token"] = image_token
        st.session_state.pop("simple_result", None)
        st.session_state.pop("pipeline_result", None)
        st.session_state.pop("selected_room_label", None)

    tab_simple, tab_pipeline = st.tabs(
        ["Simple Detection", "Room-to-Door Pipeline"]
    )

    with tab_simple:
        st.subheader("Single-Stage Detection")
        st.write("Choose one detection mode and run inference directly on the uploaded plan.")
        mode = st.selectbox(
            "Detection Type",
            ["Room Detection", "Doors and Windows Detection", "Combined (Rooms + Doors/Windows)"],
        )
        run_simple = st.button("Run Simple Detection", type="primary")

        if run_simple:
            with st.spinner("Running inference..."):
                try:
                    overlay, counts = run_simple_detection(
                        image=image,
                        mode=mode,
                        room_client=room_client,
                        door_window_client=door_window_client,
                        color=room_color if mode == "Room Detection" else door_color,
                    )
                except Exception as exc:
                    st.error(f"Simple detection failed: {exc}")
                else:
                    st.session_state["simple_result"] = {
                        "overlay": overlay,
                        "counts": counts,
                        "mode": mode,
                        "image_token": image_token,
                    }

        simple_result = st.session_state.get("simple_result")
        if simple_result and simple_result.get("image_token") == image_token:
            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(
                    simple_result["overlay"],
                    caption=f"Result: {simple_result['mode']}",
                    use_container_width=True,
                )
                st.download_button(
                    "Download Annotated Result",
                    data=pil_to_bytes(simple_result["overlay"]),
                    file_name="simple_detection_result.png",
                    mime="image/png",
                )
            with col2:
                render_detection_counts(simple_result["counts"])

    with tab_pipeline:
        st.subheader("Pipeline: Rooms First, Doors/Windows Per Room")
        st.write(
            "Step 1: Detect rooms in the full plan. "
            "Step 2: Crop each detected room and run door/window detection on every crop."
        )
        run_pipeline = st.button("Run Pipeline", type="primary")

        if run_pipeline:
            with st.spinner("Running room-to-door pipeline..."):
                try:
                    pipeline_output = run_room_to_door_pipeline(
                        image=image,
                        room_client=room_client,
                        door_window_client=door_window_client,
                        room_color=room_color,
                        door_color=door_color,
                    )
                except Exception as exc:
                    st.error(f"Pipeline failed: {exc}")
                else:
                    st.session_state["pipeline_result"] = {
                        "data": pipeline_output,
                        "image_token": image_token,
                    }
                    room_results = pipeline_output.get("room_results", [])
                    st.session_state["selected_room_label"] = (
                        f"Room {room_results[0]['room_index']}" if room_results else None
                    )

        pipeline_state = st.session_state.get("pipeline_result")
        if pipeline_state and pipeline_state.get("image_token") == image_token:
            pipeline_output = pipeline_state["data"]
            st.success("Pipeline completed.")
            met1, met2, met3 = st.columns(3)
            met1.metric("Rooms Detected", pipeline_output["total_rooms"])
            met2.metric("Room Crops Processed", pipeline_output["total_room_crops_processed"])
            met3.metric(
                "Doors/Windows Across All Rooms",
                pipeline_output["total_doors_windows_across_rooms"],
            )

            st.image(
                pipeline_output["stage1_overlay"],
                caption="Stage 1 Output: Room Detection",
                use_container_width=True,
            )
            st.download_button(
                "Download Stage 1 Overlay",
                data=pil_to_bytes(pipeline_output["stage1_overlay"]),
                file_name="pipeline_stage1_rooms.png",
                mime="image/png",
            )

            room_results = pipeline_output["room_results"]
            if not room_results:
                st.info("No valid room crops were generated from detections.")
            else:
                st.subheader("Per-Room Results")
                room_labels = [f"Room {item['room_index']}" for item in room_results]
                current_label = st.session_state.get("selected_room_label")
                if current_label not in room_labels:
                    current_label = room_labels[0]
                selected_room_label = st.selectbox(
                    "Select a room crop to inspect",
                    options=room_labels,
                    index=room_labels.index(current_label),
                )
                st.session_state["selected_room_label"] = selected_room_label

                selected_room_index = int(selected_room_label.split(" ")[1])
                selected_room = next(
                    item for item in room_results if item["room_index"] == selected_room_index
                )

                rc1, rc2 = st.columns(2)
                with rc1:
                    st.image(
                        selected_room["crop_original"],
                        caption=f"{selected_room_label} - Original Crop",
                        use_container_width=True,
                    )
                with rc2:
                    st.image(
                        selected_room["crop_overlay"],
                        caption=f"{selected_room_label} - Door/Window Detections",
                        use_container_width=True,
                    )

                st.write("Bounding Box (full image coordinates):")
                st.json(selected_room["bbox"])
                st.write("Detections in this room:")
                st.json(selected_room["door_window_counts"])

                st.download_button(
                    f"Download {selected_room_label} Overlay",
                    data=pil_to_bytes(selected_room["crop_overlay"]),
                    file_name=f"pipeline_{selected_room_label.lower().replace(' ', '_')}.png",
                    mime="image/png",
                )


if __name__ == "__main__":
    main()
