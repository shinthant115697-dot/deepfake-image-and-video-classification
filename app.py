import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import cv2
import timm
import io
import os
import torchvision.transforms as transforms
import tempfile
from torchvision import transforms as tv_transforms  # alias to avoid confusion

# --- Model & Device Setup ---
if torch.backends.mps.is_available():
    device = torch.device("mps")
    st.write("Using MPS (Metal Performance Shaders) for Mac")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    st.write("Using CUDA")
else:
    device = torch.device("cpu")
    st.write("Using CPU")

# Define the model architecture
# Select architecture to match your checkpoint (ConvNeXt recommended)
num_classes = 2 # Real/Fake

# Sidebar: model selection and checkpoint toggle
st.sidebar.header("Model settings")
model_name = st.sidebar.selectbox(
    "Model architecture",
    ["convnext_tiny", "convnext_base", "efficientnet_b0"],
    index=1,
)
use_checkpoint_weights = st.sidebar.checkbox("Use checkpoint weights", value=True)
use_custom_head = False
if model_name.startswith('convnext'):
    use_custom_head = st.sidebar.checkbox("Use ConvNeXt custom MLP head (as trained)", value=True)

class DeepfakeConvNeXt(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int = 2, dropout_rate: float = 0.3, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        n_features = getattr(self.backbone, 'num_features', None)
        if n_features is None:
            # Fallback for timm API differences
            n_features = self.backbone.get_classifier().in_features
        self.head = nn.Sequential(
            nn.Linear(n_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )
    def forward(self, x):
        feats = self.backbone(x)
        return self.head(feats)

# Build model; if not using checkpoint, enable pretrained weights for a stronger baseline
if model_name.startswith('convnext') and use_custom_head:
    # Use the same backbone family you trained with; convnext_base aligns with convnext_base_in22ft1k features
    backbone_for_features = model_name  # timm will map to the correct variant family
    model = DeepfakeConvNeXt(backbone_for_features, num_classes=num_classes, dropout_rate=0.3, pretrained=not use_checkpoint_weights)
else:
    model = timm.create_model(model_name, pretrained=not use_checkpoint_weights, num_classes=num_classes)

# Load the trained model weights
try:
    model_path = 'best_deepfake_model.pth'
    if use_checkpoint_weights:
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)

            # Figure out which key holds the state dict
            state_dict = None
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    # Sometimes the checkpoint is directly the state dict
                    # Heuristic: all values should be tensors
                    if all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
                        state_dict = checkpoint

            if state_dict is None:
                raise RuntimeError("Checkpoint does not contain a recognizable state_dict. Expected keys: 'model_state_dict' or 'state_dict'.")

            # Strip common unwanted prefixes (e.g., from DataParallel or wrapped models)
            cleaned_state_dict = {}
            for key, value in state_dict.items():
                new_key = key
                if new_key.startswith('module.'):
                    new_key = new_key[len('module.'):]
                if new_key.startswith('model.'):
                    new_key = new_key[len('model.'):]
                cleaned_state_dict[new_key] = value

            # Load with strict=False to tolerate minor naming/layout differences
            # If checkpoint was trained with a feature extractor + custom head,
            # try loading strictly into matching keys and ignore the rest
            incompatible = model.load_state_dict(cleaned_state_dict, strict=False)

            # If many keys are missing (e.g., you trained with num_classes=0 features + MLP head),
            # try to map backbone keys for ConvNeXt checkpoints commonly named 'backbone.'
            if len(getattr(incompatible, 'missing_keys', [])) > 100 and any(k.startswith('backbone.') for k in cleaned_state_dict.keys()):
                mapped = {}
                for k, v in cleaned_state_dict.items():
                    if k.startswith('backbone.'):
                        mapped[k[len('backbone.'):]] = v
                incompatible = model.load_state_dict(mapped, strict=False)

            model.eval()
            model = model.to(device)

            if getattr(incompatible, 'missing_keys', []) or getattr(incompatible, 'unexpected_keys', []):
                st.warning(
                    f"Loaded with non-strict matching. Missing: {len(incompatible.missing_keys)}, "
                    f"Unexpected: {len(incompatible.unexpected_keys)}"
                )
            else:
                st.success("Model loaded successfully!")
        else:
            st.error(f"Error: Model file '{model_path}' not found. Please ensure the model file is in the same directory.")
            st.stop()
    else:
        # Using pretrained weights only
        model = model.to(device)
        model.eval()
        st.info("Running with pretrained weights (checkpoint disabled).")
except Exception as e:
    err_msg = str(e)
    if "MPS backend out of memory" in err_msg or "out of memory" in err_msg:
        st.warning("MPS out of memory. Falling back to CPU for reliability.")
        try:
            # Attempt fallback to CPU
            if hasattr(torch, 'mps') and hasattr(torch.mps, 'empty_cache'):
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass
            device = torch.device("cpu")
            # Rebuild model on CPU with same settings
            if model_name.startswith('convnext') and 'DeepfakeConvNeXt' in str(type(model)):
                backbone_for_features = model_name
                model = DeepfakeConvNeXt(backbone_for_features, num_classes=num_classes, dropout_rate=0.3, pretrained=False)
            else:
                model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
            # Reload checkpoint on CPU if requested
            model_path = 'best_deepfake_model.pth'
            if use_checkpoint_weights and os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=device)
                state_dict = checkpoint.get('model_state_dict', checkpoint if isinstance(checkpoint, dict) else None)
                cleaned_state_dict = {}
                for key, value in state_dict.items():
                    nk = key
                    if nk.startswith('module.'):
                        nk = nk[len('module.'):]
                    if nk.startswith('model.'):
                        nk = nk[len('model.'):]
                    cleaned_state_dict[nk] = value
                try:
                    model.load_state_dict(cleaned_state_dict, strict=False)
                except Exception:
                    pass
            model = model.to(device)
            model.eval()
            st.success("Model loaded on CPU.")
        except Exception as ee:
            st.error(f"CPU fallback also failed: {ee}")
            st.stop()
    else:
        st.error(f"Failed to load the model. Please check the file and its contents. Error: {e}")
        st.stop()


# --- Grad-CAM Class for Visualization ---
class GradCAM:
    def __init__(self, model, target_layer, device):
        self.model = model
        self.target_layer = target_layer
        self.device = device
        self.model.eval()

        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, input_tensor, class_idx=None):
        # Ensure tensor is on the correct device
        input_tensor = input_tensor.to(self.device)
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1)
        else:
            # Support integer class index by converting to tensor shape [N]
            if isinstance(class_idx, int):
                class_idx = torch.tensor([class_idx], device=self.device)
        
        one_hot_output = torch.zeros(output.shape, device=self.device)
        one_hot_output.scatter_(1, class_idx.unsqueeze(1), 1)

        self.model.zero_grad()
        output.backward(gradient=one_hot_output, retain_graph=True)
        
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        activations = self.activations.detach()

        for i in range(pooled_gradients.shape[0]):
            activations[:, i, :, :] *= pooled_gradients[i]

        heatmap = torch.mean(activations, dim=1).squeeze()
        heatmap = torch.relu(heatmap)
        heatmap /= torch.max(heatmap)
        return heatmap, class_idx.item()

# --- Image Preprocessing ---
def get_transform():
    # Match training preprocessing (Resize to 224 and normalize)
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
# --- Optional Face Detection (Haar) ---
@st.cache_resource
def get_haar_cascade():
    try:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        return cv2.CascadeClassifier(path)
    except Exception:
        return None

def extract_face_np(rgb_image_np, cascade):
    if cascade is None:
        return None
    gray = cv2.cvtColor(rgb_image_np, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face = rgb_image_np[y:y+h, x:x+w]
    return face


def preprocess_image(image):
    transform = get_transform()
    tensor_image = transform(image)
    return tensor_image.unsqueeze(0)

def visualize_cam(heatmap, original_image):
    heatmap = heatmap.cpu().numpy()
    heatmap = np.uint8(255 * heatmap)
    
    # Resize heatmap to match image size
    image_cv = np.array(original_image)
    if image_cv.shape[-1] == 4:  # Handle PNG with alpha channel
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGBA2RGB)
    
    heatmap_resized = cv2.resize(heatmap, (image_cv.shape[1], image_cv.shape[0]))
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    
    # Superimpose heatmap on original image
    superimposed_img = heatmap_colored * 0.4 + image_cv
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return Image.fromarray(superimposed_img)

# --- Streamlit UI ---
st.title("Deepfake Detection")
st.markdown("Choose an input type and upload media to predict if it is real or a deepfake.")

# Global prediction settings
st.sidebar.header("Prediction settings")
temperature = st.sidebar.slider("Softmax temperature", 0.5, 3.0, 1.0, 0.1)
real_class_index = st.sidebar.selectbox("Which class index is REAL in your checkpoint?", [0, 1], index=0)
decision_threshold = st.sidebar.slider("Decision threshold for Deepfake prob", 0.3, 0.7, 0.5, 0.01)
top_k = st.sidebar.slider("Top-k frames (for Top-k aggregate)", 1, 50, 10)

mode = st.radio("Input type", ["Image", "Video"], horizontal=True)

if mode == "Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"], key="image_uploader")

if mode == "Image" and uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Optional face detection
    cascade = get_haar_cascade() if st.toggle("Detect face (Haar)", value=True) else None
    if cascade is not None:
        face_np = extract_face_np(np.array(image), cascade)
        if face_np is None:
            st.warning("No face detected. Using full image.")
            tensor_image = preprocess_image(image)
        else:
            face_pil = Image.fromarray(face_np)
            tensor_image = preprocess_image(face_pil)
    else:
        tensor_image = preprocess_image(image)

    with torch.no_grad():
        output = model(tensor_image.to(device))
        probabilities = torch.nn.functional.softmax(output / temperature, dim=1)
        pred_class_idx = probabilities.argmax(dim=1).item()
        confidence = probabilities[0, pred_class_idx].item()
    
    # Determine the label
    # Respect class mapping and threshold
    deepfake_class_index = 1 - real_class_index
    deepfake_prob = float(probabilities[0, deepfake_class_index].item())
    label = "Deepfake" if deepfake_prob >= decision_threshold else "Real"
    
    st.write("---")
    st.subheader("Prediction")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric(label="Predicted Class", value=label)
    with col2:
        st.metric(label="Confidence", value=f"{confidence:.2%}")

    # Generate and display Grad-CAM visualization
    st.subheader("Model Attention (Grad-CAM)")
    with st.spinner('Generating Grad-CAM visualization...'):
        # Find a convolutional layer suitable for Grad-CAM, architecture-aware
        target_layer = None
        if model_name.startswith('convnext'):
            # ConvNeXt: use the last block's depthwise conv
            try:
                target_layer = list(model.stages.children())[-1][-1].dwconv
            except Exception:
                target_layer = None
        if target_layer is None:
            target_layer = getattr(model, 'conv_head', None)
        if target_layer is None:
            # Fallback: search the model for the last Conv2d layer
            conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
            target_layer = conv_layers[-1] if conv_layers else None
        if target_layer is None:
            st.warning('Could not find a convolutional layer for Grad-CAM.')
            target_layer = model
        
        # Use the same device as the model to avoid mismatch (e.g., MPS)
        gradcam_device = device
        
        gradcam = GradCAM(model, target_layer, gradcam_device)
        tensor_for_gradcam = preprocess_image(image).to(gradcam_device)
        
        try:
            heatmap, pred_idx = gradcam.generate(tensor_for_gradcam, class_idx=pred_class_idx)
            cam_image = visualize_cam(heatmap, image)
            st.image(cam_image, caption="Where the model looked", use_container_width=True)
            st.info("The brighter areas indicate the regions the model focused on to make its prediction.")
        except Exception as e:
            st.warning("Could not generate Grad-CAM visualization for this image. The model attention mechanism might not be compatible with the current device or image format.")
            st.warning(f"Error details: {e}")

# --- Video workflow ---
if mode == "Video":
    video_file = st.file_uploader("Choose a video...", type=["mp4", "mov", "avi", "mkv"], key="video_uploader")
    if video_file is not None:
        # Save uploaded video to a temp file for OpenCV
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
            tmp.write(video_file.read())
            temp_video_path = tmp.name

        st.video(temp_video_path)

        # Settings
        frame_step = st.slider("Frame sampling step", 1, 60, 30)
        max_frames = st.slider("Max frames to analyze", 5, 200, 20)
        blur_threshold = st.slider("Blur threshold (Laplacian variance) — 0 disables", 0, 300, 0)
        aggregation = st.selectbox(
            "Aggregation method",
            ["Average logits", "Average probabilities", "Majority vote", "Top-k logits average"],
            index=0,
        )
        use_face_detect = st.toggle("Detect face per frame (Haar)", value=True)

        # Extract frames
        cap = cv2.VideoCapture(temp_video_path)
        frames = []
        frame_indices = []
        idx = 0
        while cap.isOpened() and len(frames) < max_frames:
            ret = cap.grab()
            if not ret:
                break
            if idx % frame_step == 0:
                ret2, frame = cap.retrieve()
                if not ret2:
                    break
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if use_face_detect:
                    cascade = get_haar_cascade()
                    face_np = extract_face_np(frame_rgb, cascade)
                    if face_np is None:
                        continue
                    frames.append(Image.fromarray(face_np))
                else:
                    frames.append(Image.fromarray(frame_rgb))
                frame_indices.append(idx)
            idx += 1
        cap.release()

        # Optional: filter out blurry frames
        if blur_threshold > 0 and len(frames) > 0:
            filtered_frames = []
            filtered_indices = []
            for f_img, f_idx in zip(frames, frame_indices):
                gray = cv2.cvtColor(np.array(f_img), cv2.COLOR_RGB2GRAY)
                variance = cv2.Laplacian(gray, cv2.CV_64F).var()
                if variance >= blur_threshold:
                    filtered_frames.append(f_img)
                    filtered_indices.append(f_idx)
            frames, frame_indices = filtered_frames, filtered_indices

        if len(frames) == 0:
            st.warning("No frames extracted from the video.")
        else:
            # Batch predict in small chunks to save memory
            tensors = [preprocess_image(img) for img in frames]
            logits_list = []
            with torch.no_grad():
                for i in range(0, len(tensors), 16):
                    batch = torch.cat(tensors[i:i+16], dim=0).to(device)
                    logits_list.append(model(batch).cpu())
            logits = torch.cat(logits_list, dim=0)
            logits_t = logits / temperature
            probs_all = torch.nn.functional.softmax(logits_t, dim=1)

            if aggregation == "Average logits":
                agg_logits = logits_t.mean(dim=0, keepdim=True)
                probs = torch.nn.functional.softmax(agg_logits, dim=1).squeeze(0)
                pred_class_idx = int(probs.argmax().item())
                confidence = float(probs[pred_class_idx].item())
            elif aggregation == "Average probabilities":
                probs = probs_all.mean(dim=0)
                pred_class_idx = int(probs.argmax().item())
                confidence = float(probs[pred_class_idx].item())
            elif aggregation == "Majority vote":
                votes = probs_all.argmax(dim=1)
                counts = torch.bincount(votes, minlength=2)
                pred_class_idx = int(counts.argmax().item())
                confidence = float((counts[pred_class_idx] / votes.numel()).item())
            else:  # Top-k logits average
                max_probs, _ = probs_all.max(dim=1)
                k = min(top_k, max_probs.numel())
                topk_indices = torch.topk(max_probs, k).indices
                agg_logits = logits_t[topk_indices].mean(dim=0, keepdim=True)
                probs = torch.nn.functional.softmax(agg_logits, dim=1).squeeze(0)
                pred_class_idx = int(probs.argmax().item())
                confidence = float(probs[pred_class_idx].item())

            label = "Real" if pred_class_idx == 0 else "Deepfake"
            st.write("---")
            st.subheader("Prediction (video)")
            col1, col2 = st.columns(2)
            with col1:
                # Recompute label using mapping and threshold
                deepfake_class_index = 1 - real_class_index
                label = "Deepfake" if confidence >= decision_threshold and pred_class_idx == deepfake_class_index else (
                    "Real" if pred_class_idx == real_class_index or confidence < decision_threshold else "Deepfake"
                )
                st.metric(label="Predicted Class", value=label)
            with col2:
                st.metric(label="Confidence", value=f"{confidence:.2%}")
            st.caption(f"Frames used: {len(frames)}")

            # Let user choose a frame for Grad-CAM
            st.subheader("Model Attention on a frame (Grad-CAM)")
            frame_choice = st.slider("Select frame index", 0, len(frames)-1, min(len(frames)//2, len(frames)-1))
            chosen_image = frames[frame_choice]
            st.image(chosen_image, caption=f"Selected frame #{frame_indices[frame_choice]}", use_container_width=True)

            # Grad-CAM on the chosen frame
            with st.spinner('Generating Grad-CAM visualization...'):
                target_layer = None
                if model_name.startswith('convnext'):
                    try:
                        target_layer = list(model.stages.children())[-1][-1].dwconv
                    except Exception:
                        target_layer = None
                if target_layer is None:
                    target_layer = getattr(model, 'conv_head', None)
                if target_layer is None:
                    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
                    target_layer = conv_layers[-1] if conv_layers else None
                if target_layer is None:
                    st.warning('Could not find a convolutional layer for Grad-CAM.')
                else:
                    gradcam = GradCAM(model, target_layer, device)
                    tensor_for_gradcam = preprocess_image(chosen_image).to(device)
                    try:
                        heatmap, _ = gradcam.generate(tensor_for_gradcam, class_idx=pred_class_idx)
                        cam_image = visualize_cam(heatmap, chosen_image)
                        st.image(cam_image, caption="Where the model looked", use_container_width=True)
                    except Exception as e:
                        st.warning("Could not generate Grad-CAM visualization for this frame.")
                        st.warning(f"Error details: {e}")