import torch
import torchaudio
import pickle
import torchaudio.transforms as T
import torch.nn.functional as F
import pyaudio
import numpy as np
import random
import time
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import streamlit as st
import wave
from QSH_4 import HierarchicalAttentionNetwork

# Set a fixed random seed to ensure consistency
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Load model and processor
model_path = r"D:/COLLEGE/PROJECT/COMPLETE_PROJECT/MODELS/wav2vec2_model"
processor = Wav2Vec2Processor.from_pretrained(model_path)
speech_model = Wav2Vec2Model.from_pretrained(model_path)

# Load embedding matrix
with open(r"D:\COLLEGE\PROJECT\COMPLETE_PROJECT\DATASET\embedding_matrix.p", "rb") as f:
    embedding_matrix = pickle.load(f)

embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float32)
num_embeddings, embedding_dim = embedding_matrix.shape

device = torch.device("cpu")

# Load the sarcasm/humor detection model
model = HierarchicalAttentionNetwork(embedding_matrix).to(device)
checkpoint_path = r"D:\COLLEGE\PROJECT\COMPLETE_PROJECT\MODEL\Checkpoints\model_checkpoint.pth"
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint, strict=False)
model.eval()

# Define a fixed linear transformation for audio features
linear_layer = torch.nn.Linear(1024, 1)

# Audio recording function
def record_audio(duration=8, sample_rate=16000):
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=1, rate=sample_rate, input=True, frames_per_buffer=1024)
    frames = []
    for _ in range(0, int(sample_rate / 1024 * duration)):
        data = stream.read(1024)
        frames.append(np.frombuffer(data, dtype=np.int16))
    stream.stop_stream()
    stream.close()
    p.terminate()
    audio = np.concatenate(frames, axis=0)
    return torch.tensor(audio, dtype=torch.float32)

# Load an audio file and convert to waveform
def load_audio_file(file_path, sample_rate=16000):
    waveform, _ = torchaudio.load(file_path)
    return waveform.mean(dim=0)

# Detect laughter using energy thresholding
def detect_laughter(audio, sample_rate=16000, threshold=0.02):
    energy = torch.sqrt(torch.mean(audio ** 2))  # Compute RMS energy
    return energy.item() > threshold  # If energy surpasses threshold, assume laughter

# Extract audio features using Wav2Vec2
def extract_audio_features(waveform, sample_rate=16000):
    inputs = processor(waveform, sampling_rate=sample_rate, return_tensors="pt", padding=True)

    with torch.no_grad():
        audio_embeddings = speech_model(**inputs).last_hidden_state  # Shape: [1, seq_len, 1024]

    # Pool to fixed length
    audio_embeddings = F.adaptive_avg_pool1d(audio_embeddings.permute(0, 2, 1), 128)
    audio_embeddings = audio_embeddings.permute(0, 2, 1)  # Now [1, 128, 1024]

    # Apply fixed transformation (avoid reinitialization)
    audio_embeddings = linear_layer(audio_embeddings)  # Now [1, 128, 1]

    # Ensure correct shape: [1, 1, 128]
    return audio_embeddings.permute(0, 2, 1)

# Model prediction function
def predict_sarcasm_humor(audio):
    if detect_laughter(audio):
        return 0.0, 1.0  # Automatically classify as humor if laughter detected
    
    audio_features = extract_audio_features(audio)
    
    # Random text input to match the expected input format (ensuring correct shape)
    text_input = torch.randint(0, num_embeddings, (1, 128), dtype=torch.long)
    empty_text = torch.zeros_like(text_input)

    # Pass through model
    with torch.no_grad():
        sarcasm, humor = model(empty_text, audio_features)

    return sarcasm.item(), humor.item()

# Streamlit UI
st.title("Sarcasm & Humor Detection from Speech")

st.sidebar.title("Options")
option = st.sidebar.radio("Choose an option:", ("Record Audio", "Upload Audio File"))

if option == "Record Audio":
    if st.button("Start Recording"):
        st.write("Recording...")
        audio = record_audio()
        sarcasm_prob, humor_prob = predict_sarcasm_humor(audio)
        
        st.write(f"**Sarcasm Probability:** {sarcasm_prob:.2f}")
        st.write(f"**Humor Probability:** {humor_prob:.2f}")
        
        if humor_prob == 1.0:
            st.success("Detected humor (Laughter detected)!")
        elif sarcasm_prob > 0.39 and humor_prob > 0.58:
            st.success("Detected sarcastic and humorous tone!")
        elif sarcasm_prob > 0.39:
            st.success("Detected sarcasm!")
        elif humor_prob > 0.58:
            st.success("Detected humor!")
        else:
            st.info("Flat tone detected (not sarcastic, not humorous).")

elif option == "Upload Audio File":
    uploaded_file = st.file_uploader("Upload an audio file", type=["wav", "mp3"])
    if uploaded_file is not None:
        audio = load_audio_file(uploaded_file)
        sarcasm_prob, humor_prob = predict_sarcasm_humor(audio)
        
        st.write(f"**Sarcasm Probability:** {sarcasm_prob:.2f}")
        st.write(f"**Humor Probability:** {humor_prob:.2f}")
        
        if humor_prob == 1.0:
            st.success("Detected humor (Laughter detected)!")
        elif sarcasm_prob > 0.39 and humor_prob > 0.58:
            st.success("Detected sarcastic and humorous tone!")
        elif sarcasm_prob > 0.39:
            st.success("Detected sarcasm!")
        elif humor_prob > 0.58:
            st.success("Detected humor!")
        else:
            st.info("Flat tone detected (not sarcastic, not humorous).")
