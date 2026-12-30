# 🎬 VideoMind – AI-Powered Semantic Search Engine for Videos

**VideoMind** is a Python-based semantic video search application that allows users to find relevant visual moments in videos using natural-language queries.

Instead of manually watching an entire video, users can upload a video, describe the scene they are looking for, and retrieve the most relevant sampled frames with timestamps.

## 🚀 Live Demo

**Try VideoMind here:**  
https://videomind-semantic-video-search-kzqtscxtwoqwdk3wjznwsn.streamlit.app/

## Application Screenshots
### 1. Video upload & processing
![VideoMind Home Page](Screenshot%202026-12-31%20030056.png)

### 2. Results
![Video Upload](Screenshot%202026-12-31%20030116.png)
![Video Processing](Screenshot%202026-12-31%20030128.png)
![VideoMind Search Results](Screenshot%202026-12-31%20030138.png)

## 🎯 Problem Statement

Finding a specific event or visual moment in a long video can be time-consuming. Traditional video playback requires users to manually search through the footage.

VideoMind aims to simplify this process through AI-powered semantic search.

## 💡 Proposed Solution

VideoMind uses the **CLIP (Contrastive Language–Image Pre-training)** model to understand the relationship between natural-language descriptions and visual content.

Users can:
- Upload a video.
- Enter a natural-language search query.
- Retrieve the most relevant video frames.
- View timestamps and similarity scores.
- Play the original video from a selected timestamp.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web interface |
| OpenCV | Video processing and frame extraction |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Pretrained CLIP model integration |
| CLIP | Text and image semantic matching |

## ⚙️ System Architecture

**Video Upload → Frame Extraction → Image Embeddings → Text Embedding → Cosine Similarity → Ranked Results**

### How It Works

1. **Video Upload:** The user uploads a video through the Streamlit interface.
2. **Frame Extraction:** OpenCV extracts frames at the selected sampling interval.
3. **Image Embeddings:** CLIP converts the extracted frames into numerical feature representations.
4. **Text Embedding:** The user's natural-language query is encoded into the same embedding space.
5. **Similarity Matching:** Cosine similarity measures the relationship between text and image embeddings.
6. **Result Ranking:** The application ranks the sampled frames and displays the most relevant results with timestamps.

## 📂 Project Structure

```text
VideoMind-Semantic-Video-Search/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Sauramita-17/VideoMind-Semantic-Video-Search.git
```

### 2. Navigate to the project directory

```bash
cd VideoMind-Semantic-Video-Search
```

### 3. Create a virtual environment (optional but recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

## 📌 Current Prototype Scope

- Semantic search over sampled video frames.
- Natural-language text-to-image matching using CLIP.
- Ranked visual results with timestamps.
- Playback of the original video from selected timestamps.

**Note:** This prototype performs frame-level semantic retrieval. It does not yet understand complete action sequences or generate separate video clips.

## 🔮 Future Enhancements

- Temporal action and event understanding.
- Video clip extraction around matching timestamps.
- Improved retrieval using vector databases.
- Support for longer videos and larger datasets.
- Advanced multimodal search capabilities.

## 👩‍💻 Author

**Sauramita Sen**

GitHub: https://github.com/Sauramita-17

---

*VideoMind – Making video search smarter through natural language and AI.*
