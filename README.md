# VideoMind Mini Project

A small proof-of-concept semantic video search app. Upload a video, enter a natural-language query, and retrieve sampled frames ranked by CLIP image-text cosine similarity.

## Implemented in this prototype

- Video upload in Streamlit
- OpenCV frame sampling
- Original timestamps preserved for each sampled frame
- Pretrained CLIP image and text embeddings
- Cosine-similarity ranking
- Matching frame thumbnails, timestamps, similarity scores
- Timestamp-based playback of the original uploaded video
- Query latency display
- Reuse of frame embeddings when searching the same video with the same sampling interval

## Not yet implemented

- FAISS indexing
- Automatic grouping of frames into extracted video clips
- Full temporal/action-sequence reasoning
- MSR-VTT benchmark evaluation
- Saved persistent index across application restarts

## Setup on Windows / VS Code

1. Install Python 3.10 or 3.11 if possible.
2. Open this folder in VS Code.
3. Open Terminal > New Terminal.
4. Create a virtual environment:

   ```powershell
   python -m venv venv
   ```

5. Activate it:

   ```powershell
   .\venv\Scripts\activate
   ```

6. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

7. Run the app:

   ```powershell
   python -m streamlit run app.py
   ```

8. Open the local address Streamlit prints, usually `http://localhost:8501`.
9. Upload a short video, enter a query, and click Search Video.

## Notes

- The first run downloads the pretrained model and requires internet access.
- CPU inference works but may be slower than a supported GPU.
- Keep the first demo video short (about 10–30 seconds).
- The app samples at a configurable interval and caps extraction at 120 frames.
- A short action may be missed if it occurs between sampled frames.
- Cosine similarity is not a probability.
- The playback button starts the original video near a result timestamp; it does not extract a separate clip file.
- For a fair evaluation, annotate relevant frames for a set of queries and calculate Precision@K and Recall@K. Do not report unmeasured values.

## Suggested live demo

1. Upload a short video with clear activities.
2. Search `a person walking`.
3. Show matching frames and timestamps.
4. Search `a person sitting` or another scene.
5. Explain that CLIP matches the text embedding to image embeddings.
6. State honestly that FAISS, temporal reasoning, clip extraction and benchmark evaluation are planned extensions.
