from distriquery.pipeline import Pipeline

pipeline = Pipeline()  # reads your real .env settings

video_path = r"C:\Users\chhet\Downloads\videoplayback.mp4"  # <-- change to whichever video you want to search

print("Building visual index (this extracts frames + downloads the CLIP model on first run)...")
frame_count = pipeline.build_visual_index(video_path, output_dir="frames_cache")
print(f"Indexed {frame_count} frames")

query = "a news anchor reporting weather forecast"  # <-- change to whatever you expect to actually see in your video
results = pipeline.search_visual(video_path, query, top_k=3, min_score=0.27)

print(f"\nTop matches for: {query!r} (min_score=0.27)")
if not results:
    print("  No frames cleared the relevance floor.")
for frame, score in results:
    print(f"  [{frame.timestamp}s] {frame.frame_path} (score={score:.3f})")