from distriquery.pipeline import Pipeline

pipeline = Pipeline()  # reads your real .env settings

video_path = r"C:\Users\chhet\Downloads\videoplayback.mp4"  # <-- your actual video

print("Building visual index...")
pipeline.build_visual_index(video_path, output_dir="frames_cache")

# This also needs the video's TEXT content already ingested into this
# SAME pipeline instance for source_filter to find a text citation too —
# otherwise you'll only see the visual citation, not both.
pipeline.ingest_video(video_path)

payload = pipeline.answer(
    "what happened with the weather forecast?",
    source_filter="videoplayback",
    include_visual=True,
)

print("\nAnswer:", payload.answer)
print("\nCitations:")
for c in payload.citations:
    print(f"  [{c.chunk_id}] {c.snippet}")