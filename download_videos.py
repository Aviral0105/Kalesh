from pytube import YouTube
import os

# --- Paste your YouTube URLs here ---
video_urls = [
    'https://www.youtube.com/watch?v=P0wNIsAjht8',  # <-- URL 1 in quotes
    'https://www.youtube.com/watch?v=ORrrKXGx2SE'   # <-- Comma, then URL 2 in quotes
    # Add more here if you want
]

output_path = 'test_videos' # Save to our 'test_videos' folder

if not os.path.exists(output_path):
    os.makedirs(output_path)

print(f"Downloading videos to '{output_path}'...")

for i, url in enumerate(video_urls):
    try:
        yt = YouTube(url)

        # Get the first stream that is mp4 and has a 720p resolution
        stream = yt.streams.filter(file_extension='mp4', res='720p').first()

        # If 720p isn't available, get the highest resolution mp4 stream
        if not stream:
            stream = yt.streams.filter(file_extension='mp4').get_highest_resolution()

        print(f"Downloading '{yt.title}'...")

        # Download the video to the specified path with a simple name
        stream.download(output_path=output_path, filename=f'test_video_{i+1}.mp4')

        print(f"✅ Successfully downloaded 'test_video_{i+1}.mp4'")

    except Exception as e:
        print(f"Error downloading {url}: {e}")

print("\n🎉 All videos downloaded!")