"""
Automated downloader and decompressor for dlib's 68-point facial landmark model:
shape_predictor_68_face_landmarks.dat
"""

import os
import sys
import bz2
import urllib.request
import time

MODEL_FILENAME = "shape_predictor_68_face_landmarks.dat"
BZ2_FILENAME = "shape_predictor_68_face_landmarks.dat.bz2"

URLS = [
    "https://raw.githubusercontent.com/davisking/dlib-models/master/shape_predictor_68_face_landmarks.dat.bz2",
    "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2",
]


def download_progress(block_num, block_size, total_size, start_time):
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100.0, downloaded * 100.0 / total_size)
        elapsed = time.time() - start_time
        speed = downloaded / (1024 * 1024 * elapsed) if elapsed > 0 else 0
        sys.stdout.write(
            f"\rProgress: {percent:5.1f}% [{downloaded / (1024*1024):5.1f} MB / {total_size / (1024*1024):5.1f} MB] ({speed:4.1f} MB/s)"
        )
        sys.stdout.flush()


def download_and_extract():
    if os.path.exists(MODEL_FILENAME):
        size_mb = os.path.getsize(MODEL_FILENAME) / (1024 * 1024)
        print(f"'{MODEL_FILENAME}' already exists ({size_mb:.1f} MB). Ready to use!")
        return True

    print(f"Target model '{MODEL_FILENAME}' not found.")
    print("Initiating automatic download (~64 MB compressed, ~99 MB uncompressed)...")

    downloaded = False
    for url in URLS:
        print(f"\nAttempting download from:\n  {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                total_size = int(resp.headers.get("content-length", 0))
                start_time = time.time()
                with open(BZ2_FILENAME, "wb") as f_out:
                    block_num = 0
                    block_size = 1024 * 1024  # 1 MB blocks
                    while True:
                        chunk = resp.read(block_size)
                        if not chunk:
                            break
                        f_out.write(chunk)
                        block_num += 1
                        download_progress(block_num, block_size, total_size, start_time)
            print("\nDownload complete.")
            downloaded = True
            break
        except Exception as e:
            print(f"\nDownload failed from {url}: {e}")
            if os.path.exists(BZ2_FILENAME):
                try:
                    os.remove(BZ2_FILENAME)
                except OSError:
                    pass

    if not downloaded:
        print("\nCould not download the model automatically. Please download manually from:")
        print("https://github.com/davisking/dlib-models")
        return False

    print(f"\nDecompressing '{BZ2_FILENAME}' to '{MODEL_FILENAME}'...")
    try:
        with bz2.open(BZ2_FILENAME, "rb") as source, open(MODEL_FILENAME, "wb") as dest:
            while True:
                data = source.read(1024 * 1024 * 4)  # 4MB chunks
                if not data:
                    break
                dest.write(data)
        print(f"Extraction successful: '{MODEL_FILENAME}' created ({os.path.getsize(MODEL_FILENAME) / (1024 * 1024):.1f} MB).")
        
        # Cleanup bz2 archive
        try:
            os.remove(BZ2_FILENAME)
            print(f"Cleaned up temporary archive '{BZ2_FILENAME}'.")
        except OSError:
            pass

        return True
    except Exception as e:
        print(f"Decompression error: {e}")
        return False


if __name__ == "__main__":
    success = download_and_extract()
    sys.exit(0 if success else 1)
