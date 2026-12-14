# Live Face Detection

A real-time face verification system built with **DeepFace**, **OpenCV**, and **NumPy**. It compares live webcam frames against a reference photo using ArcFace embeddings and cosine distance.

## How It Works

1. Loads a reference image and extracts a 512-dimensional ArcFace face embedding.
2. Saves the embedding to `vec_a.npy` for reuse.
3. Opens the webcam and captures one frame per second.
4. Computes an embedding for each captured frame.
5. Compares the live embedding to the reference using cosine distance.
6. Prints **"MATCH: This is Neo!"** if the distance is ≤ 0.68, otherwise **"NO MATCH"**.

## Requirements

- Python 3
- OpenCV (`cv2`)
- DeepFace
- NumPy

## Usage

1. Update `img1_path` with the path to your reference photo.
2. Run the script.
3. The webcam feed opens in a window called **"Neo Face Live"**.
4. Press `q` to quit, or let it stop automatically after 20 frames.

## Notes

- Frames are saved to the `face_shots` folder.
- The script uses the `retinaface` detector and `ArcFace` recognition model.
- Frames where no face is detected are skipped automatically.
