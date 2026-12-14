import numpy as np
from deepface import DeepFace
import cv2 as cv
import time
import os
from deepface.modules.exceptions import FaceNotDetected

img1_path = r"C:\Users\siwel\OneDrive\Documents\MEGA\code\image_clustering\image_clustering\images\20261207_123711.jpg"

result = DeepFace.represent(
    img_path=img1_path,
    model_name="ArcFace",
    detector_backend="retinaface",
    enforce_detection=True,
)

vec_a = np.array(result[0]["embedding"])
confidence = result[0]["face_confidence"]

print(f"Face detected! Confidence: {confidence:.2%}")
print(f"Vector dimensions:         {len(vec_a)}")
print(f"First 5 numbers:           {np.round(vec_a[:5], 4)}")
print(f"Vector magnitude:          {np.linalg.norm(vec_a):.4f}")

np.save("vec_a.npy", vec_a)
print("Saved vec_a.npy! Ready for Image 2.")

neo_vec = np.load("vec_a.npy")
count_you = []

live_image = cv.VideoCapture(0, cv.CAP_DSHOW)
folder_name = r'C:\Users\siwel\OneDrive\Documents\MEGA\code\image_clustering\face_live_clustering\face_shots'

os.makedirs(folder_name, exist_ok=True)

if not live_image.isOpened():
    print('Error')
    exit()

interval = 1.0
last_time = 0
frame_count = 0

while True:
    success, frame = live_image.read()
    
    if not success:
        print('Error: 0.2')
        break
    
    current_time = time.time()
    if current_time - last_time >= interval:
        last_time = current_time
        frame_count += 1
        frame_name = f'frame_{frame_count:04d}.jpg'
        frame_path = os.path.join(folder_name, frame_name)
        cv.imshow('Neo Face Live', frame)
        cv.imwrite(frame_path, frame)
        print(f"Frame Count: {frame_count}")
        test_img_path = frame_path
        
        try:
            result = DeepFace.represent(img_path=test_img_path, 
                                        model_name="ArcFace", 
                                        enforce_detection=True
                                        )
            
        except FaceNotDetected:
            print('Error No Face Detected in this frame Skipping')
        
        else:
        
            test_vec = np.array(result[0]["embedding"])

            # 3. Compute Cosine Distance step-by-stepp
            dot_product = np.dot(neo_vec, test_vec)
            magnitude_neo = np.linalg.norm(neo_vec)
            magnitude_test = np.linalg.norm(test_vec)

            cosine_similarity = dot_product / (magnitude_neo * magnitude_test)
            cosine_distance = 1 - cosine_similarity

            # 4. Decision Logic (ArcFace default cosine threshold is ~0.68)
            THRESHOLD = 0.68

            print(f"Cosine Similarity: {cosine_similarity:.4f}")
            print(f"Cosine Distance:   {cosine_distance:.4f} (Threshold: {THRESHOLD})")

            if cosine_distance <= THRESHOLD:
                print("MATCH: This is Neo!")
                
            else:
                print("NO MATCH: Not Neo.")
    
    
    if frame_count == 20:
        break
        
    if cv.waitKey(1) & 0xFF == ord('q'):
        break


    
live_image.release()
cv.destroyAllWindows()
