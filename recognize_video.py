import cv2
import numpy as np
import pickle
import os
from insightface.app import FaceAnalysis

def load_embeddings(embedding_file='face_embeddings.pkl'):
    with open(embedding_file, 'rb') as f:
        return pickle.load(f)

def find_video_file(directory='.'):
    for file in os.listdir(directory):
        if file.lower().endswith('.mp4'):
            return os.path.join(directory, file)
    return None

def recognize_faces(video_path, embeddings, output_path='output.mp4', threshold=0.75):
    # Initialize FaceAnalysis

    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider']) # Runs on CPU and model buffalo_l 
    app.prepare(ctx_id=0, det_size=(640, 640)) #(Context ID (which CPU/GPU to use),  Detection size (resizes frames to 640x640 for processing)
    cap = cv2.VideoCapture(video_path) #Open the video file for reading using OpenCV
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return
    

    # Get video properties

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) #Video width in pixels
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) #Video height in pixels
    fps = int(cap.get(cv2.CAP_PROP_FPS)) #Frames per second (needed to create output video at same speed)


    # Initialize video writer

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    known_names = list(embeddings.keys())
    known_embeddings = np.array(list(embeddings.values()))

    print(f"Processing video: {video_path}")
    print(f"Output will be saved to: {output_path}")

    frame_count = 0
    while True:
        ret, frame = cap.read() #ret = boolean (True if frame read successfully), frame = the actual image data
        if not ret:
            break

        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processing frame {frame_count}...")

        faces = app.get(frame) #Uses InsightFace to detect all faces in the current frame,Returns a list of face objects with location and embedding data

        for face in faces:
            # Compare with known embeddings
            # Cosine similarity
            # Normalize face embedding

            emb = face.embedding #Gets the face's embedding (numerical representation)
            emb = emb / np.linalg.norm(emb) #Normalizes it (makes the length = 1) for accurate comparison, This is required for cosine similarity calculation
            
            similarities = np.dot(known_embeddings, emb) #Calculates cosine similarity between this face and all known faces
            best_match_index = np.argmax(similarities) #Finds which known face has highest similarity
            best_similarity = similarities[best_match_index] #Gets the actual similarity score (0 to 1)

            if best_similarity > threshold:
                name = known_names[best_match_index]
                color = (0, 255, 0) # Green for match
                label = f"{name} ({best_similarity:.2f})"
            else:
                name = "Unknown"
                color = (0, 0, 255) # Red for unknown
                label = f"{name} ({best_similarity:.2f})"

            # Draw bounding box

            box = face.bbox.astype(int)
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2) #(box[0], box[1]) = top-left corner,(box[2], box[3]) = bottom-right corner,color = green or red depending on match,2 = line thickness
            
            # Draw name

            # cv2.putText(frame, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            # cv2.putText(frame, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 2)
            cv2.putText(frame, label, (box[0], box[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)  #(box[0], box[1] - 10) = position (10 pixels above box),1.0 = font size (you increased this from 0.5!)

        # Show the frame
        cv2.namedWindow('Video Recognition', cv2.WINDOW_NORMAL)
        cv2.imshow('Video Recognition', frame)
        
        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        out.write(frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Video processing complete.")

if __name__ == "__main__":
    # Load embeddings
    if not os.path.exists('face_embeddings.pkl'):
        print("Error: face_embeddings.pkl not found. Please run create_embeddings.py first.")
    else:
        embeddings = load_embeddings()
        
        # HARDCODED VIDEO PATH
        # You can change this path to whatever video you want to process

        # video_file = r"entrance-lift-2_final 1.mp4"
        video_file = r"IMG_4104.mp4"
        # video_file = r"IMG_4915.mp4"
        # video_file = r"seminar-hall 1.mp4"
        # video_file = r"WIN_20251217_14_32_06_Pro.mp4"
        
        if os.path.exists(video_file):
            recognize_faces(video_file, embeddings, threshold=0.75)
        else:
            print(f"Error: File not found: {video_file}")
