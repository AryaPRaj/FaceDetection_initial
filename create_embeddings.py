import os
import cv2
import numpy as np
import pickle
from insightface.app import FaceAnalysis
from tqdm import tqdm

def create_embeddings(train_dir, output_file='face_embeddings.pkl'):
    # Initialize FaceAnalysis
    # Enforce CPU as requested
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))

    embeddings = {}
    
    # Load existing embeddings if available
    if os.path.exists(output_file):
        print(f"Loading existing embeddings from {output_file}...")
        with open(output_file, 'rb') as f:
            embeddings = pickle.load(f)   #This section LOADS an existing .pkl file, it doesn't create it
    
    # Get list of person directories
    if not os.path.exists(train_dir):
        print(f"Error: Directory {train_dir} not found.")
        return

    all_persons = [p for p in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, p))]
    
    # Filter out persons already in embeddings
    new_persons = [p for p in all_persons if p not in embeddings]
    
    if not new_persons:
        print("No new data found. All persons are already processed.")
        return

    print(f"Found {len(new_persons)} new people to process (out of {len(all_persons)} total).")

    for person_name in tqdm(new_persons):
        person_dir = os.path.join(train_dir, person_name)
        person_embeddings = []
        
        # Iterate through images for this person
        for image_name in os.listdir(person_dir):
            if image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(person_dir, image_name)
                img = cv2.imread(image_path)
                
                if img is None:
                    print(f"Warning: Could not read image {image_path}")
                    continue

                faces = app.get(img)
                
                if len(faces) == 0:
                    print(f"Warning: No face detected in {image_path}")
                elif len(faces) > 1:
                    print(f"Warning: Multiple faces detected in {image_path}. Using the largest one.")
                    # Sort by area (width * height) descending
                    faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0]) * (x.bbox[3]-x.bbox[1]), reverse=True)
                    person_embeddings.append(faces[0].embedding)
                else:
                    person_embeddings.append(faces[0].embedding)
        
        if person_embeddings:
            # Average the embeddings for the person
            # Normalize before averaging? Usually good practice but simple average works for many cases.
            # Let's just store the average embedding.
            avg_embedding = np.mean(person_embeddings, axis=0)
            # Normalize the averaged embedding
            avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
            embeddings[person_name] = avg_embedding
        else:
            print(f"Warning: No valid embeddings found for {person_name}")

    # Save embeddings
    with open(output_file, 'wb') as f:
        pickle.dump(embeddings, f)  # The .pkl file is created automatically in this section
    
    print(f"Successfully updated embeddings. Total people in database: {len(embeddings)}")

if __name__ == "__main__":
    train_directory = "AI-TrainData"
    create_embeddings(train_directory)
