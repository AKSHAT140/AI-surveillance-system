import cv2
import os

def register_face(name=None, choice=None, img_path=None):
    # Load OpenCV's pre-trained face detector
    # Download the haarcascade file if it doesn't exist
    cascade_path = "haarcascade_frontalface_default.xml"
    if not os.path.exists(cascade_path):
        print("Downloading face detector...")
        import urllib.request
        import ssl
        ssl._create_default_https_context = ssl._create_unverified_context
        urllib.request.urlretrieve(
            'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml',
            cascade_path
        )

    face_cascade = cv2.CascadeClassifier(cascade_path)
    
    if name is None:
        name = input("Enter the name of the person to register (e.g., ashok): ").strip()
    if not name:
        print("Error: Name cannot be empty.")
        return

    # Sanitize name for folder creation (replace spaces and slashes)
    folder_name = name.lower().replace(" ", "_").replace("\\", "_").replace("/", "_")
    
    # Create dataset directory
    dataset_dir = os.path.join("dataset", folder_name)
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Check how many images already exist to avoid overwriting
    existing_files = [f for f in os.listdir(dataset_dir) if f.endswith('.jpg')]
    count = len(existing_files)

    if choice is None:
        choice = input("Register using (1) Webcam or (2) Upload Photo? Enter 1 or 2: ").strip()
    
    if choice == '1':
        print(f"Opening webcam... Please look at the camera. We need to capture about 100 face images.")
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: Could not open the webcam.")
            return

        max_samples = count + 100
        
        while count < max_samples:
            ret, frame = cap.read()
            if not ret:
                break
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Detect faces
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(100, 100))
            
            for (x, y, w, h) in faces:
                count += 1
                # Save the cropped face into the dataset folder
                face_img = gray[y:y+h, x:x+w]
                cv2.imwrite(f"{dataset_dir}/{count}.jpg", face_img)
                
                # Draw a rectangle and display progress
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"Captured: {count - len(existing_files)}/100", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                break # only process one face per frame
                
            cv2.imshow('Registering Face...', frame)
            
            # small delay
            if cv2.waitKey(50) & 0xFF == ord('q'):
                print("Stopping early...")
                break
                
        cap.release()
        cv2.destroyAllWindows()
    elif choice == '2':
        if img_path is None:
            img_path = input("Enter the path to the image file: ").strip()
        img_path = img_path.strip('"').strip("'")
        if not os.path.exists(img_path):
            print("Error: File not found.")
            return
        frame = cv2.imread(img_path)
        if frame is None:
            print("Error: Could not read the image.")
            return
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        
        if len(faces) == 0:
            print("No face detected in the given image.")
            return
            
        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            cv2.imwrite(f"{dataset_dir}/{count}.jpg", face_img)
            print(f"Face extracted and saved as {count}.jpg")
            break
    else:
        print("Invalid choice. Operation cancelled.")
        return
    print(f"Registration complete! Successfully collected face images for '{name.capitalize()}'.")

if __name__ == "__main__":
    register_face()
