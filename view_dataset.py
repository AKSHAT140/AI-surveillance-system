import os
import json

def load_counts():
    counts_file = "appearance_counts.json"
    if os.path.exists(counts_file):
        with open(counts_file, "r") as f:
            return json.load(f)
    return {}

def main():
    dataset_path = "dataset"
    appearance_counts = load_counts()
    
    print("-" * 65)
    print(f"{'Registered Name':<25} | {'Images':<10} | {'Total Appearances'}")
    print("-" * 65)
    
    found = False
    if os.path.exists(dataset_path):
        for item in os.listdir(dataset_path):
            item_path = os.path.join(dataset_path, item)
            if os.path.isdir(item_path):
                # Convert folder name back to display name
                display_name = item.replace("_", " ").title()
                # Count images
                image_count = len([f for f in os.listdir(item_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                # Get appearances from json
                count = appearance_counts.get(display_name, 0)
                
                print(f"{display_name:<25} | {image_count:<10} | {count}")
                found = True
            
    if not found:
        print("No registered people found in the dataset folder.")
    
    # Also show generic objects if they have counts
    generic_objects = {k: v for k, v in appearance_counts.items() if k.lower() in ['person', 'car']}
    if generic_objects:
        print("-" * 65)
        print("Generic Detections (Unregistered):")
        for obj, count in generic_objects.items():
            print(f"{obj.capitalize():<25} | {'N/A':<10} | {count}")

    print("-" * 65)
    print("\nYou can also find the actual images in the folder:")
    print(os.path.abspath(dataset_path) if os.path.exists(dataset_path) else "N/A")

if __name__ == "__main__":
    main()
