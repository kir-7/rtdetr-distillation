import json
import os
import shutil
from datetime import datetime
from PIL import Image

def convert_labelme_to_coco(input_dir, output_dir):
    """
    Convert LabelMe dataset to COCO format using predefined train/val splits
    
    Args:
        input_dir (str): Path to input directory containing:
                        - train/ (training images)
                        - train labels/ (training annotations)
                        - val/ (validation images) 
                        - val labels/ (validation annotations)
        output_dir (str): Path where COCO format dataset will be saved
    """
    
    # Define input directories
    train_images_input = os.path.join(input_dir, 'train')
    train_labels_input = os.path.join(input_dir, 'train labels')
    val_images_input = os.path.join(input_dir, 'val')
    val_labels_input = os.path.join(input_dir, 'val labels')
    
    # Verify all required directories exist
    required_dirs = [train_images_input, train_labels_input, val_images_input, val_labels_input]
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            raise FileNotFoundError(f"Required directory not found: {dir_path}")
    
    # Create output directories
    train_images_dir = os.path.join(output_dir, 'train', 'images')
    val_images_dir = os.path.join(output_dir, 'val', 'images')
    train_annotations_dir = os.path.join(output_dir, 'train', 'annotations')
    val_annotations_dir = os.path.join(output_dir, 'val', 'annotations')

    for dir_path in [train_images_dir, val_images_dir, train_annotations_dir, val_annotations_dir]:
        os.makedirs(dir_path, exist_ok=True)

    # Initialize COCO annotation structures for train and val
    def create_coco_structure():
        return {
            "info": {
                "description": "LabelMe Dataset converted to COCO format",
                "version": "1.0",
                "year": datetime.now().year,
                "contributor": "Converted from LabelMe format",
                "date_created": datetime.now().strftime("%Y-%m-%d")
            },
            "licenses": [
                {
                    "id": 1,
                    "name": "Custom License",
                    "url": ""
                }
            ],
            "images": [],
            "annotations": [],
            "categories": []
        }

    train_coco = create_coco_structure()
    val_coco = create_coco_structure()

    # Track categories across all folders
    category_mapping = {}
    category_id = 1

    # Process counters
    train_image_id = 1
    val_image_id = 1
    train_annotation_id = 1
    val_annotation_id = 1

    # Statistics
    train_images_count = 0
    val_images_count = 0
    train_annotations_count = 0
    val_annotations_count = 0

    print("Starting conversion with predefined train/val splits...")

    # Process training data
    print("\nProcessing training data...")
    result = process_split_data(
        train_images_input, train_labels_input, train_coco,
        category_mapping, category_id, train_image_id, train_annotation_id,
        train_images_dir, 'train'
    )
    
    if result:
        category_mapping, category_id, train_image_id, train_annotation_id, train_images_count, train_annotations_count = result

    # Process validation data
    print("\nProcessing validation data...")
    result = process_split_data(
        val_images_input, val_labels_input, val_coco,
        category_mapping, category_id, val_image_id, val_annotation_id,
        val_images_dir, 'val'
    )
    
    if result:
        category_mapping, category_id, val_image_id, val_annotation_id, val_images_count, val_annotations_count = result

    # Ensure both train and val have all categories
    all_categories = []
    for label, cat_id in category_mapping.items():
        all_categories.append({
            "id": cat_id,
            "name": label,
            "supercategory": "object"
        })

    train_coco["categories"] = all_categories
    val_coco["categories"] = all_categories

    # Save annotations
    train_ann_file = os.path.join(train_annotations_dir, 'instances_train.json')
    val_ann_file = os.path.join(val_annotations_dir, 'instances_val.json')

    with open(train_ann_file, 'w', encoding='utf-8') as f:
        json.dump(train_coco, f, indent=2, ensure_ascii=False)

    with open(val_ann_file, 'w', encoding='utf-8') as f:
        json.dump(val_coco, f, indent=2, ensure_ascii=False)

    total_images_processed = train_images_count + val_images_count
    total_annotations_processed = train_annotations_count + val_annotations_count

    print(f"\nConversion completed!")
    print(f"Training images saved to: {train_images_dir}")
    print(f"Training annotations saved to: {train_ann_file}")
    print(f"Validation images saved to: {val_images_dir}")
    print(f"Validation annotations saved to: {val_ann_file}")
    print(f"\nDataset Statistics:")
    print(f"Total images processed: {total_images_processed}")
    print(f"  - Training: {train_images_count} ({train_images_count/total_images_processed*100:.1f}% if total_images_processed > 0 else 0)")
    print(f"  - Validation: {val_images_count} ({val_images_count/total_images_processed*100:.1f}% if total_images_processed > 0 else 0)")
    print(f"Total annotations: {total_annotations_processed}")
    print(f"  - Training: {train_annotations_count}")
    print(f"  - Validation: {val_annotations_count}")
    print(f"Total categories: {len(category_mapping)}")
    print(f"Categories found: {list(category_mapping.keys())}")

    return output_dir

def process_split_data(images_dir, labels_dir, coco_annotation, category_mapping, category_id, 
                      image_id, annotation_id, output_images_dir, split_name):
    """
    Process a single split (train or val) of the dataset
    """
    print(f"Processing {split_name} data from: {images_dir} -> {labels_dir}")
    
    # Get all JSON files
    json_files = [f for f in os.listdir(labels_dir) if f.lower().endswith('.json')]
    
    if not json_files:
        print(f"No JSON files found in {labels_dir}")
        return category_mapping, category_id, image_id, annotation_id, 0, 0
    
    print(f"Found {len(json_files)} annotation files...")
    
    images_count = 0
    annotations_count = 0
    
    for idx, json_file in enumerate(json_files):
        json_path = os.path.join(labels_dir, json_file)
        
        # Load LabelMe JSON
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                labelme_data = json.load(f)
        except Exception as e:
            print(f"Error reading JSON file {json_path}: {e}")
            continue
        
        # Get image filename
        image_filename = labelme_data.get('imagePath', json_file.replace('.json', ''))
        
        # Handle different image filename formats
        if not os.path.exists(os.path.join(images_dir, image_filename)):
            # Try different extensions
            base_name = os.path.splitext(json_file)[0]
            for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.JPEG', '.PNG']:
                test_filename = base_name + ext
                if os.path.exists(os.path.join(images_dir, test_filename)):
                    image_filename = test_filename
                    break
        
        image_path = os.path.join(images_dir, image_filename)
        
        # Skip if image doesn't exist
        if not os.path.exists(image_path):
            print(f"Warning: Image {image_filename} not found, skipping...")
            continue
        
        # Process this image
        result = process_image_data(
            image_path, image_filename, labelme_data, coco_annotation,
            category_mapping, category_id, image_id, annotation_id,
            output_images_dir, split_name
        )
        
        if result:
            category_mapping, category_id, image_id, annotation_id = result
            images_count += 1
            annotations_count += len(labelme_data.get('shapes', []))
        
        if (idx + 1) % 50 == 0:
            print(f"Processed {idx + 1}/{len(json_files)} {split_name} images...")
    
    print(f"Completed {split_name}: {images_count} images, {annotations_count} annotations")
    return category_mapping, category_id, image_id, annotation_id, images_count, annotations_count

def process_image_data(image_path, image_filename, labelme_data, coco_annotation, 
                      category_mapping, category_id, image_id, annotation_id, 
                      output_images_dir, split_name):
    """
    Process individual image data and add to COCO annotation structure
    """
    
    # Get image dimensions
    try:
        with Image.open(image_path) as img:
            width, height = img.size
    except Exception as e:
        print(f"Error reading image {image_path}: {e}")
        return None

    # Use original filename (no need for unique prefix since splits are separate)
    output_filename = image_filename

    # Add image info
    coco_annotation["images"].append({
        "id": image_id,
        "width": width,
        "height": height,
        "file_name": output_filename,
        "license": 1
    })

    # Copy image to output directory
    try:
        shutil.copy2(image_path, os.path.join(output_images_dir, output_filename))
    except Exception as e:
        print(f"Error copying image {image_path}: {e}")
        return None

    # Process annotations
    for shape in labelme_data.get('shapes', []):
        label = shape['label']
        points = shape['points']
        shape_type = shape['shape_type']

        # Add category if not exists
        if label not in category_mapping:
            category_mapping[label] = category_id
            category_id += 1

        # Convert different shape types to bbox and segmentation
        if shape_type == 'polygon':
            # Flatten points for segmentation
            segmentation = []
            for point in points:
                segmentation.extend([float(point[0]), float(point[1])])

            # Calculate bounding box
            x_coords = [point[0] for point in points]
            y_coords = [point[1] for point in points]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
            area = (x_max - x_min) * (y_max - y_min)

        elif shape_type == 'rectangle':
            # For rectangles, points are typically [top-left, bottom-right]
            x1, y1 = points[0]
            x2, y2 = points[1]

            x_min, x_max = min(x1, x2), max(x1, x2)
            y_min, y_max = min(y1, y2), max(y1, y2)

            bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
            area = (x_max - x_min) * (y_max - y_min)
            segmentation = []

        else:
            print(f"Warning: Shape type '{shape_type}' not supported, skipping...")
            continue

        # Add annotation
        coco_annotation["annotations"].append({
            "id": annotation_id,
            "image_id": image_id,
            "category_id": category_mapping[label],
            "bbox": [float(x) for x in bbox],
            "segmentation": [segmentation],
            "area": float(area),
            "iscrowd": 0
        })

        annotation_id += 1

    image_id += 1

    return category_mapping, category_id, image_id, annotation_id

if __name__ == '__main__':        
    input_directory = "/content/det_train"  # Contains train/, train labels/, val/, val labels/
    output_directory = "/content/dataset"

    convert_labelme_to_coco(input_directory, output_directory)