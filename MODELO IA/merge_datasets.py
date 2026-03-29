import os
import shutil
import yaml
from pathlib import Path

def merge_datasets():
    # Utilizamos Path(".") para referenciar a la carpeta MODELO IA donde estamos parados
    base_path = Path(".")
    dataset_alto = Path("../entrenamiento_final/Stop-Sign-2") # Carpeta de Stop Signs real
    dataset_cars = base_path / "cars.v3i.yolov8" # Usando la carpeta de carros detectada localmente
    target_path = base_path / "3_merged_objects"

    # Mapping
    # 0: Alto (from dataset_alto 0)
    # 1: Car (from dataset_cars 0)
    # 2: Truck (from dataset_cars 1)
    # 3: Bus (from dataset_cars 2)
    # 4: Motorcycle (from dataset_cars 3)
    
    splits = ['train', 'valid', 'test']
    
    # Ensure target directories exist
    for split in splits:
        (target_path / split / "images").mkdir(parents=True, exist_ok=True)
        (target_path / split / "labels").mkdir(parents=True, exist_ok=True)

    def process_dataset(src_dir, class_offset, prefix):
        for split in splits:
            src_img_dir = src_dir / split / "images"
            src_lbl_dir = src_dir / split / "labels"
            
            if not src_img_dir.exists():
                continue
                if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    # Copy image with prefix to avoid collisions
                    new_img_name = f"{prefix}_{img_file.name}"
                    shutil.copy(img_file, target_path / split / "images" / new_img_name)
                    
                    # Process corresponding label
                    lbl_file = src_lbl_dir / f"{img_file.stem}.txt"
                    if lbl_file.exists():
                        new_lbl_name = f"{prefix}_{lbl_file.name}"
                        with open(lbl_file, 'r') as f:
                            lines = f.readlines()
                        
                        new_lines = []
                        for line in lines:
                            parts = line.strip().split()
                            if parts:
                                class_id = int(parts[0])
                                new_class_id = class_id + class_offset
                                new_line = f"{new_class_id} " + " ".join(parts[1:]) + "\n"
                                new_lines.append(new_line)
                        
                        with open(target_path / split / "labels" / new_lbl_name, 'w') as f:
                            f.writelines(new_lines)

    print("Merging Stop Signs dataset...")
    process_dataset(dataset_alto, 0, "alto")
    
    print("Merging Cars dataset...")
    process_dataset(dataset_cars, 1, "car")

    # Create data.yaml
    data_yaml = {
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': 5,
        'names': ['Alto', 'Car', 'Truck', 'Bus', 'Motorcycle']
    }
    
    with open(target_path / "data.yaml", 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"Successfully merged datasets into {target_path}")

if __name__ == "__main__":
    merge_datasets()
