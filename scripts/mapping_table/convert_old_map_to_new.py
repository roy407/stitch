import numpy as np
import os

def convert(input_path, output_path, width, height, max_cam):
    print(f"Loading {input_path}...")
    size = os.path.getsize(input_path)
    expected_old = width * height * 6
    if size != expected_old:
        print(f"Error: expected {expected_old} bytes but got {size}")
        return

    # Old format: cam (uint16), map_x (uint16), map_y (uint16) = 6 bytes
    dt_old = np.dtype([('cam', 'u2'), ('x', 'u2'), ('y', 'u2')])
    data_old = np.fromfile(input_path, dtype=dt_old)

    if len(data_old) != width * height:
        print(f"Element count mismatch: {len(data_old)} vs {width * height}")
        return

    # New format: cam1(u2), x1(u2), y1(u2), w1(f4), cam2(u2), x2(u2), y2(u2), w2(f4) = 20 bytes
    dt_new = np.dtype([
        ('cam1', 'u2'), ('x1', 'u2'), ('y1', 'u2'), ('w1', 'f4'),
        ('cam2', 'u2'), ('x2', 'u2'), ('y2', 'u2'), ('w2', 'f4')
    ])
    data_new = np.zeros(len(data_old), dtype=dt_new)

    # Convert old to new mapping:
    # Set weight to 1.0 for valid cam, else 0.0
    # Set cam2 to 0, w2 to 0.0
    
    # Identify valid entries (cam < max_cam)
    valid_mask = data_old['cam'] < max_cam
    
    data_new['cam1'] = data_old['cam']
    data_new['x1'] = data_old['x']
    data_new['y1'] = data_old['y']
    
    # 1.0 weight if valid, 0.0 if not
    data_new['w1'] = np.where(valid_mask, 1.0, 0.0)
    
    # For invalid entries, set cam1 to max_cam to match C++ bounds check logic
    data_new['cam1'] = np.where(valid_mask, data_new['cam1'], max_cam)

    # Save to file
    data_new.tofile(output_path)
    print(f"Successfully wrote {os.path.getsize(output_path)} bytes to {output_path}")

convert('resource/cam10/cam2.bin', 'resource/cam10/cam2_weight.bin', 1165, 512, 10)
