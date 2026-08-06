import numpy as np
import os


# Folder containing all .bin files
folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kitti", "2011_09_26", "2011_09_26_drive_0002_sync", "velodyne_points", "data")

# Output folder for BEV npy files
output_folder = "BEV_npy"
os.makedirs(output_folder, exist_ok=True)


# ROI parameters
x_min, x_max = 0, 50
y_min, y_max = -20, 20
z_min, z_max = -2, 2


# BEV parameters
resolution = 0.1
width = 400
height = 500


# Get all bin files if directory exists
if os.path.exists(folder_path):
    bin_files = sorted([f for f in os.listdir(folder_path) if f.endswith(".bin")])
    print("Total BIN files found:", len(bin_files))
else:
    print(f"[NOTE] Raw KITTI bin directory '{folder_path}' not found.")
    print(f"[NOTE] Generating synthetic BEV data in '{output_folder}' for local pipeline execution...")
    
    # Generate 15 synthetic frames to run the pipeline
    np.random.seed(42)
    for i in range(15):
        bev = np.zeros((height, width, 4), dtype=np.float32)
        
        # Generate meshgrid for X (0 to 50) and Y (-20 to 20) coordinates
        x_vals = np.linspace(x_min, x_max, height)
        y_vals = np.linspace(y_min, y_max, width)
        yy, xx = np.meshgrid(y_vals, x_vals)
        
        bev[:, :, 0] = xx
        bev[:, :, 1] = yy
        
        # Ground is typically around Z = -1.73m. We'll set a central corridor (road)
        # to ground level, and put random obstacles on the sides.
        road_mask = (yy >= -6.0) & (yy <= 6.0)
        obstacle_mask = (yy < -10.0) | (yy > 10.0)
        
        # Z channel (index 2)
        bev[road_mask, 2] = -1.73 + np.random.normal(0, 0.05, size=bev[road_mask, 2].shape)
        bev[obstacle_mask, 2] = np.random.uniform(0.0, 1.2, size=bev[obstacle_mask, 2].shape)
        
        # Intensity channel (index 3)
        bev[road_mask, 3] = np.random.uniform(0.1, 0.4, size=bev[road_mask, 3].shape)
        bev[obstacle_mask, 3] = np.random.uniform(0.5, 0.9, size=bev[obstacle_mask, 3].shape)
        
        output_path = os.path.join(output_folder, f"synthetic_frame_{i:02d}.npy")
        np.save(output_path, bev)
        print("Generated synthetic file:", output_path)
        
    bin_files = []



for bin_file in bin_files:

    file_path = os.path.join(folder_path, bin_file)

    # -------- Read point cloud --------
    point_cloud = np.fromfile(file_path, dtype=np.float32)
    point_cloud = point_cloud.reshape(-1, 4)

    print("\nProcessing:", bin_file)
    print("Original Shape:", point_cloud.shape)


    # -------- ROI filtering --------
    roi = point_cloud[
        (point_cloud[:, 0] >= x_min) &
        (point_cloud[:, 0] <= x_max) &
        (point_cloud[:, 1] >= y_min) &
        (point_cloud[:, 1] <= y_max) &
        (point_cloud[:, 2] >= z_min) &
        (point_cloud[:, 2] <= z_max)
    ]

    print("ROI Shape:", roi.shape)


    # -------- BEV Generation --------
    # 4 channels: X, Y, Z, Intensity
    bev = np.zeros((height, width, 4), dtype=np.float32)


    for point in roi:

        x, y, z, intensity = point


        row = int((50 - x) / resolution)
        col = int((y + 20) / resolution)


        if 0 <= row < height and 0 <= col < width:

            bev[row, col, 0] = x
            bev[row, col, 1] = y
            bev[row, col, 2] = z
            bev[row, col, 3] = intensity


    # -------- Save as NPY --------
    output_path = os.path.join(
        output_folder,
        bin_file.replace(".bin", ".npy")
    )

    np.save(output_path, bev)

    print("Saved:", output_path)
    print("BEV Shape:", bev.shape)


print("\nAll BEV numpy files generated successfully!")