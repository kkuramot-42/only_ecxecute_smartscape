import os
import subprocess
import numpy as np
import cv2
import re
import math
import argparse

COLOR_THRESHOLD = 30
GRID_DIMENSIONS = (4, 4)

def align_images_sift(img1, img2):
    """SIFT特徴量を用いて、画像2を画像1の視点に位置合わせする。"""
    print("--- ステップ1: SIFTによる高精度な位置合わせを実行中 ---")
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    try:
        sift = cv2.SIFT_create()
    except cv2.error:
        print("❌ エラー: opencv-contrib-python が必要です。 pip install opencv-contrib-python")
        return None

    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)

    if descriptors1 is None or descriptors2 is None or len(keypoints1) < 2 or len(keypoints2) < 2:
        return img2

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(descriptors1, descriptors2, k=2)
    
    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

    if len(good_matches) < 10:
        return img2
        
    points1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    points2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    
    h_matrix, _ = cv2.findHomography(points2, points1, cv2.RANSAC, 5.0)
    
    if h_matrix is None:
        return img2

    height, width, _ = img1.shape
    aligned_img2 = cv2.warpPerspective(img2, h_matrix, (width, height))
    print("✅ 位置合わせが完了しました。")
    return aligned_img2

def convert_to_xpm(source_path, output_path):
    command = ["magick", "convert", source_path, output_path]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, encoding='utf-8')
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False

def parse_xpm(xpm_path):
    try:
        with open(xpm_path, 'r', encoding='utf-8') as f: lines = f.readlines()
        in_data_block, data_strings = False, []
        for line in lines:
            if "{" in line: in_data_block = True
            if in_data_block:
                matches = re.findall(r'"(.*?)"', line)
                if matches: data_strings.extend(matches)
            if "};" in line: break
        
        header = data_strings[0].split()
        width, height, num_colors, cpp = map(int, header)
        color_map, color_name_to_hex = {}, {"none": "#000000", "black": "#000000", "white": "#FFFFFF"}
        color_lines = data_strings[1 : 1 + num_colors]

        for line in color_lines:
            char = line[:cpp]
            hex_match = re.search(r'#([A-Fa-f0-9]{6})', line)
            if hex_match: color = "#" + hex_match.group(1).upper()
            else:
                name_match = re.search(r'c\s+([a-zA-Z]+)', line)
                color = color_name_to_hex.get(name_match.group(1).lower(), "#000000") if name_match else "#000000"
            color_map[char] = color

        pixel_grid = data_strings[1 + num_colors:]
        return {"width": width, "height": height, "colors": color_map, "grid": pixel_grid, "cpp": cpp}
    except Exception: return None

def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def color_distance(rgb1, rgb2):
    return math.sqrt(sum([(c1 - c2) ** 2 for c1, c2 in zip(rgb1, rgb2)]))

def compare_tile_pair(tile1, tile2):
    cv2.imwrite("temp_tile1.png", tile1)
    cv2.imwrite("temp_tile2.png", tile2)
    if not convert_to_xpm("temp_tile1.png", "temp_tile.xpm") or not convert_to_xpm("temp_tile2.png", "temp_tile2.xpm"):
        return None, 0
    xpm1_data = parse_xpm("temp_tile.xpm")
    xpm2_data = parse_xpm("temp_tile2.xpm")
    if not xpm1_data or not xpm2_data:
        return None, 0
    
    colors1_rgb = {char: hex_to_rgb(color) for char, color in xpm1_data["colors"].items()}
    colors2_rgb = {char: hex_to_rgb(color) for char, color in xpm2_data["colors"].items()}
    cpp = xpm1_data["cpp"]
    
    output_diff_tile = tile1.copy()
    grid1, grid2 = xpm1_data["grid"], xpm2_data["grid"]
    tile_h, tile_w, _ = tile1.shape
    palette_diffs = 0

    for y in range(tile_h):
        for x in range(tile_w):
            if y >= len(grid1) or y >= len(grid2) or x * cpp >= len(grid1[y]) or x * cpp >= len(grid2[y]): continue
            char1, char2 = grid1[y][x*cpp:(x+1)*cpp], grid2[y][x*cpp:(x+1)*cpp]
            rgb1, rgb2 = colors1_rgb.get(char1), colors2_rgb.get(char2)
            if rgb1 and rgb2 and color_distance(rgb1, rgb2) > COLOR_THRESHOLD:
                output_diff_tile[y, x] = [0, 0, 255]
                palette_diffs += 1
                
    return output_diff_tile, palette_diffs

def compare_images_sift_xpm_tiled(img1_path, img2_path):
    print("--- SIFT+XPM 画像比較プログラム (タイリング版) ---")
    
    base_image = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    if base_image is None or img2 is None:
        print("❌ エラー: 画像ファイルの読み込みに失敗しました。")
        return

    aligned_img2 = align_images_sift(base_image, img2)
    if aligned_img2 is None: return

    print(f"\n--- ステップ2: 画像を{GRID_DIMENSIONS[0]}x{GRID_DIMENSIONS[1]}のタイルに分割して比較 ---")
    img_h, img_w, _ = base_image.shape
    tile_w = img_w // GRID_DIMENSIONS[0]
    tile_h = img_h // GRID_DIMENSIONS[1]

    final_diff_image = base_image.copy()
    total_palette_diffs = 0

    gray_aligned = cv2.cvtColor(aligned_img2, cv2.COLOR_BGR2GRAY)
    _, valid_mask = cv2.threshold(gray_aligned, 1, 255, cv2.THRESH_BINARY)

    for row in range(GRID_DIMENSIONS[1]):
        for col in range(GRID_DIMENSIONS[0]):
            print(f"  -> タイル({row+1}, {col+1})を処理中...")
            y_start, y_end = row * tile_h, (row + 1) * tile_h
            x_start, x_end = col * tile_w, (col + 1) * tile_w
            
            tile1 = base_image[y_start:y_end, x_start:x_end]
            tile2 = aligned_img2[y_start:y_end, x_start:x_end]
            
            valid_tile_mask = valid_mask[y_start:y_end, x_start:x_end]
            if cv2.countNonZero(valid_tile_mask) < 1:
                continue

            diff_tile, diff_count = compare_tile_pair(tile1, tile2)
            
            if diff_tile is not None:
                final_diff_image[y_start:y_end, x_start:x_end] = diff_tile
                total_palette_diffs += diff_count
    
    print("\n--- ステップ3: 結果の保存 ---")
    if total_palette_diffs == 0:
        print(f"✅ 位置合わせ・タイリング後、色の許容範囲(Threshold={COLOR_THRESHOLD})内で比較した結果、差分は見つかりませんでした。")
    else:
        cv2.imwrite("diff_sift_xpm_tiled.png", final_diff_image)
        print(f"🎨 合計{total_palette_diffs}ピクセルの差分を検出し、'diff_sift_xpm_tiled.png' に保存しました。")
    
    temp_files = ["temp_tile1.png", "temp_tile2.png", "temp_tile.xpm", "temp_tile2.xpm"]
    for f in temp_files:
        if os.path.exists(f): os.remove(f)
    print("\n--- プログラム終了 ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SIFTとタイリングXPMで2枚の画像を比較します。",
        epilog="使用例: python your_script_name.py before.jpg after.png"
    )
    parser.add_argument("image1_path", help="1枚目の画像ファイルパス")
    parser.add_argument("image2_path", help="2枚目の画像ファイルパス")
    args = parser.parse_args()

    if not os.path.exists(args.image1_path) or not os.path.exists(args.image2_path):
        print(f"❌ エラー: '{args.image1_path}' または '{args.image2_path}' が見つかりません。")
    else:
        compare_images_sift_xpm_tiled(args.image1_path, args.image2_path)