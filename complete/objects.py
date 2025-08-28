import cv2
import numpy as np
import argparse

def align_images(img1, img2):
    print("ステップ1: 視点のブレを補正しています (高精度化)...")
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
    
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    if descriptors1 is None or descriptors2 is None:
        print("警告: 特徴量記述子を計算できませんでした。位置合わせをスキップします。")
        return img2, np.zeros_like(img1)

    matches = flann.knnMatch(descriptors1, descriptors2, k=2)
    
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    MIN_MATCH_COUNT = 10
    if len(good_matches) < MIN_MATCH_COUNT:
        print(f"警告: 十分な特徴点が見つかりませんでした ({len(good_matches)}/{MIN_MATCH_COUNT})。位置合わせをスキップします。")
        return img2, np.zeros_like(img1)
        
    points1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    points2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    
    h, mask = cv2.findHomography(points2, points1, cv2.RANSAC, 5.0)
    
    if h is None:
        print("警告: ホモグラフィを計算できませんでした。位置合わせをスキップします。")
        return img2, np.zeros_like(img1)

    height, width, channels = img1.shape
    aligned_img2 = cv2.warpPerspective(img2, h, (width, height))
    shift_diff_img = cv2.absdiff(img2, aligned_img2)
    
    return aligned_img2, shift_diff_img

def normalize_illumination(img1, img2):
    print("ステップ2: 照明の変化を補正しています...")
    lab2 = cv2.cvtColor(img2, cv2.COLOR_BGR2LAB)
    l2, a2, b2 = cv2.split(lab2)
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
    l2_clahe = clahe.apply(l2)
    lab2_normalized = cv2.merge([l2_clahe, a2, b2])
    normalized_img2 = cv2.cvtColor(lab2_normalized, cv2.COLOR_LAB2BGR)
    illumination_diff_img = cv2.absdiff(img2, normalized_img2)
    return normalized_img2, illumination_diff_img

def find_object_changes(img1, img2, grid_size=64, color_threshold=25, min_area=100):
    print(f"ステップ3: 物体の変化を検出しています (LAB色空間, グリッド={grid_size}, 閾値={color_threshold})...")
    
    lab1 = cv2.cvtColor(img1, cv2.COLOR_BGR2LAB)
    lab2 = cv2.cvtColor(img2, cv2.COLOR_BGR2LAB)
    
    height, width, _ = img1.shape
    cell_height = height // grid_size
    cell_width = width // grid_size
    
    change_mask = np.zeros((height, width), dtype="uint8")
    
    for r in range(grid_size):
        for c in range(grid_size):
            y1, y2 = r * cell_height, (r + 1) * cell_height
            x1, x2 = c * cell_width, (c + 1) * cell_width
            
            cell1 = lab1[y1:y2, x1:x2]
            cell2 = lab2[y1:y2, x1:x2]
            
            if cell1.size == 0 or cell2.size == 0:
                continue
            
            avg_color1 = np.array(cv2.mean(cell1)[:3])
            avg_color2 = np.array(cv2.mean(cell2)[:3])
            
            color_dist = np.linalg.norm(avg_color1 - avg_color2)
            
            if color_dist > color_threshold:
                cv2.rectangle(change_mask, (x1, y1), (x2, y2), 255, -1)

    kernel = np.ones((5, 5), np.uint8)
    mask_opened = cv2.morphologyEx(change_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask_closed = cv2.morphologyEx(mask_opened, cv2.MORPH_CLOSE, kernel, iterations=3)

    contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    result_img = img1.copy()
    detected_count = 0
    
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
            
        x, y, w, h = cv2.boundingRect(contour)
        
        cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 0, 255), 3)
        detected_count += 1

    if detected_count > 0:
        print(f"{detected_count}箇所の変化を検出しました。")
    else:
        print("変化は検出されませんでした。")

    return result_img

def process_images(path1, path2):
    print("処理を開始します。")
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)
    if img1 is None or img2 is None:
        print("エラー: 画像を読み込めませんでした。")
        return

    if img1.shape != img2.shape:
        print("注意: 入力画像のサイズが異なります。img2をimg1のサイズにリサイズします。")
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    aligned_img2, shift_diff_img = align_images(img1, img2)
    
    normalized_img1, _ = normalize_illumination(img1, img1) 
    normalized_img2, illumination_diff_img = normalize_illumination(img1, aligned_img2)

    object_change_img = find_object_changes(
        normalized_img1, 
        normalized_img2,
        grid_size=64,
        color_threshold=25
    )
    cv2.imwrite('result_3_final_detection.png', object_change_img)
    print("最終的な物体変化の検出画像を 'result_3_final_detection.png' に保存しました。")
    
    print("\n処理が完了しました。")


def main():
    parser = argparse.ArgumentParser(description='高精度な画像比較を行います。')
    parser.add_argument('image1', type=str, help='1枚目の画像ファイルパス')
    parser.add_argument('image2', type=str, help='2枚目の画像ファイルパス')
    args = parser.parse_args()

    process_images(args.image1, args.image2)

if __name__ == '__main__':
    main()




# import cv2
# import numpy as np
# import argparse

# def align_images(img1, img2):
#     print("ステップ1: 視点のブレを補正しています (高精度化)...")
#     gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
#     gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

#     try:
#         sift = cv2.SIFT_create()
#     except cv2.error:
#         print("エラー: opencv-contrib-python が必要です。 pip install opencv-contrib-python")
#         return img2, np.zeros_like(img1)

#     keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
#     keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
    
#     FLANN_INDEX_KDTREE = 1
#     index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
#     search_params = dict(checks=50)
#     flann = cv2.FlannBasedMatcher(index_params, search_params)
    
#     if descriptors1 is None or descriptors2 is None:
#         print("警告: 特徴量記述子を計算できませんでした。位置合わせをスキップします。")
#         return img2, np.zeros_like(img1)

#     try:
#         matches = flann.knnMatch(descriptors1, descriptors2, k=2)
#     except cv2.error:
#         print("警告: 特徴点のマッチングに失敗しました。")
#         return img2, np.zeros_like(img1)

#     good_matches = []
#     for match_pair in matches:
#         if len(match_pair) == 2:
#             m, n = match_pair
#             if m.distance < 0.75 * n.distance:
#                 good_matches.append(m)

#     MIN_MATCH_COUNT = 10
#     if len(good_matches) < MIN_MATCH_COUNT:
#         print(f"警告: 十分な特徴点が見つかりませんでした ({len(good_matches)}/{MIN_MATCH_COUNT})。")
#         return img2, np.zeros_like(img1)
        
#     points1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
#     points2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    
#     h, mask = cv2.findHomography(points2, points1, cv2.RANSAC, 5.0)
    
#     if h is None:
#         print("警告: ホモグラフィを計算できませんでした。")
#         return img2, np.zeros_like(img1)

#     height, width, channels = img1.shape
#     aligned_img2 = cv2.warpPerspective(img2, h, (width, height))
#     shift_diff_img = cv2.absdiff(img2, aligned_img2)
    
#     return aligned_img2, shift_diff_img

# def normalize_illumination(img):
#     print("ステップ2: 照明の変化を補正しています...")
#     lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
#     l, a, b = cv2.split(lab)
#     clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
#     l_clahe = clahe.apply(l)
#     lab_normalized = cv2.merge([l_clahe, a, b])
#     normalized_img = cv2.cvtColor(lab_normalized, cv2.COLOR_LAB2BGR)
#     return normalized_img

# def find_object_changes(base_img, norm_img1, norm_img2, grid_size=64, color_threshold=25, min_area=100):
#     print(f"ステップ3: 物体の変化を検出し、出現/消失を分類しています...")
    
#     lab1 = cv2.cvtColor(norm_img1, cv2.COLOR_BGR2LAB)
#     lab2 = cv2.cvtColor(norm_img2, cv2.COLOR_BGR2LAB)
    
#     height, width, _ = base_img.shape
#     cell_height = height // grid_size
#     cell_width = width // grid_size
    
#     change_mask = np.zeros((height, width), dtype="uint8")
    
#     for r in range(grid_size):
#         for c in range(grid_size):
#             y1, y2 = r * cell_height, (r + 1) * cell_height
#             x1, x2 = c * cell_width, (c + 1) * cell_width
#             cell1, cell2 = lab1[y1:y2, x1:x2], lab2[y1:y2, x1:x2]
#             if cell1.size == 0 or cell2.size == 0: continue
            
#             avg_color1 = np.array(cv2.mean(cell1)[:3])
#             avg_color2 = np.array(cv2.mean(cell2)[:3])
            
#             if np.linalg.norm(avg_color1 - avg_color2) > color_threshold:
#                 cv2.rectangle(change_mask, (x1, y1), (x2, y2), 255, -1)

#     kernel = np.ones((5, 5), np.uint8)
#     mask_opened = cv2.morphologyEx(change_mask, cv2.MORPH_OPEN, kernel, iterations=2)
#     mask_closed = cv2.morphologyEx(mask_opened, cv2.MORPH_CLOSE, kernel, iterations=3)

#     contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
#     norm_gray1 = cv2.cvtColor(norm_img1, cv2.COLOR_BGR2GRAY)
#     norm_gray2 = cv2.cvtColor(norm_img2, cv2.COLOR_BGR2GRAY)
    
#     diff_appeared = cv2.subtract(norm_gray2, norm_gray1)
#     diff_disappeared = cv2.subtract(norm_gray1, norm_gray2)

#     result_img = base_img.copy()
#     appeared_count = 0
#     disappeared_count = 0
    
#     for contour in contours:
#         if cv2.contourArea(contour) < min_area:
#             continue
        
#         contour_mask = np.zeros(norm_gray1.shape, dtype="uint8")
#         cv2.drawContours(contour_mask, [contour], -1, 255, -1)
        
#         mean_app = cv2.mean(diff_appeared, mask=contour_mask)[0]
#         mean_dis = cv2.mean(diff_disappeared, mask=contour_mask)[0]
        
#         x, y, w, h = cv2.boundingRect(contour)
        
#         if mean_app > mean_dis:
#             cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
#             cv2.putText(result_img, 'Appeared', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
#             appeared_count += 1
#         else:
#             cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 0, 255), 3)
#             cv2.putText(result_img, 'Disappeared', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
#             disappeared_count += 1

#     if (appeared_count + disappeared_count) > 0:
#         print(f"出現: {appeared_count}箇所, 消失: {disappeared_count}箇所の変化を検出しました。")
#     else:
#         print("変化は検出されませんでした。")

#     return result_img

# def process_images(path1, path2):
#     print("処理を開始します。")
#     img1 = cv2.imread(path1)
#     img2 = cv2.imread(path2)
#     if img1 is None or img2 is None:
#         print("エラー: 画像を読み込めませんでした。")
#         return

#     if img1.shape != img2.shape:
#         print("注意: 入力画像のサイズが異なります。img2をimg1のサイズにリサイズします。")
#         img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

#     aligned_img2, _ = align_images(img1, img2)
    
#     normalized_img1 = normalize_illumination(img1) 
#     normalized_img2 = normalize_illumination(aligned_img2)

#     object_change_img = find_object_changes(
#         img1,
#         normalized_img1, 
#         normalized_img2,
#         grid_size=64,
#         color_threshold=25,
#         min_area=150
#     )
#     cv2.imwrite('result_object_detection.png', object_change_img)
#     print("最終的な物体変化の検出画像を 'result_object_detection.png' に保存しました。")
    
#     print("\n処理が完了しました。")


# def main():
#     parser = argparse.ArgumentParser(description='高精度な画像比較を行い、出現・消失を分類します。')
#     parser.add_argument('image1', type=str, help='1枚目の画像ファイルパス（変更前）')
#     parser.add_argument('image2', type=str, help='2枚目の画像ファイルパス（変更後）')
#     args = parser.parse_args()

#     process_images(args.image1, args.image2)

# if __name__ == '__main__':
#     main()