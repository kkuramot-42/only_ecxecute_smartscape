import cv2
import numpy as np
import math
import argparse

COLOR_THRESHOLD_MATCH = 10
CHROMA_DIFF_THRESHOLD = 100
BGR_DIFF_THRESHOLD = 15

def analyze_and_find_diffs(img1_path, img2_path):
    print("--- 差分内訳分析プログラム開始 ---")

    match_output_path = "result_shadow_matches.png"
    combined_diff_path = "result_shadow_combined.png"

    img1_color = cv2.imread(img1_path)
    img2_color = cv2.imread(img2_path)
    if img1_color is None or img2_color is None:
        print("❌ エラー: 画像ファイルの読み込みに失敗しました。")
        return

    img1_gray = cv2.cvtColor(img1_color, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2_color, cv2.COLOR_BGR2GRAY)
    try:
        sift = cv2.SIFT_create()
    except cv2.error:
        print("❌ エラー: `pip install opencv-contrib-python` を実行したか確認してください。")
        return
    keypoints1, descriptors1 = sift.detectAndCompute(img1_gray, None)
    keypoints2, descriptors2 = sift.detectAndCompute(img2_gray, None)
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(descriptors1, descriptors2, k=2)
    good_shape_matches = []
    if matches and len(matches) > 0 and len(matches[0])==2:
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good_shape_matches.append(m)
    
    final_matches = []
    patch_size = 11
    for m in good_shape_matches:
        pt1 = np.int32(keypoints1[m.queryIdx].pt); pt2 = np.int32(keypoints2[m.trainIdx].pt)
        h, w, _ = img1_color.shape; y1_min, y1_max = max(0, pt1[1]-patch_size//2), min(h, pt1[1]+patch_size//2+1); x1_min, x1_max = max(0, pt1[0]-patch_size//2), min(w, pt1[0]+patch_size//2+1)
        patch1 = img1_color[y1_min:y1_max, x1_min:x1_max]
        h, w, _ = img2_color.shape; y2_min, y2_max = max(0, pt2[1]-patch_size//2), min(h, pt2[1]+patch_size//2+1); x2_min, x2_max = max(0, pt2[0]-patch_size//2), min(w, pt2[0]+patch_size//2+1)
        patch2 = img2_color[y2_min:y2_max, x2_min:x2_max]
        if patch1.size == 0 or patch2.size == 0: continue
        avg_bgr1 = cv2.mean(patch1)[:3]; avg_bgr2 = cv2.mean(patch2)[:3]
        lab1 = cv2.cvtColor(np.uint8([[avg_bgr1]]), cv2.COLOR_BGR2LAB)[0][0]; lab2 = cv2.cvtColor(np.uint8([[avg_bgr2]]), cv2.COLOR_BGR2LAB)[0][0]
        dist = math.sqrt((float(lab1[1]) - float(lab2[1]))**2 + (float(lab1[2]) - float(lab2[2]))**2)
        if dist < COLOR_THRESHOLD_MATCH:
            final_matches.append(m)
    
    print(f"✅ マッチング完了。最終的に{len(final_matches)}個の良い一致が見つかりました。")
    match_img = cv2.drawMatches(img1_color, keypoints1, img2_color, keypoints2, final_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    
    if len(final_matches) > 10:
        src_pts = np.float32([ keypoints1[m.queryIdx].pt for m in final_matches ]).reshape(-1,1,2)
        dst_pts = np.float32([ keypoints2[m.trainIdx].pt for m in final_matches ]).reshape(-1,1,2)
        M, mask_homography = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
        h, w, _ = img1_color.shape
        img2_warped = cv2.warpPerspective(img2_color, M, (w, h))
        print("🔄 画像2を画像1の視点に変換しました。")
        print("🔍 差分の内訳を分析中...")

        diff_bgr = cv2.absdiff(img1_color, img2_warped)
        gray_bgr = cv2.cvtColor(diff_bgr, cv2.COLOR_BGR2GRAY)
        _, mask_bgr_total = cv2.threshold(gray_bgr, BGR_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)

        lab1 = cv2.cvtColor(img1_color, cv2.COLOR_BGR2LAB); lab2 = cv2.cvtColor(img2_warped, cv2.COLOR_BGR2LAB)
        diff_a = cv2.absdiff(lab1[:,:,1], lab2[:,:,1]); diff_b = cv2.absdiff(lab1[:,:,2], lab2[:,:,2])
        mask_a = diff_a > CHROMA_DIFF_THRESHOLD; mask_b = diff_b > CHROMA_DIFF_THRESHOLD
        mask_chroma_diff = np.logical_or(mask_a, mask_b)
        gray_warped = cv2.cvtColor(img2_warped, cv2.COLOR_BGR2GRAY); mask_geom = (gray_warped == 0)
        mask_chroma_and_geom = np.logical_or(mask_chroma_diff, mask_geom)
        mask_shadow_only = np.logical_and((mask_bgr_total != 0), np.logical_not(mask_chroma_and_geom))
        
        combined_diff_img = img1_color.copy()
        combined_diff_img[mask_shadow_only] = [255, 0, 0]
        combined_diff_img[mask_chroma_and_geom] = [0, 0, 255]

        cv2.imwrite(combined_diff_path, combined_diff_img)
        print(f"総合 -> 📊 全ての差分を '{combined_diff_path}' に保存しました。")

    else:
        print("⚠️ 一致する特徴点が少なすぎるため、信頼できる視点変換と差分検出を行えませんでした。")

    print("\n--- プログラム終了 ---")

def main():
    parser = argparse.ArgumentParser(description='画像間の影と形の差分を分析します。')
    parser.add_argument('image1', type=str, help='1枚目の画像ファイルパス')
    parser.add_argument('image2', type=str, help='2枚目の画像ファイルパス')
    args = parser.parse_args()
    analyze_and_find_diffs(args.image1, args.image2)

if __name__ == "__main__":
    main()
