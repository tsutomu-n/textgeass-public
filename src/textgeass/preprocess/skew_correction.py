"""Skew detection and correction utilities."""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def detect_skew(image: np.ndarray, method: str = "advanced") -> float:
    """
    画像の傾きを検出します。マルチモーダルLLM向けに最適化されています。

    Args:
        image (np.ndarray): 入力画像（グレースケールまたはカラー）。
        method (str): 傾き検出方法。'simple'、'advanced'、'text_based'のいずれか。

    Returns:
        float: 検出された傾き角度（度単位）。正の値は時計回り。
    """
    # グレースケールに変換
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # ノイズ軽減のためにガウシアンブラーを適用
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    if method == "simple":
        # 単純なHough変換による方法
        edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)

        if lines is None or len(lines) == 0:
            logger.warning("傾き検出に十分な線が見つかりませんでした。傾き補正をスキップします。")
            return 0.0

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # 水平に近い線のみを考慮（文書の場合）
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(angle) < 45:  # 水平に近い線のみ
                angles.append(angle)

        if not angles:
            return 0.0

        # 外れ値を除去してメディアンを計算
        # float型にキャストして戻り値の型を明確にする
        return float(np.median(angles))

    elif method == "text_based":
        # テキスト行に基づく方法（文書画像に最適）
        # MSER（Maximally Stable Extremal Regions）を使用してテキスト領域を検出
        mser = cv2.MSER_create()
        regions, _ = mser.detectRegions(blurred)

        if not regions:
            logger.warning("テキスト領域が検出できませんでした。傾き補正をスキップします。")
            return 0.0

        # 各領域の傾きを計算
        angles = []
        for region in regions:
            if len(region) < 5:  # 小さすぎる領域はスキップ
                continue

            # 領域の主成分分析で傾きを計算
            vx, vy, _, _ = cv2.fitLine(region, cv2.DIST_L2, 0, 0.01, 0.01)
            angle = np.degrees(np.arctan2(vy, vx))

            # 水平または垂直に近い角度のみを考慮
            if abs(angle) < 45 or abs(angle - 90) < 45 or abs(angle + 90) < 45:
                angles.append(angle)

        if not angles:
            return 0.0

        # 外れ値を除去
        angles = np.array(angles)
        q1, q3 = np.percentile(angles, [25, 75])
        iqr = q3 - q1
        filtered_angles = angles[(angles >= q1 - 1.5 * iqr) & (angles <= q3 + 1.5 * iqr)]

        if len(filtered_angles) == 0:
            return 0.0

        # float型にキャストして戻り値の型を明確にする
        return float(np.median(filtered_angles))

    else:  # 'advanced'
        # 複数の方法を組み合わせた高度な方法
        edges = cv2.Canny(blurred, 50, 150, apertureSize=3)

        # 確率的ハフ変換
        lines_p = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)

        # 標準ハフ変換
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)

        angles = []

        # 確率的ハフ変換の結果を処理
        if lines_p is not None:
            for line in lines_p:
                x1, y1, x2, y2 = line[0]
                # 水平に近い線のみを考慮
                if abs(y2 - y1) < abs(x2 - x1):
                    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                    angles.append(angle)

        # 標準ハフ変換の結果を処理
        if lines is not None:
            for line in lines:
                rho, theta = line[0]
                # 水平に近い線のみを考慮
                if abs(theta - np.pi / 2) > np.pi / 4:
                    angle = np.degrees(theta - np.pi / 2)
                    angles.append(angle)

        if not angles:
            logger.warning("傾き検出に十分な線が見つかりませんでした。傾き補正をスキップします。")
            return 0.0

        # 外れ値を除去
        angles = np.array(angles)
        q1, q3 = np.percentile(angles, [25, 75])
        iqr = q3 - q1
        filtered_angles = angles[(angles >= q1 - 1.5 * iqr) & (angles <= q3 + 1.5 * iqr)]

        if len(filtered_angles) == 0:
            return 0.0

        # float型にキャストして戻り値の型を明確にする
        skew_angle = float(np.median(filtered_angles))
        logger.info(f"検出された傾き角度: {skew_angle:.2f}度")
        return skew_angle


def rotate_image(
    image: np.ndarray,
    angle: float,
    border_mode: int = cv2.BORDER_CONSTANT,
    border_value: int = 255,
) -> np.ndarray:
    """
    画像を指定された角度で回転させます。マルチモーダルLLM向けに最適化されています。

    Args:
        image (np.ndarray): 回転させる画像。
        angle (float): 回転角度（度単位）。正の値は時計回りに回転。
        border_mode (int): 境界外の画素をどのように扱うかを指定。
            cv2.BORDER_CONSTANT: 指定した色で埋める
            cv2.BORDER_REPLICATE: 端の画素を複製
        border_value (int): border_modeがBORDER_CONSTANTの場合の塗りつぶし色。
            デフォルトは白（255）。

    Returns:
        np.ndarray: 回転後の画像。元の画像と同じサイズを維持。
    """
    # 角度が非常に小さい場合は回転をスキップ
    if abs(angle) < 0.1:
        logger.info("傾き角度が非常に小さいため（{:.2f}度）、回転をスキップします".format(angle))
        return image

    # 画像の中心を計算
    h, w = image.shape[:2]
    center = (w // 2, h // 2)

    # 回転行列を計算
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # 回転後の画像サイズを計算（黒い部分を最小化するため）
    cos = np.abs(rotation_matrix[0, 0])
    sin = np.abs(rotation_matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    # 回転行列を調整して、画像が中央に配置されるようにする
    rotation_matrix[0, 2] += (new_w / 2) - center[0]
    rotation_matrix[1, 2] += (new_h / 2) - center[1]

    # 画像を回転
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,  # 高品質な補間
        borderMode=border_mode,
        borderValue=(border_value, border_value, border_value) if len(image.shape) == 3 else border_value,
    )

    # 元のサイズにクロップ（または必要に応じてパディング）
    # これにより、回転後も元のサイズを維持
    final_image = np.ones_like(image) * border_value

    # 中央に配置
    y_offset = max(0, (final_image.shape[0] - rotated.shape[0]) // 2)
    x_offset = max(0, (final_image.shape[1] - rotated.shape[1]) // 2)

    # 回転画像が元の画像より大きい場合は中央部分を切り出す
    if rotated.shape[0] > final_image.shape[0] or rotated.shape[1] > final_image.shape[1]:
        y_src = max(0, (rotated.shape[0] - final_image.shape[0]) // 2)
        x_src = max(0, (rotated.shape[1] - final_image.shape[1]) // 2)
        h_copy = min(final_image.shape[0], rotated.shape[0] - y_src)
        w_copy = min(final_image.shape[1], rotated.shape[1] - x_src)

        final_image[:h_copy, :w_copy] = rotated[y_src : y_src + h_copy, x_src : x_src + w_copy]
    else:
        # 回転画像が元の画像より小さい場合は中央に配置
        h_copy = min(final_image.shape[0] - y_offset, rotated.shape[0])
        w_copy = min(final_image.shape[1] - x_offset, rotated.shape[1])

        if y_offset + h_copy <= final_image.shape[0] and x_offset + w_copy <= final_image.shape[1]:
            final_image[y_offset : y_offset + h_copy, x_offset : x_offset + w_copy] = rotated[:h_copy, :w_copy]

    logger.info(f"画像を{angle:.2f}度回転しました")
    return final_image


def correct_skew(image: np.ndarray, method: str = "advanced") -> np.ndarray:
    """
    画像の傾きを自動検出して補正します。

    Args:
        image (np.ndarray): 入力画像
        method (str): 傾き検出方法。'simple'、'advanced'、'text_based'のいずれか。

    Returns:
        np.ndarray: 傾き補正後の画像
    """
    # 傾き角度を検出
    angle = detect_skew(image, method)

    # 傾きが小さすぎる場合は補正しない
    if abs(angle) < 0.5:
        logger.info(f"傾きが小さすぎるため（{angle:.2f}度）、補正をスキップします")
        return image

    # 検出された角度の逆方向に回転して補正
    return rotate_image(image, -angle)
