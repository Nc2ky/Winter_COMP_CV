import cv2
import numpy as np
import matplotlib.pyplot as plt
def matchPics(I1, I2):
    # Given two images I1 and I2, perform SIFT matching to find candidate match pairs

    ### YOUR CODE HERE
    ### You can use skimage or OpenCV to perform SIFT matching
    # Convert to uint8 if input is float


        # --- Convert to uint8 early (works for float64, float32, etc.) ---
    if I1.dtype != np.uint8:
        I1 = (I1 * 255).clip(0, 255).astype(np.uint8)
    if I2.dtype != np.uint8:
        I2 = (I2 * 255).clip(0, 255).astype(np.uint8)

    # --- Convert to grayscale only if 3-channel ---
    if I1.ndim == 3:
        I1g = cv2.cvtColor(I1, cv2.COLOR_RGB2GRAY)
    else:
        I1g = I1

    if I2.ndim == 3:
        I2g = cv2.cvtColor(I2, cv2.COLOR_RGB2GRAY)
    else:
        I2g = I2

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(I1g, None)
    kp2, des2 = sift.detectAndCompute(I2g, None)

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    raw_matches = bf.knnMatch(des1, des2, k=2)

    good_matches = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    locs1 = np.array([[kp.pt[1], kp.pt[0]] for kp in kp1])
    locs2 = np.array([[kp.pt[1], kp.pt[0]] for kp in kp2])
    matches = np.array([[m.queryIdx, m.trainIdx] for m in good_matches], dtype=int)

    if matches.size == 0:
        matches = np.zeros((0,2), dtype=int)

    return matches, locs1, locs2

def computeH_ransac(matches, locs1, locs2):

    # Compute the best fitting homography using RANSAC given a list of matching pairs
    
    ### YOUR CODE HERE
    ### You should implement this function using Numpy only
    num_iter = 1000
    thresh = 4.0

    if matches.shape[0] < 4:
        bestH = np.eye(3)
        inliers = np.array([], dtype=int)
        return bestH, inliers

    pts1_all = locs1[matches[:, 0], :]  # source points
    pts2_all = locs2[matches[:, 1], :]  # destination points
    n = matches.shape[0]

    bestH = np.eye(3)
    best_inliers = np.array([], dtype=int)
    best_count = 0

    for _ in range(num_iter):
        idx = np.random.choice(n, 4, replace=False)
        p1 = pts1_all[idx]
        p2 = pts2_all[idx]

        A = []
        for i in range(4):
            y, x = p1[i, 0], p1[i, 1]
            v, u = p2[i, 0], p2[i, 1]
            A.append([-x, -y, -1,  0,  0,  0, u*x, u*y, u])
            A.append([ 0,  0,  0, -x, -y, -1, v*x, v*y, v])
        A = np.asarray(A)

        _, _, Vt = np.linalg.svd(A)
        H = Vt[-1].reshape(3, 3)

        if np.abs(H[2, 2]) < 1e-12:
            continue
        H = H / H[2, 2]

        pts1_xy = np.stack([pts1_all[:, 1], pts1_all[:, 0]], axis=1)  # (x,y) = (col,row)
        pts1_h  = np.hstack([pts1_xy, np.ones((n, 1))])
        proj = (H @ pts1_h.T).T                           # Nx3
        w = proj[:, 2]

        valid = np.abs(w) > 1e-12
        proj_xy = np.zeros((n, 2))
        proj_xy[valid] = proj[valid, :2] / w[valid, None]
        proj_xy[~valid] = 1e9
        pts2_xy = np.stack([pts2_all[:,1], pts2_all[:,0]], axis=1)  # (col,row)
        err = np.linalg.norm(proj_xy - pts2_xy, axis=1)
        cur_inliers = np.where(err < thresh)[0]
        cur_count = cur_inliers.size

        if cur_count > best_count:
            best_count = cur_count
            best_inliers = cur_inliers
            bestH = H

    if best_inliers.size >= 4:
        p1 = pts1_all[best_inliers]
        p2 = pts2_all[best_inliers]

        A = []
        for i in range(p1.shape[0]):
            y, x = p1[i, 0], p1[i, 1]   # (row, col) -> (y, x)
            v, u = p2[i, 0], p2[i, 1]   # (row, col) -> (y, x) so u=col, v=row
            A.append([-x, -y, -1,  0,  0,  0, u*x, u*y, u])
            A.append([ 0,  0,  0, -x, -y, -1, v*x, v*y, v])
        A = np.asarray(A)

        _, _, Vt = np.linalg.svd(A)
        H = Vt[-1].reshape(3, 3)
        if np.abs(H[2, 2]) > 1e-12:
            bestH = H / H[2, 2]

    inliers = best_inliers
    
    ### END YOUR CODE

    return bestH, inliers

def compositeH(H, template, img):

    # Create a compositie image after warping the template image on top
    # of the image using homography


    #Create mask of same size as template
    h_t, w_t = template.shape[:2]
    h_i, w_i = img.shape[:2]
    mask = np.ones((h_t, w_t), dtype=np.float32)

    #Warp mask by appropriate homography
    warped_mask = cv2.warpPerspective(mask, H, (w_i, h_i))

    #Warp template by appropriate homography
    warped_template = cv2.warpPerspective(template, H, (w_i, h_i))

    #Use mask to combine the warped template and the image
    composite_img = img.copy()
    mask_bool = warped_mask > 0

    if composite_img.ndim == 3:
        composite_img[mask_bool, :] = warped_template[mask_bool, :]
    else:
        composite_img[mask_bool] = warped_template[mask_bool]
    
    return composite_img
