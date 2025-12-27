import os
import os.path as path
import glob

import cv2
import numpy as np
import scipy.io

import folders as f


def list_images(folder, exts=("*.jpg", "*.png", "*.jpeg")):
    files = []
    for e in exts:
        files.extend(glob.glob(path.join(folder, e)))
    return sorted(files)


def flip_lr(img_folder, mat_folder, save_img_folder, save_mat_folder):
    os.makedirs(save_img_folder, exist_ok=True)
    os.makedirs(save_mat_folder, exist_ok=True)

    img_paths = list_images(img_folder)
    for img_path in img_paths:
        img_name  = path.basename(img_path)
        base_name = path.splitext(img_name)[0]
        ext       = path.splitext(img_name)[1]        
        cand1 = path.join(mat_folder, base_name + ".mat")
        cand2 = path.join(mat_folder, img_name  + ".mat")

        if   path.exists(cand1):
            mat_path = cand1
        elif path.exists(cand2):
            mat_path = cand2
        else:
            print(f"[WARN] label missing: {cand1} or {cand2}, skip.")
            continue

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        pts = scipy.io.loadmat(mat_path)["p2"]

        # Flip
        img_flip = cv2.flip(img, 1)
        h, w = img.shape
        pts_flip = pts.copy()
        pts_flip[:, 0] = w - pts[:, 0]

        # Save
        save_img = path.join(save_img_folder, base_name + "_flip" + ext)
        save_mat = path.join(save_mat_folder, base_name + "_flip.mat")
        cv2.imwrite(save_img, img_flip)
        scipy.io.savemat(save_mat, {"p2": pts_flip})
        print(save_img)


def main():
    flip_lr(f.train_img, f.train_mat, f.train_img_flip, f.train_mat_flip)
    flip_lr(f.val_img,   f.val_mat,   f.val_img_flip,   f.val_mat_flip)


if __name__ == "__main__":
    main()