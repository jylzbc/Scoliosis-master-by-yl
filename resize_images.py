import argparse
import glob
import os
import os.path as path
import shutil

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.io

import folders as f
import utils.bi_resize as br
import fliplr_and_points

def list_images(folder, exts=("*.jpg", "*.png", "*.jpeg")):
    files = []
    for e in exts:
        files.extend(glob.glob(path.join(folder, e)))
    return sorted(files)

def resize_save(dst_wh, img_folder, mat_folder,
                save_img_folder, save_label_folder=None, plot=False):
    
    img_paths = list_images(img_folder)
    for img_path in img_paths:
        img_name  = path.basename(img_path)     
        base_name = path.splitext(img_name)[0]  

        cv_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        resized_img, rec = br.resize_img(cv_img, dst_wh)
        cv2.imwrite(path.join(save_img_folder, img_name), resized_img)
        print(path.join(save_img_folder, img_name))

        if mat_folder is None:
            continue

        cand1 = path.join(mat_folder, base_name + ".mat")
        cand2 = path.join(mat_folder, img_name  + ".mat")

        if   path.exists(cand1):
            mat_path = cand1
        elif path.exists(cand2):
            mat_path = cand2
        else:
            print(f"[WARN] label missing: {cand1} or {cand2}, skip.")
            continue

        pts = scipy.io.loadmat(mat_path)["p2"]               
        resized_pts = np.array([br.resize_pt(xy, rec) for xy in pts],
                               dtype=np.int32)

        if save_label_folder is not None:
            np.save(path.join(save_label_folder, img_name + ".npy"),
                    resized_pts)

        if plot:
            _plot_image(resized_img, resized_pts)


def _plot_image(img, pts):
    xs, ys = zip(*pts)
    plt.imshow(img, cmap="gray")
    plt.scatter(xs, ys, c="yellow", s=10)
    plt.axis("off")
    plt.show()
    plt.clf()
def less_head(img_folder, ratio=0.15):
    for fp in list_images(img_folder):
        img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        h = img.shape[0]
        img = img[int(ratio*h): int((1-ratio)*h), :]
        cv2.imwrite(fp, img)


def crop(img_folder, top=88, left=32, h=752, w=256):
    for fp in list_images(img_folder):
        img = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
        img = img[top:top+h, left:left+w]
        cv2.imwrite(fp, img)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    if args.clean:
        print("Remove all generated folders")
        for p in [f.resize_train_img, f.resize_train_label,
                  f.resize_test_img,  f.resize_test_label,
                  f.resize_submit_test_img, f.resize_trainval_img,
                  f.resize_trainval_label, f.train_img_flip,
                  f.train_mat_flip, f.val_img_flip, f.val_mat_flip]:
            shutil.rmtree(p, ignore_errors=True)

    for p in [f.resize_train_img, f.resize_train_label,
              f.resize_test_img,  f.resize_test_label,
              f.resize_submit_test_img, f.resize_trainval_img,
              f.resize_trainval_label]:
        os.makedirs(p, exist_ok=True)

    # Submit-test
    resize_save((384, 1120), f.submit_test_img, None,
                f.resize_submit_test_img)

    print("flip lr")
    fliplr_and_points.main()         

    # Train-val
    resize_save((256, 752), f.train_img, f.train_mat,
                f.resize_trainval_img, f.resize_trainval_label)
    resize_save((256, 752), f.val_img, f.val_mat,
                f.resize_trainval_img, f.resize_trainval_label)
    resize_save((256, 752), f.train_img_flip, f.train_mat_flip,
                f.resize_trainval_img, f.resize_trainval_label)
    resize_save((256, 752), f.val_img_flip, f.val_mat_flip,
                f.resize_trainval_img, f.resize_trainval_label)

    # Training-only
    resize_save((256, 752), f.train_img, f.train_mat,
                f.resize_train_img, f.resize_train_label)
    resize_save((256, 752), f.train_img_flip, f.train_mat_flip,
                f.resize_train_img, f.resize_train_label)

    # Validation
    resize_save((256, 752), f.val_img, f.val_mat,
                f.resize_test_img, f.resize_test_label)