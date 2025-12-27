"""
Run this script to train the spine keypoint network
"""
import numpy as np
import load_utils
import spine_augmentation as aug
import confidence_map as cmap
import loss as l
import part_affinity_field_net
import ladder_shufflenet
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import torch
import os.path as path
import torchvision
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from datetime import datetime
import folders as f
import os
import argparse

def save_grid_images(img, gau, name):
    # gau = F.interpolate(gau, size=(img.size(2), img.size(3)), mode="bilinear")
    gau_img = torch.cat((gau, img), dim=0)
    gau_img = torchvision.utils.make_grid(gau_img, nrow=batch_size)

    npimg = gau_img.detach().cpu().numpy()
    npimg = np.clip(npimg, 0., 1.)
    npimg = np.transpose(npimg, (1, 2, 0))
    npimg = (npimg*255.).astype(np.uint8)
    # npimg = cv2.resize(npimg, None, fx=4, fy=4)  # Gaussian
    cv2.imwrite(path.join(f.train_results, "%s.jpg" % name), npimg)

def label_normalize_flatten(batch_labels, batch_imgs):
    """
    Normalize pts to [0,1] for training the prediction network
    :param batch_labels:
    :param batch_imgs:
    :return:
    """
    hw = np.asarray(batch_imgs).shape[2:4]
    bl = np.array(batch_labels, np.float32)
    # Normalization
    bl[:, :, 0] = bl[:, :, 0] / hw[1]
    bl[:, :, 1] = bl[:, :, 1] / hw[0]
    # Flatten
    bl = bl.reshape((bl.shape[0], -1))
    return bl


def plot_norm_pts(batch_imgs, batch_norm_pts, name):
    hw = batch_imgs.shape[2:4]
    plt.style.use('grayscale')
    batch_norm_pts = batch_norm_pts.detach().cpu().numpy()
    batch_norm_pts = batch_norm_pts.reshape((batch_imgs.shape[0], 68, 2))  # Batchsize, joints*4, xy
    for i in range(batch_imgs.shape[0]):
        img = batch_imgs[i,0]  # NCHW -> HW
        # img = np.repeat(img[..., np.newaxis], 3, axis=2)  # HWC
        img = img / 255.
        plt_img = Image.fromarray(img)
        plt.imshow(plt_img)

        xy_list = batch_norm_pts[i]  # [J][XY]
        xy_list *= np.array((hw[1], hw[0]), np.float32)
        x_list, y_list = np.transpose(xy_list, axes=[1, 0]).tolist()  # [XY][J]
        plt.scatter(x_list, y_list, color='yellow', s=9)
        for j in range(len(x_list)):
            plt.annotate(j, (x_list[j], y_list[j]), color='red', size=5)
        plt.axis("off")
        plt.savefig(path.join(f.train_results, "%s_%d_pts.jpg" % (name, i)), dpi=400)
        plt.clf()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train network.')
    parser.add_argument('-s', type=int, default=4, help='batch size')
    parser.add_argument("--trainval", action='store_true', default=False)
    parser.add_argument("--lr", type=float, default=0.001, help="initial learning rate")
    parser.add_argument("--patience", type=int, default=5000, help="patience for decrease lr on plateau")
    args = parser.parse_args()

    os.makedirs(f.train_results, exist_ok=True)
    os.makedirs(f.checkpoint, exist_ok=True)

    net = ladder_shufflenet.LadderModelAdd()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU not available")
    batch_size = args.s
    print("Training with batch size: %d" % batch_size)
    if args.trainval:  # Final training, use train and val set
        train_data_loader = load_utils.train_loader(batch_size, use_trainval=True)
        print("--- Using [train, val] set as training set!")
    else:
        train_data_loader = load_utils.train_loader(batch_size)
    test_data_loader = load_utils.test_loader(batch_size)
    device = torch.device("cuda")


    # Load checkpoint
    # If in trainval mode, no "trainval" checkpoint found,
    # and the checkpoint for "train" mode exists,
    # then load the "train" checkpoint for "trainval" training
    if not args.trainval:
        save_path = f.checkpoint_heat_path
        if path.exists(save_path):
            net.load_state_dict(torch.load(save_path))
            print("Model loaded")
        else:
            print("New model created")
    else: # Trainval mode
        save_path = f.checkpoint_heat_trainval_path
        if path.exists(save_path):
            net.load_state_dict(torch.load(save_path))
            print("Load model weights from [trainval] checkpoint")
        elif path.exists(f.checkpoint_heat_path):
            net.load_state_dict(torch.load(f.checkpoint_heat_path))
            print("No [trainval] checkpoint but [train] checkpoint exists. Load [train]")
        else:
            print("No [trainval] or [train] checkpoint, training [train, val] from scratch")

    net.cuda().train()

    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=args.patience, verbose=True)  # Be patient for n steps

    step = 0
    for train_imgs, train_labels, *rest in train_data_loader:
        train_imgs, train_labels = aug.augment_batch_img(train_imgs, train_labels)
        cm = cmap.ConfidenceMap()
        # Classify labels as (top left, top right, bottom left, bottom right, left center, right center)
        heat_scale = 1
        # scaled_pts = np.array(train_labels) / heat_scale  # Scale points to heatmap size
        # for b, pts in enumerate(scaled_pts):
        #     sigmas = cm._compute_sigmas(pts)  # 长度 = 关键点数
        #     print(f"[Batch {b}] adaptive sigmas:", sigmas)

        heat_hw = np.asarray(train_imgs).shape[1:3]
        NCHW_corner_gau = cm.batch_gaussian_split_corner(train_imgs, train_labels, heat_scale)
        NCHW_center_gau = cm.batch_gaussian_LRCenter(train_imgs, train_labels, heat_scale)
        NCHW_c_lines = cm.batch_lines_LRCenter(heat_hw, train_labels, heat_scale)
        # NCHW_c_lines = cm.batch_paf_vector_LRCenter(heat_hw, train_labels, heat_scale)
        NCHW_first_lrpt = cm.batch_gaussian_first_lrpt(train_imgs, train_labels)
        NCHW_paf = NCHW_c_lines
        NCHW_pcm = np.concatenate((NCHW_corner_gau, NCHW_center_gau, NCHW_first_lrpt), axis=1)

        # NCHW_t_lines = cm.batch_lines_LRTop(heat_hw, train_labels)
        # NCHW_b_lines = cm.batch_lines_LRBottom(heat_hw, train_labels)
        # NCHW_last_lrpt = cm.batch_gaussian_last_lrpt(train_imgs, train_labels)
        
        # NCHW_spine_mask = cm.batch_spine_mask(heat_hw, train_labels)

        optimizer.zero_grad()
        criterion = nn.MSELoss()

        crit_pcm = l.CharbonnierLoss()
        uncert = l.UncertaintyWeight(num_tasks=2).cuda()

        # To numpy, NCHW. normalize to [0, 1]
        train_imgs = np.asarray(train_imgs, np.float32)[:, np.newaxis, :, :] / 255.0
        # Normalize train labels to [0, 1] to predict them directly
        # norm_labels = label_normalize_flatten(train_labels, train_imgs)
        # To tensor
        train_imgs = torch.from_numpy(np.asarray(train_imgs)).cuda()
        tensor_gt_pcm = torch.from_numpy(np.asarray(NCHW_pcm)).cuda()
        tensor_gt_paf = torch.from_numpy(np.asarray(NCHW_paf)).cuda()
        # tensor_gt_mask = torch.from_numpy(np.asarray(NCHW_spine_mask)).cuda()

        res_dict = net(train_imgs)
        out_pcm, out_paf = res_dict["pcm"], res_dict["paf"]

        # A
        # L_pcm = crit_pcm(out_pcm, tensor_gt_pcm)

        # B
        L_pcm = l.heatmap_kl_loss(out_pcm, tensor_gt_pcm, tau=1.0)
        with torch.no_grad():
            gt_xy_norm = l.soft_argmax_2d(tensor_gt_pcm, beta=120.0)  
        pred_xy = l.soft_argmax_2d(out_pcm, beta=120.0)               
        L_coord = F.l1_loss(pred_xy, gt_xy_norm)
        L_smooth = l.bending_energy_loss(pred_xy, idx_order=None)

        # C
        # L_pcm_adapt = l.pcm_adaptive_mse(out_pcm, tensor_gt_pcm, gamma=2.0)
        # L_cons = l.flip_self_consistency_l1(out_pcm, channel_map=None)

        # D
        # l_paf = l.cosine_paf_loss(out_paf, tensor_gt_paf)

        # E
        L_paf = l.angular_huber_paf_loss(out_paf, tensor_gt_paf, delta=0.1)

        # F
        L_pafDC = l.paf_div_curl_regularizer(out_paf, gt_paf=tensor_gt_paf, alpha=1.0, beta=1.0)

        # A-D
        # loss_charcos = uncert(l_pcm, l_pcm)
        # B-D
        # loss_KLcos = L_pcm + 0.5 * L_coord + 0.05 * L_smooth + 0.2 * L_paf
        # C-D
        # loss_adaptcos = L_pcm_adapt + 0.1 * L_cons + 0.2 * L_paf
        # A-E
        # loss_charhuber = L_pcm + 0.2 * L_paf
        # B-E
        # loss_KLhuber = L_pcm + 0.5 * L_coord + 0.05 * L_smooth + 0.2 * L_paf
        # C-E
        # loss_adapthuber = L_pcm_adapt + 0.1 * L_cons + 0.2 * L_paf
        # A-F
        # loss_chardiv = uncert(L_pcm, L_pafDC)  
        # B-F
        # loss_KLdiv = L_pcm + 0.5 * L_coord + 0.05 * L_smooth + 0.2 * L_paf + 0.1 * L_pafDC
        # C-F
        # loss_adaptdiv = L_pcm_adapt + 0.1 * L_cons + 0.2 * L_pafDC
        # A-E-F
        # loss_charhuberdiv = L_pcm + 0.1 * L_paf + 0.1 * L_pafDC
        # C-E-F
        # loss_adapthuberdiv = L_pcm_adapt + 0.1 * L_cons + 0.2 * L_paf + 0.1 * L_pafDC

        # B1-E (B1 + E)
        # loss_KLhuberdiv = L_pcm + 0.1 * L_paf
        # B1-F (B1 + F)
        # loss_KLhuberdiv = L_pcm + 0.1 * L_pafDC
        # B1-E-F (B1 + E + F)
        # loss_KLhuberdiv = L_pcm + 0.1 * L_paf + 0.1 * L_pafDC

        # B2-E (B2 + E)
        # loss_KLhuberdiv = 0.5 * L_coord + 0.1 * L_paf
        # B2-F (B2 + F)
        # loss_KLhuberdiv = 0.5 * L_coord + 0.1 * L_pafDC
        # B2-E-F (B2 + E + F)
        # loss_KLhuberdiv = 0.5 * L_coord + 0.1 * L_paf + 0.1 * L_pafDC

        # B3-E (B3 + E)
        # loss_KLhuberdiv = 0.05 * L_smooth + 0.1 * L_paf
        # B3-F (B3 + F)
        # loss_KLhuberdiv = 0.05 * L_smooth + 0.1 * L_pafDC
        # B3-E-F (B3 + E + F)
        # loss_KLhuberdiv = 0.05 * L_smooth + 0.1 * L_paf + 0.1 * L_pafDC

        # B12-E (B1 + B2 + E)
        # loss_KLhuberdiv = L_pcm + 0.5 * L_coord + 0.1 * L_paf
        # B12-F (B1 + B2 + F)
        # loss_KLhuberdiv = L_pcm + 0.5 * L_coord + 0.1 * L_pafDC
        # B12-E-F (B1 + B2 + E + F)
        # loss_KLhuberdiv = L_pcm + 0.5 * L_coord + 0.1 * L_paf + 0.1 * L_pafDC

        # B13-E (B1 + B3 + E)
        # loss_KLhuberdiv = L_pcm + 0.05 * L_smooth + 0.1 * L_paf
        # B13-F (B1 + B3 + F)
        # loss_KLhuberdiv = L_pcm + 0.05 * L_smooth + 0.1 * L_pafDC
        # B13-E-F (B1 + B3 + E + F)
        # loss_KLhuberdiv = L_pcm + 0.05 * L_smooth + 0.1 * L_paf + 0.1 * L_pafDC

        # B23-E (B2 + B3 + E)
        # loss_KLhuberdiv = 0.5 * L_coord + 0.05 * L_smooth + 0.1 * L_paf
        # B23-F (B2 + B3 + F)
        # loss_KLhuberdiv = 0.5 * L_coord + 0.05 * L_smooth + 0.1 * L_pafDC
        # B23-E-F (B2 + B3 + E + F)
        # loss_KLhuberdiv = 0.5 * L_coord + 0.05 * L_smooth + 0.1 * L_paf + 0.1 * L_pafDC

        # B123-E (B1 + B2 + B3 + E)
        # loss_KLhuberdiv = L_pcm + 0.5 * L_coord + 0.05 * L_smooth + 0.1 * L_paf
        # B123-F (B1 + B2 + B3 + F)
        # loss_KLhuberdiv = L_pcm + 0.5 * L_coord + 0.05 * L_smooth + 0.1 * L_pafDC
        # B123-E-F (Ours) (B1 + B2 + B3 + E + F)
        loss_KLhuberdiv = L_pcm + 0.5 * L_coord + 0.05 * L_smooth + 0.1 * L_paf + 0.1 * L_pafDC

        # Loss
        loss1 = criterion(out_pcm, tensor_gt_pcm)
        loss2 = criterion(out_paf, tensor_gt_paf)
        # loss3 = criterion(out_mask, tensor_gt_mask)
        loss = loss1 + (loss2 / 5) + (loss_KLhuberdiv / 50) # + (loss3 / 50)  # pcm + paf + mask
        loss.backward()
        optimizer.step()
        step = step + 1
        loss_value = loss.item()
        scheduler.step(loss_value)
        lr = optimizer.param_groups[0]['lr']
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{now}] Step: {step}, Loss: {loss_value:.6f}, LR: {lr:.6f}")

        # Save
        if step % 200 == 0:
            torch.save(net.state_dict(), save_path)
            print("Model saved")

        if lr <= 0.00005:
            print("Stop on plateau")
            break

        # Test
        if step % 200 == 0:
            net.eval()
            test_imgs, test_labels, *rest = next(test_data_loader)
            test_imgs = np.asarray(test_imgs, np.float32)[:, np.newaxis, :, :]
            test_imgs_01 = test_imgs / 255.0
            with torch.no_grad():
                test_imgs_tensor = torch.from_numpy(test_imgs_01).to(device)
                test_res_dict = net(test_imgs_tensor)  # NCHW
                out_paf = test_res_dict["paf"]
                save_grid_images(test_imgs_tensor, out_paf, str(step))
                # save_grid_images(test_imgs_tensor, out_paf[:, 0:1, ...], str(step))
                # plot_norm_pts(test_imgs, test_out_pts, str(step))
            net.train()
