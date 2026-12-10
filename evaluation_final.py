from glob import glob
import os
from os.path import join as opj
import argparse

from tqdm import tqdm
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from cleanfid import fid
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


IMG_EXTENSIONS = ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.JPEG", "*.PNG"]


def list_images(folder):
    exts = IMG_EXTENSIONS
    paths = []
    for ext in exts:
        paths.extend(glob(opj(folder, ext)))
    return sorted(paths)


def get_stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def get_img_stem_from_pred(pred_path):
    stem = get_stem(pred_path)

    # FitVTON:
    # 00006_00_00006_00.png
    # -> 00006_00
    parts = stem.split("_")

    if len(parts) >= 4:
        return "_".join(parts[:2])

    return stem


def build_stem_map(folder):
    paths = list_images(folder)
    path_map = {}

    for p in paths:
        stem = get_stem(p)

        # VITON-HD mask: 00006_00_mask.png
        # convert to 00006_00
        if stem.endswith("_mask"):
            stem = stem[:-5]

        path_map[stem] = p

    return path_map


class PairedDataset(Dataset):
    def __init__(self, pred_ps, gt_ps, mask_ps, img_h, img_w):
        self.pred_ps = pred_ps
        self.gt_ps = gt_ps
        self.mask_ps = mask_ps

        self.img_transform = T.Compose([
            T.Resize((img_h, img_w)),
            T.ToTensor(),
        ])

        self.mask_transform = T.Compose([
            T.Resize((img_h, img_w), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.pred_ps)

    def __getitem__(self, idx):
        pred_img = self.img_transform(Image.open(self.pred_ps[idx]).convert("RGB"))
        gt_img = self.img_transform(Image.open(self.gt_ps[idx]).convert("RGB"))

        if self.mask_ps is not None:
            mask = self.mask_transform(Image.open(self.mask_ps[idx]).convert("L"))
            mask = (mask > 0.5).float()
        else:
            mask = torch.ones_like(pred_img[:1])

        return pred_img, gt_img, mask


def match_paired_paths(pred_dir, gt_dir, mask_dir=None):
    pred_ps = list_images(pred_dir)
    gt_map = build_stem_map(gt_dir)
    mask_map = None
    if mask_dir is not None:
        mask_map = build_stem_map(mask_dir)

    matched_pred_ps, matched_gt_ps, matched_mask_ps = [], [], []
    missing_gt, missing_mask = [], []

    for pred_p in pred_ps:
        img_stem = get_img_stem_from_pred(pred_p)
        if img_stem not in gt_map:
            missing_gt.append(pred_p)
            continue
        if mask_map is not None and img_stem not in mask_map:
            missing_mask.append(pred_p)
            continue

        matched_pred_ps.append(pred_p)
        matched_gt_ps.append(gt_map[img_stem])
        if mask_map is not None:
            matched_mask_ps.append(mask_map[img_stem])

    return matched_pred_ps, matched_gt_ps, matched_mask_ps if mask_map else None, missing_gt, missing_mask


def rgb_to_gray(img):
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def sobel_gradient_magnitude(gray):
    device, dtype = gray.device, gray.dtype
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=device, dtype=dtype).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=device, dtype=dtype).view(1, 1, 3, 3)
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-12)


def compute_wps_grad_batch(pred, gt, mask, eps=1e-6):
    pred_gray, gt_gray = rgb_to_gray(pred), rgb_to_gray(gt)
    g_pred, g_gt = sobel_gradient_magnitude(pred_gray), sobel_gradient_magnitude(gt_gray)
    numerator = torch.sum(mask * torch.abs(g_pred - g_gt), dim=(1, 2, 3))
    denominator = torch.sum(mask * g_gt, dim=(1, 2, 3)) + eps
    return torch.clamp(1.0 - numerator / denominator, 0.0, 1.0)


@torch.no_grad()
def get_metrics(pred_dir, gt_dir, img_h, img_w, is_unpaired, mask_dir=None, batch_size=32, skip_fid_kid=False):
    # 1. 计算 FID / KID (采用你要求的计算方式，但 mode 改为 legacy 以对齐 0.6)
    if not skip_fid_kid:
        print("Calculating FID and KID...")
        # 为了回到 0.6，必须使用 legacy_pytorch 模式
        fid_score = fid.compute_fid(pred_dir, gt_dir, mode="legacy_pytorch", use_dataparallel=False, dataset_split="custom")
        kid_score = fid.compute_kid(pred_dir, gt_dir, mode="legacy_pytorch", dataset_split="custom")
    else:
        fid_score, kid_score = None, None

    if is_unpaired:
        return 0.0, 0.0, 0.0, fid_score, kid_score

    # 2. 配对计算 SSIM / LPIPS / WPS
    matched_pred, matched_gt, matched_mask, _, _ = match_paired_paths(pred_dir, gt_dir, mask_dir)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)
    
    dataset = PairedDataset(matched_pred, matched_gt, matched_mask, img_h, img_w)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    wps_list = []
    for pred, gt, mask in tqdm(loader, desc="Calculating Paired Metrics"):
        pred, gt, mask = pred.to(device), gt.to(device), mask.to(device)
        ssim_metric.update(pred, gt)
        lpips_metric.update(pred, gt)
        wps_list.append(compute_wps_grad_batch(pred, gt, mask).cpu())

    wps_mean = torch.cat(wps_list).mean().item() if len(wps_list) > 0 else 0.0
    return ssim_metric.compute().item(), lpips_metric.compute().item(), wps_mean, fid_score, kid_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", type=str, required=True)
    parser.add_argument("--gt_dir", type=str, required=True)
    parser.add_argument("--mask_dir", type=str, default=None)
    parser.add_argument("--img_h", type=int, default=1024)
    parser.add_argument("--img_w", type=int, default=768)
    parser.add_argument("--pair_type", default="paired")
    parser.add_argument("--skip_fid_kid", action="store_true")
    args = parser.parse_args()

    ssim_s, lpips_s, wps_s, fid_s, kid_s = get_metrics(
        args.pred_dir, args.gt_dir, args.img_h, args.img_w, 
        is_unpaired=(args.pair_type == "unpaired"),
        mask_dir=args.mask_dir, skip_fid_kid=args.skip_fid_kid
    )

    kid_x1000 = kid_s * 1000 if kid_s is not None else 0.0

    print(f"\nFinal Results:")
    print(f"ssim : {ssim_s}\nlpips : {lpips_s}\nwps_grad : {wps_s}\nfid : {fid_s}\nkid_raw : {kid_s}\nkid_x1000 : {kid_x1000}")

    save_path = opj(os.path.dirname(args.pred_dir.rstrip("/")), f"{args.pair_type}_results.txt")
    with open(save_path, "w") as f:
        f.write(f"ssim : {ssim_s}\nlpips : {lpips_s}\nwps_grad : {wps_s}\nfid : {fid_s}\nkid_score : {kid_s}\nkid_x1000 : {kid_x1000}")
    print(f"\nResults saved to {save_path}")

