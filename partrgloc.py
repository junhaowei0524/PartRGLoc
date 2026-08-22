import datetime
import json
import os, time
import faiss
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import yaml
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from encoders.feature_extractor import FeatureExtractor
from gaussian_renderer import render_from_pose_gsplat
from scene import Scene
from scene.gaussian_model import GaussianModel, GaussianModel_2dgs
from utils.general_utils import seed_everything
from utils.graphics_utils import fov2focal
from utils.pose_utils import cal_pose_error, solve_pose
from JamMa.src.config.default import get_cfg_defaults
from JamMa.src.lightning.lightning_jamma import PL_JamMa
from lightglue import LightGlue, SuperPoint
from lightglue.utils import load_image, rbd
from vpr_model.vpr import get_trained_mixvpr
from scipy.spatial.transform import Rotation as R
from PIL import Image
from sklearn.decomposition import PCA

# TODO use interpolate
def lift_2d_to_3d(points2d, intrinsic, Twc, depth_map):
    """
    points2d: tensor [N, 2]
    intrinsic: tensor [3, 3]
    Twc: tensor [4, 4]
    depth_map: tensor [H, W]
    """
    device = points2d.device
    depth_idx = points2d.long()
    points2d = points2d + 0.5
    points2d_homo = torch.cat(
        [points2d, torch.ones((points2d.shape[0], 1), device=device)], dim=1
    )
    points3d_camera = (
            torch.inverse(intrinsic)
            @ points2d_homo.T
            * depth_map[depth_idx[:, 1], depth_idx[:, 0]]
    )  # [3, N]
    points3d_camera_homo = torch.cat(
        [
            points3d_camera,
            torch.ones((1, points3d_camera.shape[-1]), device=device),
        ],
        dim=0,
    )  # [4, N]
    points3d_world = Twc @ points3d_camera_homo  # [4, N]
    points3d = points3d_world.T[:, :3]
    return points3d


def mnn_match(corr_matrix, thr=-1):
    """
    corr_matrix: torch.Tensor, shape (B, N, M)
    """
    mask = corr_matrix > thr
    mask = (
            mask
            * (corr_matrix == corr_matrix.max(dim=-1, keepdim=True)[0])
            * (corr_matrix == corr_matrix.max(dim=-2, keepdim=True)[0])
    )
    b_ids, i_ids, j_ids = torch.where(mask)
    return b_ids.squeeze(), i_ids.squeeze(), j_ids.squeeze()


def dual_softmax(corr_matrix, temp=1):
    corr_matrix = corr_matrix / temp
    corr_matrix = F.softmax(corr_matrix, dim=-2) * F.softmax(corr_matrix, dim=-1)
    return corr_matrix


def get_intrinsic(fovx, fovy, width, height):
    focalX = fov2focal(fovx, width)
    focalY = fov2focal(fovy, height)
    K = np.array(
        [
            [focalX, 0.0, width / 2],
            [0.0, focalY, height / 2],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return K


class PartRGLoc:
    def __init__(self, gaussians, config, match_config):
        self.gaussians = gaussians
        self.config = config

        self.feature_extractor = FeatureExtractor(config["feature_type"]).cuda().eval()
        self.longest_edge = config["longest_edge"]

        self.matcher = PL_JamMa(match_config, pretrained_ckpt='official')
        self.matcher.backbone.to("cuda").eval()
        self.matcher.matcher.to("cuda").eval()

        self.inlier_count = 0

        self.itr=config["itr"]

    @torch.no_grad()
    def localize(self, query_image, fovx, fovy, scr_pose, scr_inline):
        """
        image: torch.Tensor, shape (3, H, W)
        """
        t0 = time.time()

        # Get feature
        query_coarse_feature_map = self.get_feature_map(query_image)

        t1 = time.time()
        get_feature_time = t1 - t0

        # Init loc
        t2 = time.time()

        Hc, Wc = query_coarse_feature_map.shape[-2:]
        H = Hc * 8
        W = Wc * 8

        if query_image.shape[-2] != H or query_image.shape[-1] != W:
            query_image = F.interpolate(
                query_image.unsqueeze(0),
                size=(H, W),
                mode='bilinear',
                align_corners=False,
                antialias=True
            ).squeeze(0)

        init_result = {
            "pose_w2c": scr_pose,
            "inliers": int(scr_inline)
        }
        sparse_pose = init_result["pose_w2c"]
        self.inlier_count = init_result["inliers"]

        t3 = time.time()
        init_loc_time = t3 - t2

        # refine loc
        t4 = time.time()

        pose_w2c = sparse_pose
        dense_results = []
        if self.itr==-1:
            itr=self.config["dense"]["iters"]
        else:
            itr=self.itr
        for iter in range(itr):
            dense_result = self.loc_dense(
                query_image, query_coarse_feature_map, pose_w2c, fovx, fovy
            )
            pose_w2c = dense_result["pose_w2c"]
            self.inlier_count = dense_result["inliers"]

            dense_results.append(dense_result)

        t5 = time.time()
        refine_loc_time = t5 - t4

        total_time = get_feature_time + init_loc_time + refine_loc_time

        return {"sparse": init_result,
                "dense": dense_results,
                "timing": {
                    "get_feature": get_feature_time,
                    "init_loc": init_loc_time,
                    "refine_loc": refine_loc_time,
                    "total": total_time
                }}


    @torch.no_grad()
    def loc_dense(self, query, coarse_query_feature_map, pose_w2c, fovx, fovy):
        """
        coarse_feature_map: torch.Tensor, shape (C, H, W)
        fine_feature_map: torch.Tensor, shape (C, H, W)
        """
        Hc, Wc = coarse_query_feature_map.shape[-2:]
        C = self.feature_extractor.feature_dim
        K = get_intrinsic(fovx, fovy, Wc * 8, Hc * 8)

        render_pkg = render_from_pose_gsplat(
            self.gaussians,
            torch.tensor(pose_w2c, device="cuda"),
            fovx,
            fovy,
            Wc * 8,
            Hc * 8,
            render_mode="RGB+ED",
            norm_feat_bf_render=self.config["dense"]["norm_before_render"],
            rasterize_mode="antialiased",
        )
        depth = render_pkg["depth"].squeeze()

        fine_rendered_feature_map = render_pkg["feature_map"]
        if (fine_rendered_feature_map == 0).all():
            print("[skip] Rendered feature map is all zero")
            return {"pose_w2c": pose_w2c, "inliers": self.inlier_count}

        if hasattr(gaussians, 'feat_encoder'):
            fine_rendered_feature_map = gaussians.feat_encoder(fine_rendered_feature_map.unsqueeze(0)).squeeze(0)

        coarse_rendered_feature_map = F.interpolate(
            fine_rendered_feature_map[None],
            size=(Hc, Wc),
            mode="bilinear",
            align_corners=False,
        )[0]
        coarse_rendered_feature_map = F.normalize(coarse_rendered_feature_map, dim=0)

        # coarse match
        coarse_corr_matrix = torch.matmul(
            coarse_query_feature_map.permute(1, 2, 0).reshape(1, -1, C),
            coarse_rendered_feature_map.reshape(1, C, -1),
        )  # 1, N, M

        coarse_corr_matrix = dual_softmax(
            coarse_corr_matrix, temp=self.config["dense"]["coarse_dual_softmax_temp"]
        )

        c_b_ids, c_i_ids, c_j_ids = mnn_match(
            coarse_corr_matrix, thr=self.config["dense"]["coarse_threshold"]
        )

        if c_i_ids.dim() == 0:
            print("[skip] Failed in coarse match")
            return {"pose_w2c": pose_w2c, "inliers": self.inlier_count}
        elif c_i_ids.shape[0] < 10:
            print("[skip] Failed in coarse match")
            return {"pose_w2c": pose_w2c, "inliers": self.inlier_count}

        # fine match
        K_tensor = torch.tensor(K, device="cuda")
        B = 1
        h_8 = Hc
        w_8 = Wc
        data = {
            'bs': B,
            'c': C,
            'hw_8': h_8 * w_8,
            'imagec_0': query.unsqueeze(0),
            'imagec_1': render_pkg["render"].unsqueeze(0),
            'K0': K_tensor.unsqueeze(0),  # (3, 3)
            'K1': K_tensor.unsqueeze(0),
        }

        with torch.autocast(enabled=False, device_type='cuda'):
            self.matcher.backbone(data)
            data.update({
                'hw0_i': data['imagec_0'].shape[2:],
                'hw1_i': data['imagec_1'].shape[2:],
                'hw0_c': [data['h_8'], data['w_8']],
                'hw1_c': [data['h_8'], data['w_8']],
            })
            self.matcher.matcher.coarse_match(data)

            mkpts0_c = torch.stack(
                [c_i_ids % data['hw0_c'][1], torch.div(c_i_ids, data['hw0_c'][1], rounding_mode='trunc')],
                dim=1) * 8
            mkpts1_c = torch.stack(
                [c_j_ids % data['hw1_c'][1], torch.div(c_j_ids, data['hw1_c'][1], rounding_mode='trunc')],
                dim=1) * 8

            data.update({
                'b_ids': c_b_ids,
                'i_ids': c_i_ids,
                'j_ids': c_j_ids,
                'mkpts0_c': mkpts0_c,
                'mkpts1_c': mkpts1_c
            })
            feat_f0_unfold, feat_f1_unfold = self.matcher.matcher.fine_preprocess(data, None)

            self.matcher.matcher.fine_matching(feat_f0_unfold.transpose(1, 2), feat_f1_unfold.transpose(1, 2), data)

        pose_c2w = np.linalg.inv(pose_w2c)
        rendered_p2d = data['mkpts1_f']
        p3d = lift_2d_to_3d(rendered_p2d, K_tensor, torch.tensor(pose_c2w, device="cuda"), depth)

        # Solve pose
        query_p2d = data['mkpts0_f'].cpu().numpy()
        p3d = p3d.cpu().numpy()

        pose_w2c_new, inliers = solve_pose(
            query_p2d + 0.5,
            p3d,
            K,
            self.config["dense"]["solver"],
            self.config["dense"]["reprojection_error"],
            self.config["dense"]["confidence"],
            self.config["dense"]["max_iterations"],
            self.config["dense"]["min_iterations"],
        )

        if inliers.shape[0] < 10:
            print("[skip] Failed in fine match")
            return {"pose_w2c": pose_w2c, "inliers": self.inlier_count}

        return {
            "pose_w2c": pose_w2c_new,
            "inliers": inliers.shape[0],
        }

    def get_feature_map(self, image):
        """
        image: torch.Tensor, shape (3, H, W)
        """

        # Get feature
        feature_map = self.feature_extractor(image[None])["feature_map"]  # 1, C, H, W

        coarse_feature_map = F.interpolate(
            feature_map, size=self.config["coarse_resolution"], mode="bilinear", align_corners=False
        )[0]
        coarse_feature_map = F.normalize(coarse_feature_map, p=2, dim=0)

        return coarse_feature_map


if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--cfg", default=None, type=str)
    parser.add_argument("--prefix", default=None, type=str)
    parser.add_argument("--scr_init", default=None, type=str)
    parser.add_argument(
        '--main_cfg_path', type=str, help='main config path')

    parser.add_argument("--itr", default=-1, type=int)
    args = get_combined_args(parser)
    args.eval = True



    if hasattr(args, "prefix"):
        output_path = f"results/{args.prefix}-{args.model_path.replace('/', '_')}-{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        output_path = f"results/{args.model_path.replace('/', '_')}-{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print("Output path:", output_path)
    os.makedirs(output_path, exist_ok=True)

    seed_everything(2025)

    # Load feature gaussian scene
    dataset = model.extract(args)
    if dataset.gaussian_type == "3dgs":
        gaussians = GaussianModel(dataset.sh_degree)
    elif dataset.gaussian_type == "fgs":
        from scene.gaussian_model import FeatureGaussianModel

        gaussians = FeatureGaussianModel(dataset.sh_degree, high_dim=256)
    else:
        raise ValueError("Gaussian type not supported")

    scene = Scene(
        dataset,
        gaussians,
        load_iteration=args.iteration,
        shuffle=False,
        preload_cameras=False,
    )

    # Set up config
    config = yaml.load(open(args.cfg), Loader=yaml.FullLoader)

    config["dense"]["norm_before_render"] = dataset.norm_before_render
    config["feature_type"] = dataset.feature_type
    config["longest_edge"] = dataset.longest_edge
    config["model_path"] = dataset.model_path
    config["itr"]=args.itr

    match_config = get_cfg_defaults()
    match_config.merge_from_file(args.main_cfg_path)

    yaml.dump(config, open(os.path.join(output_path, os.path.basename(args.cfg)), "w"))

    test_cameras = scene.getTestCameras()
    train_cameras = scene.getTrainCameras()

    # loc main
    partrgloc = PartRGLoc(gaussians, config, match_config)

    results = []
    sparse_aes = []
    sparse_tes = []
    sparse_inliers = []
    dense_aes = []
    dense_tes = []
    dense_inliers = []
    get_feature_times = []
    init_loc_times = []
    refine_loc_times = []
    total_times = []

    scr_init_path = args.scr_init
    scr_init_pose = []  # 用 list
    scr_init_inline = []
    with open(scr_init_path, 'r') as f:
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            qw, qx, qy, qz, tx, ty, tz = map(float, parts[1:8])
            R = np.array([
                [1 - 2 * qy ** 2 - 2 * qz ** 2, 2 * qx * qy - 2 * qz * qw, 2 * qx * qz + 2 * qy * qw],
                [2 * qx * qy + 2 * qz * qw, 1 - 2 * qx ** 2 - 2 * qz ** 2, 2 * qy * qz - 2 * qx * qw],
                [2 * qx * qz - 2 * qy * qw, 2 * qy * qz + 2 * qx * qw, 1 - 2 * qx ** 2 - 2 * qy ** 2]
            ])

            pose = np.eye(4, dtype=np.float32)
            pose[:3, :3] = R.astype(np.float32)
            pose[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)

            if len(parts) >= 11:
                inline_val = float(parts[10])
            else:
                inline_val = 0.0
            scr_init_inline.append({"inline": inline_val})

            scr_init_pose.append({
                "pose": pose
            })

    for idx, camera_info in enumerate(tqdm(test_cameras, desc="PartRGLoc")):
        gt_w2c = camera_info.world_view_transform.transpose(0, 1).cpu().numpy()
        scr_pose = scr_init_pose[idx]["pose"]
        scr_inline = scr_init_inline[idx]["inline"]
        query_image = camera_info.original_image.to("cuda")
        fovx = camera_info.FoVx
        fovy = camera_info.FoVy

        # localization
        loc_res = partrgloc.localize(query_image, fovx, fovy, scr_pose, scr_inline,camera_info.image_name)

        # evaluation
        sparse_ae, sparse_te = cal_pose_error(loc_res["sparse"]["pose_w2c"], gt_w2c)
        sparse_aes.append(sparse_ae)
        sparse_tes.append(sparse_te)
        sparse_inliers.append(loc_res["sparse"]["inliers"])
        loc_res["image_name"] = camera_info.image_name
        loc_res["sparse_AE"] = sparse_ae
        loc_res["sparse_TE"] = sparse_te

        dense_ae, dense_te = cal_pose_error(loc_res["dense"][-1]["pose_w2c"], gt_w2c)  # degree, cm
        dense_aes.append(dense_ae)
        dense_tes.append(dense_te)
        dense_inliers.append(loc_res["dense"][-1]["inliers"])
        print(f"AE: {dense_ae:.3f}deg, TE: {dense_te:.3f}cm, inliers: {loc_res['dense'][-1]['inliers']}")

        loc_res["gt_pose_w2c"] = gt_w2c.tolist()
        loc_res["dense_AE"] = dense_ae
        loc_res["dense_TE"] = dense_te

        get_feature_times.append(loc_res["timing"]["get_feature"])
        init_loc_times.append(loc_res["timing"]["init_loc"])
        refine_loc_times.append(loc_res["timing"]["refine_loc"])
        total_times.append(loc_res["timing"]["total"])

        results.append(loc_res)

    # get summary
    sparse_aes = np.array(sparse_aes)
    sparse_tes = np.array(sparse_tes)
    dense_aes = np.array(dense_aes)
    dense_tes = np.array(dense_tes)

    peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)


    results_summary = {
        "model_path": dataset.model_path,
        "sparse": {
            "median_ae": np.median(sparse_aes),
            "median_te": np.median(sparse_tes),
            "recall_025m_2d": ((sparse_aes <= 2) & (sparse_tes <= 25)).sum() / len(sparse_aes),
            "recall_05m_5d": ((sparse_aes <= 5) & (sparse_tes <= 50)).sum() / len(sparse_aes),
            "recall_1m_10d": ((sparse_aes <= 10) & (sparse_tes <= 100)).sum() / len(sparse_aes),
            "recall_5m_10d": ((sparse_aes <= 10) & (sparse_tes <= 500)).sum()
                             / len(sparse_aes),
            "recall_2m_5d": ((sparse_aes <= 5) & (sparse_tes <= 200)).sum()
                            / len(sparse_aes),
            "recall_5cm_5d": ((sparse_aes <= 5) & (sparse_tes <= 5)).sum()
                             / len(sparse_aes),
            "recall_2cm_2d": ((sparse_aes <= 2) & (sparse_tes <= 2)).sum()
                             / len(sparse_aes),
            "avg_inliers": np.array(sparse_inliers).mean(),
        },
        "dense": {
            "median_ae": np.median(dense_aes),
            "median_te": np.median(dense_tes),
            "recall_025m_2d": ((dense_aes <= 2) & (dense_tes <= 25)).sum() / len(sparse_aes),
            "recall_05m_5d": ((dense_aes <= 5) & (dense_tes <= 50)).sum() / len(sparse_aes),
            "recall_1m_10d": ((dense_aes <= 10) & (dense_tes <= 100)).sum() / len(sparse_aes),
            "recall_5m_10d": ((dense_aes <= 10) & (dense_tes <= 500)).sum()
                             / len(dense_aes),
            "recall_2m_5d": ((dense_aes <= 5) & (dense_tes <= 200)).sum()
                            / len(dense_aes),
            "recall_5cm_5d": ((dense_aes <= 5) & (dense_tes <= 5)).sum()
                             / len(dense_aes),
            "recall_2cm_2d": ((dense_aes <= 2) & (dense_tes <= 2)).sum()
                             / len(dense_aes),
            "avg_inliers": np.array(dense_inliers).mean(),
        },
        "timing": {
            "mean_get_feature (s)": np.mean(get_feature_times),
            "mean_init_loc (s)": np.mean(init_loc_times),
            "mean_refine_loc (s)": np.mean(refine_loc_times),
            "mean_total (s)": np.mean(total_times),
        }
    }

    print("Result Summary:")
    print(json.dumps(results_summary, indent=4))

    json.dump(
        results_summary, open(os.path.join(output_path, "summary.json"), "w"), indent=4
    )

    for item in results:
        item["sparse"]["pose_w2c"] = item["sparse"]["pose_w2c"].tolist()
        for dense_item in item["dense"]:
            dense_item["pose_w2c"] = dense_item["pose_w2c"].tolist()
    json.dump(results, open(os.path.join(output_path, "results.json"), "w"), indent=4)

    print("Result are saved in", output_path)
