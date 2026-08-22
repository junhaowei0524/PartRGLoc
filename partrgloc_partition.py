import copy
import datetime
import json
import os, time
import faiss
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from encoders.feature_extractor import FeatureExtractor
from gaussian_renderer import render_from_pose_gsplat
from scene import Scene
from scene.colmap_loader import rotmat2qvec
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
import logging
import gc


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
    def __init__(self, gaussians, config,feature_extractor,matcher):
        self.gaussians = gaussians
        self.config = config

        self.feature_extractor = feature_extractor.cuda().eval()
        self.longest_edge = config["longest_edge"]

        self.matcher = matcher
        self.matcher.backbone.to("cuda").eval()
        self.matcher.matcher.to("cuda").eval()

        self.inlier_count = 0

        self.itr = config["itr"]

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

        for iter in range(self.config["dense"]["iters"]):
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
            # feat_f0_unfold, feat_f1_unfold = self.matcher.matcher.fine_preprocess(data, None)

            try:
                feat_f0_unfold, feat_f1_unfold = self.matcher.matcher.fine_preprocess(data, None)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()  # 立刻释放损坏显存块
                print(f"[OOM SKIP] 该图精细匹配申请显存溢出，直接跳过")
                return {
                    "pose_w2c": pose_w2c,
                    "inliers": self.inlier_count,
                }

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


def load_scr_init(scr_init_path, source_path):

    print(
        f"Loading SCR poses from:\n"
        f"{scr_init_path}"
    )

    scr_dict = {}

    with open(scr_init_path, "r") as f:
        lines = tqdm(f, desc="Loading SCR init", unit="line")
        for line in lines:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            img_name_raw = parts[0]

            # image name convert
            if "7scenes" in source_path:
                name_split = img_name_raw.split("-", 2)
                if len(name_split) >= 3:
                    seq_part = f"{name_split[0]}-{name_split[1]}"
                    frame_part = name_split[2]
                    img_name = f"{seq_part}/{frame_part}"
                else:
                    img_name = img_name_raw
            elif "cambridge" in source_path.lower():
                # cambridge: seq1_frame00055.png → seq1/frame00055.png
                name_split = img_name_raw.split("_", 1)
                if len(name_split) >= 2:
                    seq_part = name_split[0]
                    frame_part = name_split[1]
                    img_name = f"{seq_part}/{frame_part}"
                else:
                    img_name = img_name_raw
            else:
                img_name = img_name_raw

            # pose
            qw, qx, qy, qz, tx, ty, tz = map(float, parts[1:8])
            R = np.array(
                [
                    [
                        1 - 2 * qy ** 2 - 2 * qz ** 2,
                        2 * qx * qy - 2 * qz * qw,
                        2 * qx * qz + 2 * qy * qw
                    ],
                    [
                        2 * qx * qy + 2 * qz * qw,
                        1 - 2 * qx ** 2 - 2 * qz ** 2,
                        2 * qy * qz - 2 * qx * qw
                    ],
                    [
                        2 * qx * qz - 2 * qy * qw,
                        2 * qy * qz + 2 * qx * qw,
                        1 - 2 * qx ** 2 - 2 * qy ** 2
                    ]
                ],
                dtype=np.float32
            )

            pose = np.eye(4, dtype=np.float32)
            pose[:3, :3] = R
            pose[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)

            inline_val = float(parts[10]) if len(parts) >= 11 else 0.0
            scr_dict[img_name] = {
                "pose": pose,
                "inline": inline_val
            }

    print(f"Loaded {len(scr_dict)} SCR poses.")
    return scr_dict


def setup_logger(output_path, block_id):
    logger = logging.getLogger(
        f"block_{block_id}"
    )

    logger.setLevel(
        logging.INFO
    )

    for handler in logger.handlers[:]:
        handler.close()

        logger.removeHandler(
            handler
        )

    formatter = logging.Formatter(
        "%(message)s"
    )

    file_handler = logging.FileHandler(
        os.path.join(
            output_path,
            "output.log"
        ),
        mode="w"
    )

    file_handler.setFormatter(
        formatter
    )

    stream_handler = logging.StreamHandler()

    stream_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        file_handler
    )

    logger.addHandler(
        stream_handler
    )

    return logger


def save_block_results(
        output_path,
        block_summary,
        results,
        block_id,
):

    print(f"\n==== Block {block_id} Result Summary ====")
    print(json.dumps(block_summary, indent=4))

    summary_path = os.path.join(
        output_path,
        "summary.json"
    )

    with open(summary_path, "w") as f:
        json.dump(
            block_summary,
            f,
            indent=4
        )

    for item in results:

        item["sparse"]["pose_w2c"] = \
            item["sparse"]["pose_w2c"].tolist()

        for dense_item in item["dense"]:
            dense_item["pose_w2c"] = \
                dense_item["pose_w2c"].tolist()

    result_path = os.path.join(
        output_path,
        "results.json"
    )

    with open(result_path, "w") as f:
        json.dump(
            results,
            f,
            indent=4
        )

    print(
        f"Block {block_id} "
        f"results saved to {output_path}\n"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--cfg", default=None, type=str)
    parser.add_argument("--prefix", default=None, type=str)
    parser.add_argument("--scr_init", default=None, type=str)
    parser.add_argument('--main_cfg_path', type=str, help='main config path')
    parser.add_argument("--block_num", type=int, default=1)
    parser.add_argument("--cluster_path", type=str, default=None)
    parser.add_argument("--itr", default=-1, type=int)
    args = get_combined_args(parser)
    args.eval = True
    if args.scr_init is None:
        raise RuntimeError(
            "--scr_init must be provided when testing block-wise localization."
        )
    dataset = model.extract(args)
    base_config = yaml.load(open(args.cfg), Loader=yaml.FullLoader)
    base_config["dense"]["norm_before_render"] = dataset.norm_before_render
    base_config["feature_type"] = dataset.feature_type
    base_config["longest_edge"] = dataset.longest_edge
    base_config["model_path"] = dataset.model_path
    base_config["itr"] = args.itr
    match_config = get_cfg_defaults()
    match_config.merge_from_file(args.main_cfg_path)
    feature_extractor = FeatureExtractor(base_config["feature_type"])
    matcher = PL_JamMa(match_config, pretrained_ckpt='official')

    all_block_summaries = []
    # GPU memory statistics
    global_peak_memory_mb = 0.0
    global_block_peak_memories = []
    global_all_pred_lines = []
    global_sparse_aes = []
    global_sparse_tes = []
    global_dense_aes = []
    global_dense_tes = []
    global_get_feature_times = 0.0
    global_init_loc_times = 0.0
    global_refine_loc_times = 0.0
    global_total_time = 0.0
    global_total_img_num = 0
    origin_model_path = dataset.model_path
    scene_root_output = os.path.join(origin_model_path, "blocks", f"blocks{args.block_num}")
    # Load SCR init once
    scr_dict = load_scr_init(args.scr_init, dataset.source_path)

    seed_everything(2025)

    for block_id in range(args.block_num):
        # clear previous block memory
        torch.cuda.empty_cache()
        gc.collect()
        # reset peak memory counter
        torch.cuda.reset_peak_memory_stats()

        dataset.model_path = origin_model_path
        if args.block_num > 1:
            dataset.model_path = os.path.join(origin_model_path,"blocks",f"blocks{args.block_num}",f"block_{block_id}")

        if dataset.gaussian_type == "3dgs":
            gaussians = GaussianModel(dataset.sh_degree)
        elif dataset.gaussian_type == "2dgs":
            gaussians = GaussianModel_2dgs(dataset.sh_degree)
        elif dataset.gaussian_type == "fgs":
            from scene.gaussian_model import FeatureGaussianModel

            gaussians = FeatureGaussianModel(dataset.sh_degree, high_dim=256)
        else:
            raise ValueError("Gaussian type not supported")

        scene = Scene(
            dataset,
            gaussians,
            args.block_num,
            block_id,
            args.cluster_path,
            load_iteration=args.iteration,
            shuffle=False,
            preload_cameras=False,
        )

        config = copy.deepcopy(base_config)


        output_path = os.path.join(dataset.model_path, "test")
        os.makedirs(output_path, exist_ok=True)

        curr_cfg = match_config.clone()

        yaml.dump(config, open(os.path.join(output_path, os.path.basename(args.cfg)), "w"))

        test_cameras = scene.getTestCameras()

        train_cameras = scene.getTrainCameras()

        # loc main
        partrgloc = PartRGLoc(gaussians, config,feature_extractor,matcher)

        block_test_img_names = [cam.image_name for cam in test_cameras]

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


        # Filter SCR pose
        block_scr_pose = []
        block_scr_inline = []
        for name in block_test_img_names:
            if name not in scr_dict:
                raise RuntimeError(
                    f"{name} not found in scr_init"
                )
            block_scr_pose.append(scr_dict[name]["pose"])
            block_scr_inline.append(scr_dict[name]["inline"])
        start_time = time.time()
        num = 0

        for idx, camera_info in enumerate(tqdm(test_cameras, desc=f"SplatHLoc block{block_id}")):

            print("\nLocalize image:", camera_info.image_name)
            gt_w2c = camera_info.world_view_transform.transpose(0, 1).cpu().numpy()
            scr_pose = block_scr_pose[idx]
            scr_inline = block_scr_inline[idx]

            query_image = camera_info.original_image.to("cuda")
            fovx = camera_info.FoVx
            fovy = camera_info.FoVy

            # localization
            loc_res = splathloc.localize(query_image, fovx, fovy, scr_pose, scr_inline)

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
            num+=1

            pred_w2c = loc_res["dense"][-1]["pose_w2c"]  # (4,4) 相机外参矩阵 w2c
            R_mat = pred_w2c[:3, :3]
            T_vec = pred_w2c[:3, 3]
            qw, qx, qy, qz = rotmat2qvec(R_mat)
            tx, ty, tz = T_vec
            img_name = camera_info.image_name
            pose_line = (
                f"{img_name} {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f} "
                f"{tx:.6f} {ty:.6f} {tz:.6f}"
            )
            global_all_pred_lines.append(pose_line)
            # ==================================================================================

        # get summary
        sparse_aes = np.array(sparse_aes)
        sparse_tes = np.array(sparse_tes)
        dense_aes = np.array(dense_aes)
        dense_tes = np.array(dense_tes)

        global_sparse_aes.extend(sparse_aes.tolist())
        global_sparse_tes.extend(sparse_tes.tolist())
        global_dense_aes.extend(dense_aes.tolist())
        global_dense_tes.extend(dense_tes.tolist())

        global_total_time += np.sum(total_times)
        global_get_feature_times+=np.sum(get_feature_times)
        global_init_loc_times+=np.sum(init_loc_times)
        global_refine_loc_times+=np.sum(refine_loc_times)
        global_total_img_num += num

        # ================= Block memory summary =================

        torch.cuda.synchronize()

        block_peak_memory_mb = (
                torch.cuda.max_memory_allocated()
                /
                (1024 ** 2)
        )

        global_peak_memory_mb = max(
            global_peak_memory_mb,
            block_peak_memory_mb
        )

        global_block_peak_memories.append(
            block_peak_memory_mb
        )

        print(
            f"[Block {block_id}] "
            f"Peak inference memory: "
            f"{block_peak_memory_mb:.2f} MB"
        )


        block_summary = {
            "block_id": block_id,
            "model_path": dataset.model_path,
            "test_img_num": num,
            "memory": {
                # GPU memory after loading Gaussian block
                "gaussian_load_MB":block_load_memory_mb,
                # maximum memory during localization
                "peak_inference_MB":block_peak_memory_mb,
            },
            "sparse": {
                "median_ae": np.median(sparse_aes),
                "median_te": np.median(sparse_tes),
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
        all_block_summaries.append(block_summary)

        save_block_results(
            output_path=output_path,
            block_summary=block_summary,
            results=results,
            block_id=block_id,
        )
        # ================= release block GPU memory =================
        del splathloc
        del scene
        del gaussians
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    global_sparse_aes = np.array(global_sparse_aes)
    global_sparse_tes = np.array(global_sparse_tes)
    global_dense_aes = np.array(global_dense_aes)
    global_dense_tes = np.array(global_dense_tes)

    global_avg_time = global_total_time / global_total_img_num if global_total_img_num > 0 else 0.0
    global_fps = global_total_img_num / global_total_time if global_total_time > 0 else 0.0

    global_summary = {
        "scene_total_blocks": args.block_num,
        "total_test_images": global_total_img_num,
        "all_block_details": all_block_summaries,
        "memory": {
            "global_peak_memory_MB": global_peak_memory_mb,
            "mean_block_peak_memory_MB":np.mean(global_block_peak_memories),

        },
        "global_sparse": {
            "median_ae": np.median(global_sparse_aes),
            "median_te": np.median(global_sparse_tes),
            "recall_025m_2d": ((global_sparse_aes <= 2) & (global_sparse_tes <= 25)).sum() / len(global_sparse_aes),
            "recall_05m_5d": ((global_sparse_aes <= 5) & (global_sparse_tes <= 50)).sum() / len(global_sparse_aes),
            "recall_1m_10d": ((global_sparse_aes <= 10) & (global_sparse_tes <= 100)).sum() / len(global_sparse_aes),
            "recall_5m_10d": ((global_sparse_aes <= 10) & (global_sparse_tes <= 500)).sum()/ len(global_sparse_aes),
            "recall_2m_5d": ((global_sparse_aes <= 5) & (global_sparse_tes <= 200)).sum()/ len(global_sparse_aes),
            "recall_5cm_5d": ((global_sparse_aes <= 5) & (global_sparse_tes <= 5)).sum()/ len(global_sparse_aes),
            "recall_2cm_2d": ((global_sparse_aes <= 2) & (global_sparse_tes <= 2)).sum()/ len(global_sparse_aes),
        },
        "global_dense": {
            "median_ae": np.median(global_dense_aes),
            "median_te": np.median(global_dense_tes),
            "recall_025m_2d": ((global_dense_aes <= 2) & (global_dense_tes <= 25)).sum() / len(global_dense_aes),
            "recall_05m_5d": ((global_dense_aes <= 5) & (global_dense_tes <= 50)).sum() / len(global_dense_aes),
            "recall_1m_10d": ((global_dense_aes <= 10) & (global_dense_tes <= 100)).sum() / len(global_dense_aes),
            "recall_5m_10d": ((global_dense_aes <= 10) & (global_dense_tes <= 500)).sum()/ len(global_dense_aes),
            "recall_2m_5d": ((global_dense_aes <= 5) & (global_dense_tes <= 200)).sum()/ len(global_dense_aes),
            "recall_5cm_5d": ((global_dense_aes <= 5) & (global_dense_tes <= 5)).sum()/ len(global_dense_aes),
            "recall_2cm_2d": ((global_dense_aes <= 2) & (global_dense_tes <= 2)).sum()/ len(global_dense_aes),
        },
        "global_time": {
            "global_mean_get_feature (s)": global_get_feature_times/global_total_img_num,
            "global_mean_init_loc (s)": global_init_loc_times/global_total_img_num,
            "global_mean_refine_loc (s)": global_refine_loc_times/global_total_img_num,
            "all_blocks_total_s": global_total_time,
            "avg_per_image_s": global_avg_time,
            "global_fps": global_fps
        }
    }


    global_json_path = os.path.join(scene_root_output, f"all_blocks_global_summary_{args.block_num}.json")
    json.dump(global_summary, open(global_json_path, "w"), indent=4)

    global_pose_txt_path = os.path.join(scene_root_output, f"global_all_blocks_pred_pose_{args.block_num}.txt")
    with open(global_pose_txt_path, "w", encoding="utf-8") as fw:
        fw.write("\n".join(global_all_pred_lines))

    print("\n==================== Full Scene Global Summary ====================")
    print(json.dumps(global_summary, indent=4))
    print(f"Global all-block summary saved to: {global_json_path}")
    print("===================================================================\n")