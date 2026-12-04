import sys

sys.path.append("../")
import matplotlib

matplotlib.use("Agg")
import os

from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial.distance import squareform
from sklearn import manifold
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.metrics import silhouette_score, davies_bouldin_score

from sklearn.preprocessing import LabelEncoder
from t_sne.tsne import TSNE as torchTSNE
from sklearn.preprocessing import StandardScaler
from data_visualization.t_sne.wrapper import Wrapper
from pytorch.common.datasets_parsers.av_parser import AVDBParser


def get_data(dataset_root, file_list, max_num_clips=0):
    dataset_parser = AVDBParser(
        dataset_root,
        file_list,
        max_num_clips=max_num_clips,
        ungroup=False,
        load_image=False,
    )
    data = dataset_parser.get_data()
    print("clips count:", len(data))
    print("frames count:", dataset_parser.get_dataset_size())
    return data

def compare_class_separation(points, targets, name):
    points = np.asarray(points)
    labels = LabelEncoder().fit_transform(targets)

    if len(np.unique(labels)) < 2:
        print(f"{name}: недостаточно классов")
        return

    silhouette = silhouette_score(
        points, labels,
        sample_size=min(2000, len(points)),
        random_state=42
    )

    db_index = davies_bouldin_score(points, labels)

    classes = np.unique(labels)
    centers = np.array([
        points[labels == c].mean(axis=0)
        for c in classes
    ])

    if len(classes) > 1:
        center_distances = np.linalg.norm(
            centers[:, None, :] - centers[None, :, :],
            axis=2
        )
        upper = center_distances[
            np.triu_indices(len(classes), k=1)
        ]
        mean_interclass_distance = upper.mean()
    else:
        mean_interclass_distance = np.nan

    within_distances = []
    for c, center in zip(classes, centers):
        cluster = points[labels == c]
        distances = np.linalg.norm(cluster - center, axis=1)
        within_distances.extend(distances)

    mean_intraclass_distance = np.mean(within_distances)

    ratio = mean_interclass_distance / (
        mean_intraclass_distance + 1e-12
    )

    print(f"\n{name}")
    print(f"Silhouette score: {silhouette:.4f}")
    print(f"Davies-Bouldin index: {db_index:.4f}")
    print(
        f"Среднее межклассовое расстояние: "
        f"{mean_interclass_distance:.4f}"
    )
    print(
        f"Среднее внутриклассовое расстояние: "
        f"{mean_intraclass_distance:.4f}"
    )
    print(f"Отношение расстояний: {ratio:.4f}")

def dist(lm, i, j):
    return np.linalg.norm(lm[i] - lm[j])
def angle(lm, i, j, k):
    a = lm[i] - lm[j]
    b = lm[k] - lm[j]
    cos = np.dot(a, b) / (
    np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
    return np.arccos(np.clip(cos, -1, 1))
def extract_spatial_features(landmarks):
    lm_ref = landmarks[30]

    face_width = max(dist(landmarks, 0, 16), 1e-8)
    face_height = max(dist(landmarks, 27, 8), 1e-8)

    mouth_width = dist(landmarks, 48, 54)
    mouth_height = dist(landmarks, 51, 57)

    eye_left_width = dist(landmarks, 36, 39)
    eye_right_width = dist(landmarks, 42, 45)

    eye_left_height = (
        dist(landmarks, 37, 41) +
        dist(landmarks, 38, 40)
    ) / 2

    eye_right_height = (
        dist(landmarks, 43, 47) +
        dist(landmarks, 44, 46)
    ) / 2

    brow_left_height = dist(landmarks, 21, 39)
    brow_right_height = dist(landmarks, 22, 42)
    brow_distance = dist(landmarks, 21, 22)

    nose_width = dist(landmarks, 31, 35)
    nose_to_mouth = dist(landmarks, 33, 51)

    normalized_landmarks = (
        landmarks - lm_ref
    ) / face_width

    geometry = np.asarray([
        mouth_width / face_width,
        mouth_height / (mouth_width + 1e-8),
        eye_left_width / face_width,
        eye_right_width / face_width,
        eye_left_height / (eye_left_width + 1e-8),
        eye_right_height / (eye_right_width + 1e-8),
        brow_left_height / face_height,
        brow_right_height / face_height,
        brow_distance / face_width,
        nose_width / face_width,
        nose_to_mouth / face_height,
    ], dtype=np.float32)

    return np.concatenate([
        normalized_landmarks.flatten(),
        geometry,
    ]).astype(np.float32)

def calc_features(data, draw: bool = False):
    feat, targets = [], []
    print(len(data))
    for clip in data:

        # TODO: придумайте способы вычисления признаков на основе ключевых точек
        # distance between landmarks
        for i, sample in enumerate(clip.data_samples):
            if i % 8 != 0:
                continue
            nose_dist = []
            lm_ref = sample.landmarks[30]  # point on the nose
            landmarks = np.asarray(sample.landmarks, dtype=np.float32)
            for j in range(len(sample.landmarks)):
                lm = sample.landmarks[j]
                nose_dist.append(np.sqrt((lm_ref[0] - lm[0]) ** 2 + (lm_ref[1] - lm[1]) ** 2))
            #feat.append(nose_dist)
            targets.append(sample.labels)

            face_width = dist(landmarks, 0, 16)
            face_height = dist(landmarks, 27, 8)

            mouth_width = dist(landmarks, 48, 54)
            mouth_height = dist(landmarks, 51, 57)

            eye_left_width = dist(landmarks, 36, 39)
            eye_right_width = dist(landmarks, 42, 45)

            eye_left_height = (dist(landmarks, 37, 41) +dist(landmarks, 38, 40)) / 2

            eye_right_height = (dist(landmarks, 43, 47) +dist(landmarks, 44, 46)) / 2

            brow_left_height = dist(landmarks, 21, 39)
            brow_right_height = dist(landmarks, 22, 42)
            brow_distance = dist(landmarks, 21, 22)

            nose_width = dist(landmarks, 31, 35)
            nose_to_mouth = dist(landmarks, 33, 51)

            symmetry = np.mean([
                abs(dist(landmarks, 36, 48) - dist(landmarks, 45, 54)),
                abs(dist(landmarks, 39, 48) - dist(landmarks, 42, 54)),
                abs(dist(landmarks, 21, 39) - dist(landmarks, 22, 42)),
            ]) / face_width


            features = (landmarks - lm_ref) / (face_width + 1e-8)
            geometry = np.asarray([
                mouth_width / face_width,
                mouth_height / (mouth_width + 1e-8),
                eye_left_width / face_width,
                eye_right_width / face_width,
                eye_left_height / (eye_left_width + 1e-8),
                eye_right_height / (eye_right_width + 1e-8),
                brow_left_height / face_height,
                brow_right_height / face_height,
                brow_distance / face_width,
                nose_width / face_width,
                nose_to_mouth / face_height,
                #angle(landmarks, 48, 51, 54),
                #angle(landmarks, 36, 39, 42),
                #angle(landmarks, 39, 42, 45),
                #symmetry,
            ], dtype=np.float32)

            features = np.concatenate([
                features.flatten(),
                geometry,
            ])

            feat.append(features)
            if draw:
                img = cv2.cv.LoadImage(sample.img_rel_path)
                for lm in sample.landmarks:
                    cv2.circle(img, (int(lm[0]), int(lm[1])), 3, (0, 0, 255), -1)
                cv2.imshow(sample.text_labels, img)
                cv2.waitKey(100)

    print("feat count:", len(feat))
    return np.asarray(feat, dtype=np.float32), np.asarray(targets, dtype=np.float32)

# def calc_features(data, draw: bool = False, frame_step: int = 8):
#     feat, targets = [], []

#     print("clips count:", len(data))

#     for clip in data:
#         spatial_features = []
#         clip_targets = []
#         frame_indices = []

#         for i, sample in enumerate(clip.data_samples):
#             if i % frame_step != 0:
#                 continue

#             landmarks = np.asarray(
#                 sample.landmarks,
#                 dtype=np.float32
#             )

#             spatial = extract_spatial_features(landmarks)

#             spatial_features.append(spatial)
#             clip_targets.append(sample.labels)
#             frame_indices.append(i)

#             if draw:
#                 img = cv2.imread(str(sample.img_rel_path))

#                 if img is not None:
#                     for lm in landmarks:
#                         cv2.circle(
#                             img,
#                             (int(lm[0]), int(lm[1])),
#                             3,
#                             (0, 0, 255),
#                             -1
#                         )

#                     cv2.imshow(sample.text_labels, img)
#                     cv2.waitKey(100)

#         if not spatial_features:
#             continue

#         spatial_features = np.asarray(
#             spatial_features,
#             dtype=np.float32
#         )

#         n = len(spatial_features)

#         # First temporal derivative: velocity
#         velocity = np.zeros_like(spatial_features)

#         # Second temporal derivative: acceleration
#         acceleration = np.zeros_like(spatial_features)

#         if n > 1:
#             dt = np.diff(
#                 np.asarray(frame_indices, dtype=np.float32)
#             )

#             velocity[1:] = (
#                 np.diff(spatial_features, axis=0) /
#                 dt[:, None]
#             )

#         if n > 2:
#             dt_mid = (dt[1:] + dt[:-1]) / 2

#             acceleration[2:] = (
#                 np.diff(velocity[1:], axis=0) /
#                 dt_mid[:, None]
#             )

#         # Combine spatial and temporal features
#         clip_features = np.concatenate([
#             #spatial_features,
#             velocity,
#             acceleration,
#         ], axis=1)

#         feat.extend(clip_features)
#         targets.extend(clip_targets)

#     if draw:
#         cv2.destroyAllWindows()

#     print("feat count:", len(feat))
#     print("feature dimension:", feat[0].shape[0] if feat else 0)

#     return (
#         np.asarray(feat, dtype=np.float32),
#         np.asarray(targets, dtype=np.float32)
#     )


def draw_comparison(pca_points, tsne_points, targets):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    vmin, vmax = np.min(targets), np.max(targets)

    for ax, points, name in zip(
        axes,
        [pca_points, tsne_points],
        ["PCA", "t-SNE"]
    ):
        scatter = ax.scatter(
            points[:, 0],
            points[:, 1],
            c=targets,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            s=12,
            alpha=0.7
        )

        ax.set_title(name + " visualization")
        ax.set_xlabel(name)
        ax.set_ylabel(name)

    fig.colorbar(scatter, ax=axes, label="Target label", shrink=0.85)

    output_path = Path("/content/INT/PCA_t-SNE.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Visualization saved: {output_path}", flush=True)



def run_tsne(feat, targets, pca_dim=50, tsne_dim=2):
    print("run_tsne")
    #scaler = StandardScaler()
    #feat = scaler.fit_transform(feat)
    pca_result = PCA(n_components=2).fit_transform(feat)
    if pca_dim > 0:
        print("pca")
        feat = PCA(n_components=pca_dim).fit_transform(feat)
    print("dist")
    distances2 = pairwise_distances(feat, metric="euclidean", squared=True)
    # This return a n x (n-1) prob array
    print("pij")
    pij = manifold._t_sne._joint_probabilities(distances2, 30, False)
    # Convert to n x n prob array
    pij = squareform(pij)

    i, j = np.indices(pij.shape)
    i, j = i.ravel(), j.ravel()
    pij = pij.ravel().astype("float32")
    # Remove self-indices
    idx = i != j
    i, j, pij = i[idx], j[idx], pij[idx]

    model = torchTSNE(n_points=feat.shape[0], n_dim=tsne_dim)
    print("wrapper")
    w = Wrapper(model, cuda=True, batchsize=feat.shape[0], epochs=5)
    for itr in range(10):
        w.fit(pij, i, j, offset=itr)
        # Visualize the results
    tsne_result = model.logits.weight.cpu().data.numpy()

    pca_plot = (
        pca_result - pca_result.mean(axis=0)
    ) / (pca_result.std(axis=0) + 1e-8)
    draw_comparison(pca_plot, tsne_result, targets)
    compare_class_separation(pca_result, targets, "PCA")
    compare_class_separation(tsne_result, targets, "t-SNE")

if __name__ == "__main__":
    # dataset dir
    base_dir = Path("/content/INT/data/OMGEmotionChallenge")
    '''if 1:
        train_dataset_root = base_dir / "Ryerson/Video"
        train_file_list = base_dir / "Ryerson/train_data_with_landmarks.txt"
    elif 0:
        train_dataset_root = base_dir / "/AFEW-VA/crop"
        train_file_list = base_dir / "AFEW-VA/crop/train_data_with_landmarks.txt"
    elif 0:'''
    train_dataset_root = (
        base_dir / "omg_TrainVideos/frames"
        )
    train_file_list = (
        base_dir
            / "omg_TrainVideos/train_data_with_landmarks.txt"
        )

    # load dataset
    data = get_data(train_dataset_root, train_file_list, max_num_clips=500)
    # get features
    feat, targets = calc_features(data, draw=False)
    print("tsne")
    # run t-SNE
    rng = np.random.default_rng(42)
    print(len(feat))
    '''n = min(5000, len(feat))
    idx = rng.choice(len(feat), size=n, replace=False)

    feat_small = feat[idx]
    targets_small = targets[idx]'''

    run_tsne(feat, targets, pca_dim=0)
