"""Визуализация аугментаций TorchImageProcessor на кадрах test_data.

В исходном скрипте test_data загружается через AVDBParser, а изображения
доступны как sample.image. Этот модуль не использует TorchImageProcessor:
операции воспроизведены непосредственно по его алгоритму.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _prepare_image(image, is_color=True, color="BGR"):
    """Повторяет начальную обработку изображения из TorchImageProcessor."""
    image = np.asarray(image).copy()
    color = color.upper()

    if is_color:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Неподдерживаемая форма цветного кадра: {image.shape}")

        if color == "RGB":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        if image.ndim == 3:
            code = cv2.COLOR_RGB2GRAY if color == "RGB" else cv2.COLOR_BGR2GRAY
            image = cv2.cvtColor(image, code)
        elif image.ndim != 2:
            raise ValueError(f"Неподдерживаемая форма grayscale-кадра: {image.shape}")

    return image


def _crop(image, size, random_crop=False, pad=28, rng=None):
    """Точная копия логики _crop из TorchImageProcessor."""
    if rng is None:
        rng = np.random.RandomState(42)

    h, w = image.shape[:2]

    if random_crop and pad:
        image = cv2.copyMakeBorder(
            image, pad, pad, pad, pad, cv2.BORDER_REFLECT_101
        )
        h, w = image.shape[:2]

    if h < size or w < size:
        dh, dw = max(0, size - h), max(0, size - w)
        image = cv2.copyMakeBorder(
            image,
            dh // 2,
            dh - dh // 2,
            dw // 2,
            dw - dw // 2,
            cv2.BORDER_REFLECT_101,
        )
        h, w = image.shape[:2]

    if random_crop:
        y = rng.randint(h - size + 1)
        x = rng.randint(w - size + 1)
    else:
        y, x = (h - size) // 2, (w - size) // 2

    return image[y : y + size, x : x + size]


def _resize(image, image_size):
    """image_size задаётся как (width, height), как в исходном классе."""
    if image_size is None:
        return image.copy()
    width, height = image_size
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def _gray(image, color="BGR"):
    color = color.upper()
    to_gray = cv2.COLOR_RGB2GRAY if color == "RGB" else cv2.COLOR_BGR2GRAY
    to_color = cv2.COLOR_GRAY2RGB if color == "RGB" else cv2.COLOR_GRAY2BGR
    return cv2.cvtColor(cv2.cvtColor(image, to_gray), to_color)


def _cutout(image, rng):
    """Точная копия геометрии Cutout из TorchImageProcessor."""
    result = image.copy()
    h, w = result.shape[:2]
    side = max(1, min(h, w) // 4)
    y = rng.randint(h)
    x = rng.randint(w)
    result[
        max(0, y - side // 2) : min(h, y + side // 2),
        max(0, x - side // 2) : min(w, x + side // 2),
    ] = 0
    return result


def _normalize(image, mean, scale):
    """Повторяет формулу (image - mean) * scale."""
    image = image.astype(np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    if mean.ndim == 1 and image.ndim == 3:
        mean = mean.reshape(1, 1, -1)
    return (image - mean) * scale


def _denormalize_for_display(image, mean, scale):
    """Возвращает нормализованный результат в диапазон исходных пикселей."""
    if scale == 0:
        raise ValueError("scale не может быть равен 0 для отображения")
    mean = np.asarray(mean, dtype=np.float32)
    if mean.ndim == 1 and image.ndim == 3:
        mean = mean.reshape(1, 1, -1)
    return image / scale + mean


def _to_display(image, color="BGR"):
    """Преобразует кадр в формат, который корректно отображает Matplotlib."""
    image = np.asarray(image)
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[..., 0]
    elif image.ndim == 3 and image.shape[2] == 3 and color.upper() == "BGR":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _sample_frames(test_data, max_examples):
    """Берёт кадры из разных клипов, как visualize_video_samples в проекте."""
    if not test_data:
        return []

    clip_indices = np.linspace(
        0,
        len(test_data) - 1,
        min(max_examples, len(test_data)),
        dtype=int,
    )

    selected = []
    for clip_idx in clip_indices:
        clip = test_data[int(clip_idx)]
        candidates = [
            (frame_idx, sample)
            for frame_idx, sample in enumerate(getattr(clip, "data_samples", []))
            if getattr(sample, "image", None) is not None
        ]
        if candidates:
            frame_idx, sample = candidates[len(candidates) // 2]
            selected.append((int(clip_idx), frame_idx, sample))

    return selected


def visualize_test_augmentations(
    test_data,
    save_dir="video_analysis/validation/augmentations",
    max_examples=4,
    image_size=None,
    is_color=True,
    mean=(0.0, 0.0, 0.0),
    scale=1.0,
    crop_size=0,
    pad=28,
    color="BGR",
    use_cutout=False,
    use_mirroring=False,
    use_random_crop=False,
    use_center_crop=False,
    use_random_gray=False,
    seed=42,
    show=True,
):
    """Строит сетку аугментаций для кадров из test_data и сохраняет PNG.

    Панели с отдельными операциями принудительно показывают сам эффект.
    Панель «Pipeline sample» воспроизводит вероятности и порядок исходного
    process(): mirror 0.5 -> crop -> resize -> gray 0.2 -> cutout 0.5 -> normalize.

    Чтобы совпасть с обучением, передайте те же image_size, mean, scale,
    crop_size, pad, color и use_* флаги, что используются при обучении.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    examples = _sample_frames(test_data, max_examples)

    if not examples:
        print("В test_data не найдено загруженных изображений (sample.image).")
        return None

    fig, axes = plt.subplots(
        len(examples) * 2,
        4,
        figsize=(16, 4.5 * len(examples)),
        squeeze=False,
    )

    panel_titles = [
        "Original",
        "Mirroring (p=0.5)",
        f"Random crop (crop_size={crop_size}, pad={pad})",
        f"Center crop (crop_size={crop_size})",
        f"Resize ({'source size' if image_size is None else image_size})",
        "Random grayscale (p=0.2)",
        "Cutout (p=0.5)",
        "Pipeline sample (configured probabilities)",
    ]

    for example_idx, (clip_idx, frame_idx, sample) in enumerate(examples):
        try:
            original = _prepare_image(sample.image, is_color=is_color, color=color)
        except Exception as exc:
            for ax in axes[example_idx * 2 : example_idx * 2 + 2].ravel():
                ax.axis("off")
            axes[example_idx * 2, 0].text(
                0.5, 0.5, f"Не удалось прочитать кадр:\n{exc}",
                ha="center", va="center", wrap=True,
            )
            continue

        h, w = original.shape[:2]
        target_size = image_size if image_size is not None else (w, h)
        sample_seed = seed + example_idx

        # 1. Исходный кадр.
        original_view = original.copy()

        # 2. Горизонтальное отражение.
        mirrored = cv2.flip(original, 1)
        mirrored = _resize(mirrored, target_size)

        # 3–4. Crop: применяется только при crop_size > 0, как в исходном классе.
        if crop_size > 0:
            random_cropped = _crop(
                original, crop_size, random_crop=True, pad=pad,
                rng=np.random.RandomState(sample_seed + 10),
            )
            random_cropped = _resize(random_cropped, target_size)
            center_cropped = _crop(
                original, crop_size, random_crop=False, pad=pad,
                rng=np.random.RandomState(sample_seed + 11),
            )
            center_cropped = _resize(center_cropped, target_size)
        else:
            random_cropped = original.copy()
            center_cropped = original.copy()

        # 5. Только изменение размера.
        resized = _resize(original, target_size)

        # 6. Принудительный пример grayscale-преобразования.
        if is_color:
            gray_view = _gray(resized, color=color)
        else:
            gray_view = resized.copy()

        # 7. Принудительный пример Cutout.
        cutout_view = _cutout(
            resized, np.random.RandomState(sample_seed + 20)
        )

        # 8. Один стохастический проход с теми же вероятностями и порядком,
        # что в TorchImageProcessor.process().
        rng = np.random.RandomState(sample_seed + 30)
        pipeline = original.copy()

        if use_mirroring and rng.rand() < 0.5:
            pipeline = cv2.flip(pipeline, 1)

        if crop_size > 0 and use_random_crop:
            pipeline = _crop(
                pipeline, crop_size, random_crop=True, pad=pad, rng=rng
            )
        elif crop_size > 0 and use_center_crop:
            pipeline = _crop(
                pipeline, crop_size, random_crop=False, pad=pad, rng=rng
            )

        pipeline = _resize(pipeline, target_size)

        if is_color and use_random_gray and rng.rand() < 0.2:
            pipeline = _gray(pipeline, color=color)

        if use_cutout and rng.rand() < 0.5:
            pipeline = _cutout(pipeline, rng)

        normalized = _normalize(pipeline, mean=mean, scale=scale)
        pipeline_view = _denormalize_for_display(
            normalized, mean=mean, scale=scale
        )

        views = [
            original_view,
            mirrored,
            random_cropped,
            center_cropped,
            resized,
            gray_view,
            cutout_view,
            pipeline_view,
        ]

        row_top = example_idx * 2
        row_bottom = row_top + 1
        for panel_idx, (view, title) in enumerate(zip(views, panel_titles)):
            row = row_top if panel_idx < 4 else row_bottom
            col = panel_idx % 4
            ax = axes[row, col]
            ax.imshow(_to_display(view, color=color), cmap="gray" if np.asarray(view).ndim == 2 else None)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        fig.text(
            0.01,
            1 - (row_top + 1) / (len(examples) * 2 + 0.35),
            f"Test clip {clip_idx}, frame {frame_idx}",
            fontsize=10,
            weight="bold",
        )

    fig.suptitle("Augmentation examples from test_data", fontsize=14, y=1.002)
    plt.tight_layout()

    output_path = Path(save_dir) / "test_augmentation_examples.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    print(f"Визуализация сохранена: {output_path}")
    return output_path


# -----------------------------------------------------------------------------
# ВСТАВКА В ОСНОВНОЙ СКРИПТ
# -----------------------------------------------------------------------------
# После строки:
# test_data = get_data(test_dataset_root, test_file_list, max_num_clips=200)
# добавьте:
#
# from visualize_test_augmentations import visualize_test_augmentations
#
# visualize_test_augmentations(
#     test_data,
#     save_dir="video_analysis/validation/augmentations",
#     max_examples=4,
#     image_size=None,       # замените на image_size из настройки обучения
#     crop_size=0,           # замените на crop_size из настройки обучения
#     pad=28,
#     color="BGR",
#     mean=(0.0, 0.0, 0.0), # замените на mean из настройки обучения
#     scale=1.0,             # замените на scale из настройки обучения
#     use_mirroring=False,   # выставьте реальные флаги обучения
#     use_random_crop=False,
#     use_center_crop=False,
#     use_random_gray=False,
#     use_cutout=False,
# )
