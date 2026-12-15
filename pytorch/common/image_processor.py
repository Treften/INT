import cv2
import numpy as np


class TorchImageProcessor:
    def __init__(
        self, image_size, is_color, mean, scale, crop_size=0, pad=28,
        color="BGR", use_cutout=False, use_mirroring=False,
        use_random_crop=False, use_center_crop=False, use_random_gray=False,
    ):
        self.image_size = tuple(image_size)
        self.is_color = is_color
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = scale
        self.crop_size = crop_size
        self.pad = pad
        self.color = color.upper()
        self.use_cutout = use_cutout
        self.use_mirroring = use_mirroring
        self.use_random_crop = use_random_crop
        self.use_center_crop = use_center_crop
        self.use_random_gray = use_random_gray

    def _crop(self, image, size, random_crop=False):
        h, w = image.shape[:2]

        if random_crop and self.pad:
            image = cv2.copyMakeBorder(
                image, self.pad, self.pad, self.pad, self.pad,
                cv2.BORDER_REFLECT_101,
            )
            h, w = image.shape[:2]

        if h < size or w < size:
            dh, dw = max(0, size - h), max(0, size - w)
            image = cv2.copyMakeBorder(
                image, dh // 2, dh - dh // 2,
                dw // 2, dw - dw // 2, cv2.BORDER_REFLECT_101,
            )
            h, w = image.shape[:2]

        if random_crop:
            y = np.random.randint(h - size + 1)
            x = np.random.randint(w - size + 1)
        else:
            y, x = (h - size) // 2, (w - size) // 2

        return image[y:y + size, x:x + size]

    def process(self, image_path):
        if isinstance(image_path, (str, bytes)):
            flag = cv2.IMREAD_COLOR if self.is_color else cv2.IMREAD_GRAYSCALE
            image = cv2.imread(image_path, flag)
        else:
            image = np.asarray(image_path).copy()

        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        if self.is_color:
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            if self.color == "RGB":
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif image.ndim == 3:
            code = cv2.COLOR_RGB2GRAY if self.color == "RGB" else cv2.COLOR_BGR2GRAY
            image = cv2.cvtColor(image, code)

        if self.use_mirroring and np.random.rand() < 0.5:
            image = cv2.flip(image, 1)

        crop = self.crop_size
        if crop > 0 and self.use_random_crop:
            image = self._crop(image, crop, random_crop=True)
        elif crop > 0 and self.use_center_crop:
            image = self._crop(image, crop)

        width, height = self.image_size
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)

        if self.is_color and self.use_random_gray and np.random.rand() < 0.2:
            code = cv2.COLOR_RGB2GRAY if self.color == "RGB" else cv2.COLOR_BGR2GRAY
            gray = cv2.cvtColor(image, code)
            code = cv2.COLOR_GRAY2RGB if self.color == "RGB" else cv2.COLOR_GRAY2BGR
            image = cv2.cvtColor(gray, code)

        if self.use_cutout and np.random.rand() < 0.5:
            h, w = image.shape[:2]
            side = max(1, min(h, w) // 4)
            y = np.random.randint(h)
            x = np.random.randint(w)
            image[max(0, y-side//2):min(h, y+side//2),
                  max(0, x-side//2):min(w, x+side//2)] = 0

        image = image.astype(np.float32)
        if self.mean.ndim == 1 and image.ndim == 3:
            mean = self.mean.reshape(1, 1, -1)
        else:
            mean = self.mean
        image = (image - mean) * self.scale

        if image.ndim == 2:
            image = image[..., None]

        return image.astype(np.float32)
# def visualize_augmentations(
#     processor,
#     data,
#     save_dir="augmentation_visualization",
#     max_examples=4,
#     seed=42,
# ):
#     """
#     Визуализация отдельных и комбинированных аугментаций.

#     Изображения отображаются до нормализации mean/scale.
#     Аугментации принудительно применяются для наглядности.
#     """

#     from pathlib import Path
#     import matplotlib.pyplot as plt

#     save_dir = Path(save_dir)
#     save_dir.mkdir(parents=True, exist_ok=True)

#     if not data:
#         print("Нет данных для визуализации")
#         return

#     # Сохраняем состояние генератора случайных чисел
#     rng_state = np.random.get_state()
#     np.random.seed(seed)

#     def prepare_image(image):

#         image = np.asarray(image).copy()

#         if image.ndim == 3 and image.shape[2] == 1:
#             image = image[:, :, 0]

#         if image.ndim == 3 and image.shape[2] == 4:
#             image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

#         if processor.is_color:

#             if image.ndim == 2:
#                 image = cv2.cvtColor(
#                     image,
#                     cv2.COLOR_GRAY2BGR
#                 )

#             if processor.color == "RGB":
#                 image = cv2.cvtColor(
#                     image,
#                     cv2.COLOR_BGR2RGB
#                 )

#         elif image.ndim == 3:

#             code = (
#                 cv2.COLOR_RGB2GRAY
#                 if processor.color == "RGB"
#                 else cv2.COLOR_BGR2GRAY
#             )

#             image = cv2.cvtColor(image, code)

#         return image

# def apply_transforms(
#         source,
#         flip=False,
#         random_crop=False,
#         grayscale=False,
#         cutout=False,
#     ):

#         image = source.copy()

#         # 1. Horizontal Flip
#         if flip:
#             image = cv2.flip(image, 1)

#         # 2. Crop
#         if random_crop and processor.crop_size > 0:
#             image = processor._crop(
#                 image,
#                 processor.crop_size,
#                 random_crop=True
#             )

#         elif processor.crop_size > 0 and processor.use_center_crop:
#             image = processor._crop(
#                 image,
#                 processor.crop_size,
#                 random_crop=False
#             )

#         # 3. Resize
#         width, height = processor.image_size

#         image = cv2.resize(
#             image,
#             (width, height),
#             interpolation=cv2.INTER_LINEAR
#         )

#         # 4. Random Grayscale
#         if grayscale and processor.is_color:

#             code = (
#                 cv2.COLOR_RGB2GRAY
#                 if processor.color == "RGB"
#                 else cv2.COLOR_BGR2GRAY
#             )

#             gray = cv2.cvtColor(image, code)

#             code = (
#                 cv2.COLOR_GRAY2RGB
#                 if processor.color == "RGB"
#                 else cv2.COLOR_GRAY2BGR
#             )

#             image = cv2.cvtColor(gray, code)

#         # 5. Cutout
#         if cutout:

#             h, w = image.shape[:2]

#             side = max(1, min(h, w) // 4)

#             # Центральное положение для наглядной демонстрации
#             y = h // 2
#             x = w // 2

#             image[
#                 max(0, y - side // 2):
#                 min(h, y + side // 2),

#                 max(0, x - side // 2):
#                 min(w, x + side // 2)
#             ] = 0

#         return image

#     def display_image(ax, image):

#         if image.ndim == 2:
#             ax.imshow(image, cmap="gray")

#         elif image.shape[-1] == 1:
#             ax.imshow(image.squeeze(-1), cmap="gray")

#         elif processor.is_color and processor.color == "BGR":
#             ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

#         else:
#             ax.imshow(image)

#         ax.axis("off")

#     # Формируем список включённых аугментаций
#     variants = [
#         ("Original", {}),
#     ]

#     if processor.use_mirroring:
#         variants.append((
#             "Horizontal Flip",
#             {"flip": True}
#         ))

#     if processor.use_random_crop and processor.crop_size > 0:
#         variants.append((
#             "Random Crop",
#             {"random_crop": True}
#         ))

#     if processor.use_random_gray and processor.is_color:
#         variants.append((
#             "Random Grayscale",
#             {"grayscale": True}
#         ))

#     if processor.use_cutout:
#         variants.append((
#             "Cutout",
#             {"cutout": True}
#         ))

#     # Комбинация всех включённых аугментаций
#     combined = {
#         "flip": processor.use_mirroring,
#         "random_crop": (
#             processor.use_random_crop
#             and processor.crop_size > 0
#         ),
#         "grayscale": (
#             processor.use_random_gray
#             and processor.is_color
#         ),
#         "cutout": processor.use_cutout,
#     }

#     if any(combined.values()):
#         variants.append((
#             "Combined Augmentations",
#             combined
#         ))

#     # Выбираем несколько клипов
#     indices = np.linspace(
#         0,
#         len(data) - 1,
#         min(max_examples, len(data)),
#         dtype=int
#     )

#     saved = []

#     try:
#         for clip_idx in indices:

#             clip = data[clip_idx]

#             candidates = [
#                 (i, sample)
#                 for i, sample in enumerate(clip.data_samples)
#                 if getattr(sample, "image", None) is not None
#             ]

#             if not candidates:
#                 print(f"Clip {clip_idx}: изображения отсутствуют")
#                 continue

#             # Кадр из середины клипа
#             frame_idx, sample = candidates[len(candidates) // 2]

#             source = prepare_image(sample.image)

#             fig, axes = plt.subplots(
#                 1,
#                 len(variants),
#                 figsize=(4 * len(variants), 4)
#             )

#             axes = np.atleast_1d(axes)

#             for ax, (name, params) in zip(axes, variants):

#                 if name == "Original":
#                     image = apply_transforms(source)

#                 else:
#                     image = apply_transforms(
#                         source,
#                         **params
#                     )

#                 display_image(ax, image)
#                 ax.set_title(name, fontsize=10)

#             fig.suptitle(
#                 f"Augmentation comparison | "
#                 f"Clip {clip_idx}, Frame {frame_idx}"
#             )

#             fig.tight_layout()

#             save_path = (
#                 save_dir /
#                 f"clip_{clip_idx}_frame_{frame_idx}.png"
#             )

#             fig.savefig(
#                 save_path,
#                 dpi=200,
#                 bbox_inches="tight"
#             )

#             plt.show()
#             plt.close(fig)

#             saved.append(str(save_path))

#             print(f"Saved: {save_path}")

#     finally:
#         # Не изменяем состояние случайных чисел обучения
#         np.random.set_state(rng_state)

#     print(f"\nВсего сохранено визуализаций: {len(saved)}")
#     print(f"Директория: {save_dir.resolve()}")

#     return saved