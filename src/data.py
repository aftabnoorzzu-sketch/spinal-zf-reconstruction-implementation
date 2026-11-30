from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf


def _rotate_pair(image, mask, max_degrees=15.0):
    h = tf.shape(image)[0]
    w = tf.shape(image)[1]
    angle = tf.random.uniform([], -max_degrees, max_degrees) * (np.pi / 180.0)
    c = tf.cos(angle)
    s = tf.sin(angle)
    cx = (tf.cast(w, tf.float32) - 1.0) / 2.0
    cy = (tf.cast(h, tf.float32) - 1.0) / 2.0
    tx = cx - c * cx - s * cy
    ty = cy + s * cx - c * cy
    transform = tf.reshape(tf.stack([c, s, tx, -s, c, ty, 0.0, 0.0]), [1, 8])
    output_shape = tf.stack([h, w])
    image = tf.raw_ops.ImageProjectiveTransformV3(
        images=image[None, ...], transforms=transform, output_shape=output_shape,
        interpolation="BILINEAR", fill_mode="REFLECT", fill_value=0.0
    )[0]
    mask = tf.raw_ops.ImageProjectiveTransformV3(
        images=mask[None, ...], transforms=transform, output_shape=output_shape,
        interpolation="NEAREST", fill_mode="CONSTANT", fill_value=0.0
    )[0]
    return image, mask


def _load_pair(image_path, mask_path, image_size, augment):
    image_bytes = tf.io.read_file(image_path)
    mask_bytes = tf.io.read_file(mask_path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    mask = tf.io.decode_image(mask_bytes, channels=1, expand_animations=False)
    image.set_shape([None, None, 3])
    mask.set_shape([None, None, 1])

    image = tf.image.resize(image, image_size, method="bilinear")
    mask = tf.image.resize(mask, image_size, method="nearest")
    image = tf.cast(image, tf.float32) / 255.0
    mask = tf.cast(mask, tf.float32) / 255.0
    mask = tf.cast(mask >= 0.5, tf.float32)

    if augment:
        if tf.random.uniform([]) < 0.5:
            image, mask = tf.image.flip_left_right(image), tf.image.flip_left_right(mask)
        if tf.random.uniform([]) < 0.5:
            image, mask = tf.image.flip_up_down(image), tf.image.flip_up_down(mask)
        image, mask = _rotate_pair(image, mask, 15.0)
        delta = tf.random.uniform([], -0.1, 0.1)
        image = tf.clip_by_value(image + delta, 0.0, 1.0)

    image.set_shape([image_size[0], image_size[1], 3])
    mask.set_shape([image_size[0], image_size[1], 1])
    return image, mask


def make_dataset(frame, batch_size=16, image_size=(256, 256),
                 training=False, seed=17, include_paths=False):
    if len(frame) == 0:
        raise ValueError("No rows supplied to make_dataset.")
    image_paths = frame["image_path"].astype(str).to_numpy()
    mask_paths = frame["mask_path"].astype(str).to_numpy()
    ds = tf.data.Dataset.from_tensor_slices((image_paths, mask_paths))
    if training:
        ds = ds.shuffle(len(frame), seed=seed, reshuffle_each_iteration=True)

    def mapper(image_path, mask_path):
        image, mask = _load_pair(image_path, mask_path, image_size, training)
        if include_paths:
            return (image, mask), image_path
        return image, mask

    ds = ds.map(mapper, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    options = tf.data.Options()
    options.experimental_deterministic = True
    ds = ds.with_options(options)
    return ds.prefetch(tf.data.AUTOTUNE)


def read_split_csv(path, dataset, split):
    frame = pd.read_csv(path)
    required = {"image_path", "mask_path", "dataset", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Split CSV missing columns: {sorted(missing)}")
    result = frame[(frame["dataset"] == dataset) & (frame["split"] == split)].copy()
    if result.empty:
        raise ValueError(f"No rows for dataset={dataset!r}, split={split!r} in {path}")
    for col in ("image_path", "mask_path"):
        missing_paths = [p for p in result[col].astype(str) if not Path(p).exists()]
        if missing_paths:
            raise FileNotFoundError(f"{len(missing_paths)} {col} paths do not exist. Example: {missing_paths[0]}")
    return result.reset_index(drop=True)
