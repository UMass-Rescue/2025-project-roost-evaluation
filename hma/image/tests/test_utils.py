import os

from hma.image.series_labels_utils import get_image_files as _get_image_files, image_dir as _image_dir
from hma.logging_utils import _log_debug, _log_info
from hma.series_labels_utils import relative_name

def get_image_files():
    """Return sorted list of the image file paths in $IMAGE_INPUT_DIR or the bundled images."""
    return _get_image_files(_image_dir())

def hash_image(evaluator, image_path):
    """Return the hash dict for a given image file using the Evaluator."""
    return evaluator.hash_local_content(image_path)

def hash_images_batch(evaluator, image_paths, signal_type=None, batch_size=32):
    """Return list of hash dicts for multiple image files using batch hashing."""
    return evaluator.hash_local_content_batch(
        image_paths, signal_type=signal_type, batch_size=batch_size
    )

def match_image(evaluator, image_path):
    """Return the match result dict for a given image file using the Evaluator."""
    return evaluator.match_local_content(image_path)


def hash_all(evaluator, image_files, signal_type):
    """Batch hash the images; return the signal of each hashed image and the images that could not be hashed."""
    batch_size = int(os.getenv("HASH_BATCH_SIZE", "32"))
    _log_info(f"Batch hashing {len(image_files)} images (batch_size={batch_size})...")
    hashes, unhashed = {}, []
    for img, resp in zip(image_files, hash_images_batch(evaluator, image_files, signal_type, batch_size)):
        if isinstance(resp, dict) and resp.get(signal_type):  # HMA returns an empty hash for a file it cannot read
            hashes[img] = resp[signal_type]
        else:
            unhashed.append(img)
            _log_debug(f"Batch hash failed for {img}: {resp}")  # the console prints only the summary
    _log_info(f"Batch hashing complete: {len(hashes)}/{len(image_files)} successful")
    return hashes, unhashed


def raise_on_failures(image_files, unhashed, results, what, key=None):
    """Raise RuntimeError naming the first unhashed image and the first failed result, when there are any.

    A failed result holds an "error"; key names the result's k or threshold, and None marks a pair of images.
    """
    failed = [r for r in results if "error" in r]
    problems = []
    if unhashed:
        problems.append(f"{len(unhashed)} of {len(image_files)} images could not be hashed, "
                        f"for example {_name(unhashed[0])}")
    if failed:
        first = failed[0]
        where = (f"{_name(first['image1'])} and {_name(first['image2'])}" if key is None
                 else f"{_name(first['image'])} at {key} {first[key]}")
        problems.append(f"{len(failed)} of {len(results)} {what} failed, for example {where}: {str(first['error'])[:200]}")
    if problems:
        raise RuntimeError("; ".join(problems) + "; see the log.")


def _name(path):
    """The image's name relative to the image folder."""
    return relative_name(path, _image_dir())
