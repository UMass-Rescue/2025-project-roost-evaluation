# Video evaluation

Video is evaluated as a bag of frames: representative frames are chosen from each video,
hashed with the existing CLIP image signal, and stored in HMA. Two frames match when their cosine
distance is at most a *frame distance* (0.10 by default). The videos a query matches are ranked by a
score that adds up how close each of the query's frames came to them, so more and closer frames rank higher.
[docs/EVALUATION_DESCRIPTION.md](docs/EVALUATION_DESCRIPTION.md) has the details and an example.

Where these docs refer to "the series dataset" they mean UMass Rescue Lab's
[video-series-dataset](https://github.com/UMass-Rescue/video-series-dataset): 398 clips of
3 seconds each (18 frames at 6 fps), cut from the first 100 videos of subset 51 of Meta's
SA-V dataset and grouped into 100 series, each series being the consecutive segments of one
source video.

## How it works

```mermaid
flowchart LR
    A[Each video] --> B["Choose frames<br/>(sample, drop junk, drop repeats)"]
    B --> C["HMA hashes each frame<br/>(clip_float)"]
    C --> D[("HMA bank<br/>one item per frame")]
    E[A video as the query] --> F[Look up each of its frames]
    D --> F
    F --> G["Group the matched frames by video"]
    G --> H["Rank by the summed closeness of the frames:<br/>mAP and precision/recall<br/>(a video of the same series is a correct match)"]
```

## Quick start

Start HMA first ([Start the services](../../README.md#start-the-services) in the root README). Each run **resets HMA's
database**, as the image evaluation does, so it replaces whatever other evaluations left in it.
A run stops with a line that begins with `✗` and exits with status 1 when it cannot clear the
database, or refuses to clear it because `POSTGRES_HOST` is not a local host
([Environment variables](../README.md#environment-variables)); when it cannot set up the bank, hash
or add a frame, or look up a video; and when HMA's lookups do not find the frames within 180
seconds.

Run the video evaluation through the `make` targets only on videos from a known source that no
untrusted party could have altered, such as the series dataset or videos that the operator
produced; the video decoder is an older release ([Dependencies](#dependencies)). Videos uploaded by
the users of a platform do not meet this condition. Evaluate them with the `docker compose run`
commands, which limit what a crafted video file can reach to the evaluation container, the
repository folder mounted in it and the services on its Docker network.

```bash
make video-smoke-test         # the smoke test, on generated clips: see "Smoke test" below
make fetch-video-dataset      # once: the series dataset at a pinned commit
make run-video-evaluation     # the full evaluation on the series dataset
```

Run in Docker on an Apple M2 Max with the default CPU build, the smoke test took approximately 1
minute and the full evaluation approximately 3 minutes. Under the same conditions, with the pinned
HMA and CLIP versions, the pinned dataset commit and the default settings, the full evaluation of
the series dataset reports a retrieval mAP@1 of 0.891 and mAP@5 of 0.722, a pairwise mAP@1 of 0.995,
and a Match precision and recall of 0.989 and 0.686 at the frame distance 0.10 and of 0.806 and
0.871 at 0.15 ([docs/EVALUATION_DESCRIPTION.md](docs/EVALUATION_DESCRIPTION.md) defines these
metrics). These values serve as a reference for checking a new setup. The dataset's download and
disk sizes are listed in [Datasets](../../README.md#datasets).

The same in Docker, where the repository (and so the dataset) is mounted at `/build`:

```bash
docker compose run --rm evaluation python hma/video/smoke_test.py
docker compose run --rm evaluation python hma/video/evaluate.py
```

Results are written to `results/evaluation_results/<timestamp>/` (`OUTPUT_DIR` selects the root folder)
and the log to `results/test_run_logs/`. To point the evaluation at another folder of series
folders, set `VIDEO_INPUT_DIR` to it (a series is a subfolder with at least two videos); in Docker,
the folder lies inside the repository folder and is given under `/build`, for example
`/build/data/my_videos` for a folder in `data/`, which Git excludes.

### Smoke test

[smoke_test.py](smoke_test.py) writes 12 generated clips ([sample_videos.py](sample_videos.py): four
series of three clips, the same files every time), runs the whole evaluation on them, and checks
that every result file exists and that the first video returned for every query belongs to the
query's series. It prints the commands that reproduce it, and exits with a nonzero status if a check
fails. A passing run ends with `✓ Video smoke test passed: 12 videos, 24 frames`. The generated clips are in
`results/video_smoke_samples/`, which can be deleted afterwards; to write them elsewhere run
`python -m hma.video.sample_videos <folder>`.

## Read more

- [docs/EVALUATION_DESCRIPTION.md](docs/EVALUATION_DESCRIPTION.md): what the three suites measure, the result
  files, the settings, and how frames are stored in HMA and matched.
- [docs/FRAME_SELECTION.md](docs/FRAME_SELECTION.md): how a video becomes the frames that are hashed, and the
  settings of each step.

## Dependencies

- `opencv-python-headless` is limited to versions below 4.13 in
  [requirements.txt](../../requirements.txt), because PySceneDetect 0.7.3 crashes on OpenCV 4.14 and
  5.0 (the video position is NaN at the end of the stream), and 4.12 works.
  [constraints.txt](../../constraints.txt) fixes the exact version
  ([Pinned dependencies](../README.md#pinned-dependencies)). The evaluation decodes videos with the
  FFmpeg libraries that OpenCV bundles, so the limit also holds back the FFmpeg updates, including
  security fixes, that later OpenCV packages bundle. A video file crafted to exploit a flaw in
  those decoders could crash the evaluation or run code with the permissions of the evaluation
  process: the account that runs `make` on the host, or root inside the evaluation container,
  which has the repository folder mounted with write access.
  [#54](https://github.com/UMass-Rescue/2025-project-roost-evaluation/issues/54) tracks raising the
  limit.
- PySceneDetect itself is installed with `--no-deps` from
  [requirements-scenedetect.txt](../../requirements-scenedetect.txt), because it declares the
  non-headless `opencv-python`, which needs GUI libraries the evaluation image does not have.
  The Dockerfile and `make create-env` both do this. pip then prints a warning that
  `scenedetect requires opencv-python, which is not installed`, which is expected.

## Unit tests

The tests generate small synthetic videos while they run, so they need no dataset. To run only the
video tests in the local virtual environment:

```bash
make create-env
.venv/bin/pip install -r hma/requirements-dev.txt
PYTHONPATH=. .venv/bin/python -m pytest hma/unit_tests/ -k video -v
```
