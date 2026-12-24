# What the image evaluation measures

Every image is a query against all images in the bank, and the other images of its
[series](../../README.md#labels-file) are the correct matches; the query's own image is not
counted. Images are hashed with HMA's `clip_float` signal, the only signal that HMA computes as built
([Signal types](../../README.md#signal-types)), and two images are compared by the cosine distance of
their CLIP embeddings: 0 for identical embeddings, up to 2 for opposite ones. HMA's CLIP extension
reports a match at a distance of 0.10 or less by default.

The commands that run the evaluation are in [hma/README.md](../../README.md#run-the-image-evaluation)
and [TEST_COMMANDS.md](TEST_COMMANDS.md), and the settings in
[Environment variables](../../README.md#environment-variables).

## How HMA answers a query

The run uploads every image to one bank. A query then asks HMA through one of two lookups that the
repository's patch adds to HMA:

- **Top k:** *which k images in the bank are closest to this one?*
- **Within a distance:** *which images in the bank are at most this distance from this one?*

Both lookups search HMA's index, which is approximate by default (an HNSW, hierarchical navigable
small world, graph), so a lookup can miss an image that lies within the distance or among the k
closest. The exact comparison of two images, which the pairwise suite uses, does not search the
index.

## The suites

Each suite produces the input of one group of metrics.

- **Top-k suite → mAP@k.** Every image is a query for each k from 1 to `MAX_K`, by default the size
  of the largest series plus one for the query's own image. The lookups of one query are merged into
  its ranking: each returned image once, at its closest distance, closest first, without the query's
  own image, and images at the same distance ordered by name, so the ranking does not depend on the
  order of the uploads. The average precision of the first k images of the ranking (AP@k, defined in
  [Average precision, by example](#average-precision-by-example)) is averaged over the images of each
  series. The results file reports the mAP@k of each series and the mean over the series (the `mean`
  row), for every k up to the size of the largest series.
- **Threshold suite → Match precision, recall and F1.** Every image is a query at each distance from
  0 to `THRESHOLD_MAX` in steps of `THRESHOLD_STEP` (0 to 0.5 in steps of 0.05 by default for
  `clip_float`). Each distance is scored separately: every ordered pair (query, returned image) other
  than the query itself is counted once. A pair of the same series is a true positive, a pair of
  different series is a false positive, and a pair of the same series that HMA did not return at that
  distance is a false negative. Precision is the share of the returned pairs that are of the same
  series, recall is the share of the same-series pairs that are returned, and F1, the harmonic mean
  of the two, is high only when both are high.
- **Pairwise suite → pairwise precision-recall and distance distribution.** Every pair of images is
  compared with HMA's compare endpoint, which computes the exact distance. The precision and recall
  are computed at 200 evenly spaced distances from the smallest to the largest distance between two
  compared images, and two histograms show the distances between images of the same series and of
  different series.

An image outside every series is uploaded and queried like the others. In every metric, a match
between it and an image of a series counts as wrong, and a pair of two such images is not counted,
because no label relates them. A run without any series computes no metric
([Run on other images](../../README.md#run-on-other-images)).

## Which number answers which question

| Question | Read | File in the results folder |
|---|---|---|
| Is the closest returned image of the same series? | mAP@1 | `map_by_series_<signal_type>_results.csv` |
| Are the images of a series ranked above the images of other series? | The mAP@k of a series, for k up to the number of its other images | `map_by_series_<signal_type>_results.csv` |
| How many wrong and missed matches do HMA's lookups produce at a given distance? | Match precision and recall at that distance | `match_precision_recall_<signal_type>_results.csv` and `..._curve.png` |
| Which distance should a deployment configure? | Match precision and recall, compared with the pairwise distance distribution ([choosing a threshold](../../../README.md#run-on-other-data-and-choose-thresholds)) | `match_precision_recall_<signal_type>_results.csv`, `distance_distribution_<signal_type>.png` |
| How well do the embeddings alone, without HMA's index, separate the series? | Pairwise precision-recall and distance distribution | `precision_recall_<signal_type>_results.csv` and `..._curve.png`, `distance_distribution_<signal_type>.png` |

[Result files](../../README.md#result-files) lists every file that a run writes.

## Average precision, by example

AP@k rewards a ranking that places the images of the query's series first. Each time an image of
the series appears among the first k, the precision at its rank n (the share of the first n images
that are of the series) is added; the sum is divided by k or by the number of other images in the
series, whichever is smaller.

For a query whose series holds three other images A, B and C, and whose ranking is A, X, B, C (X is
of another series):

| k | First k images | Precisions added | Divided by | AP@k |
|---|---|---|---|---|
| 1 | A | 1/1 | 1 | 1.000 |
| 2 | A, X | 1/1 | 2 | 0.500 |
| 3 | A, X, B | 1/1 + 2/3 | 3 | 0.556 |
| 4 | A, X, B, C | 1/1 + 2/3 + 3/4 | 3 | 0.806 |

For one series, mAP@1 is therefore the share of its images whose closest returned image, other than
the image itself, is of the same series. A larger k also credits images of the series found further
down the ranking, and penalizes images of other series ranked above them.

## Limitations

- **Approximate index.** The top-k and threshold suites search HMA's default HNSW index, which can
  miss a match that the exact pairwise comparison finds. The difference is not measured yet
  ([#33](https://github.com/UMass-Rescue/2025-project-roost-evaluation/issues/33));
  [CLIP index](../../README.md#clip-index) describes how to switch to the exact (flat) index.
- **Index wait.** Before the first query, the run waits until a lookup finds the image uploaded last.
  The images uploaded earlier are assumed to be searchable by then, because each rebuild of HMA's
  index includes every signal stored before it; this is not checked image by image.
- **The bundled images.** One bundled series consists of a photograph and edited copies of it, which
  the `clip_float` signal places at small distances from the photograph. The results on the bundled
  images ([reference values](../../README.md#run-the-image-evaluation)) therefore check that a setup
  works; they do not predict the results on other content.
- **Equal weight of series.** The mean mAP gives every series the same weight, whatever its size, so
  it depends on how the images are grouped into series as well as on the matching.
