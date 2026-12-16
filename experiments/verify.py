"""Independent checks for the NumPy OpenCLIP lab. Run with python -m experiments.verify."""
import csv
import json
import math
import platform

from test import Test
import numpy as np
import PIL


def check(condition, description):
    if not condition:
        raise AssertionError(description)


def expect_invalid(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError(f"Accepted invalid input: {function}")


def scalar_loss(images, texts, scale):
    """Compute a small FP64 cross-check using scalar dot products and log probabilities."""
    logits = [[scale * math.fsum(float(left) * float(right) for left, right in zip(image, text))
               for text in texts] for image in images]
    losses = []
    for matrix in (logits, zip(*logits)):
        for index, row in enumerate(matrix):
            peak = max(row)
            total = math.fsum(math.exp(value - peak) for value in row)
            losses.append(math.log(total) - (row[index] - peak))
    return math.fsum(losses) / len(losses)


def check_boundaries(lab):
    """Exercise batch layout, masking, invalid inputs, stable ties and large logits."""
    model = lab.model
    tokens = model.preprocess_text(["", "word " * 200, "panda", "panda<end_of_text> cat"])
    check(tokens.shape == (4, 77) and tokens[0, 1] == 49407 and tokens[1, -1] == 49407,
          "Empty or truncated text lost its end token")
    vectors = model.text_encoder(tokens)
    np.testing.assert_allclose(vectors[2], vectors[3], atol=1e-5)
    expect_invalid(model.text_encoder, tokens[:, :-1])
    expect_invalid(model.text_encoder, tokens[:1] * 0)
    expect_invalid(model.text_encoder, tokens[:1] - 1)
    expect_invalid(model.image_encoder.patchify, np.zeros((1, 3, 224, 223)))
    expect_invalid(model.contrastive_loss, lab.images[:0], lab.texts[:0])
    expect_invalid(model.contrastive_loss, lab.images[:2], lab.texts[:3])
    expect_invalid(model.similarity, lab.images, lab.texts[:, :-1])
    check(model.similarity(lab.images[:2], lab.texts[:3]).shape == (2, 3), "Rectangular scores")
    check(model.rank([0.2, 0.5, 0.5]).tolist() == [1, 2, 0], "Tied scores")
    check(model.contrastive_loss(lab.images[:1], lab.texts[:1]) == 0, "Single pair")
    tied = np.tile(lab.images[:1], (3, 1))
    check(abs(model.contrastive_loss(tied, tied) - math.log(3)) < 1e-6, "Equal logits")
    pixels = np.concatenate([model.preprocess_image(lab.image_root / row["image"])
                             for row in lab.gallery[:2]])
    np.testing.assert_allclose(model.image_encoder(pixels), lab.images[:2], atol=5e-5, rtol=5e-4)
    projection = model.image_encoder.projection
    try:
        model.image_encoder.projection = np.zeros_like(projection)
        check((model.image_encoder(pixels[:1]) == 0).all(), "Zero-length output")
    finally:
        model.image_encoder.projection = projection
    print("PASS: batch vs single, first EOT, causal mask, truncation, ties and invalid inputs")


def compare_queries(lab):
    """Keep the gallery fixed and compare short prompts in two languages."""
    pairs = [(7, "a giant panda relaxing in Chengdu", "一只在成都休息的大熊猫"),
             (1, "scoops of ice cream", "几勺冰淇淋"),
             (6, "a vintage car", "一辆老式汽车"),
             (4, "a flock of birds flying over water", "一群鸟飞过水面")]
    prompts = [(target, language, sentence) for target, english, chinese in pairs
               for language, sentence in (("en", english), ("zh", chinese))]
    prompts.extend([(1, "retry-zh", "一张冰淇淋的照片"),
                    (1, "retry-zh", "冰淇淋"),
                    (1, "retry-mixed", "几勺冰淇淋 ice cream")])
    encoded = lab.model.encode_text([sentence for _, _, sentence in prompts])
    rows = []
    for (target, language, sentence), scores in zip(prompts, lab.model.similarity(lab.images, encoded).T):
        order = lab.model.rank(scores).tolist()
        best, second = order[:2]
        rows.append(dict(query=sentence, language=language, target=target, best=best,
                         target_score=float(scores[target]),
                         target_rank=order.index(target) + 1, score=float(scores[best]),
                         runner_up=second, margin=float(scores[best] - scores[second]),
                         headline=lab.gallery[best]["headline"]))
        print(f"{sentence} | expected={target} top1={best} rank={order.index(target)+1}")
    return rows


def compare_fields(lab, output):
    """Hold images fixed and compare retrieval with the caption, headline, or both."""
    rows = []
    for field in ("caption", "headline", "text"):
        texts = lab.texts if field == "text" else lab.model.encode_text([item[field] for item in lab.gallery])
        scores = lab.model.similarity(lab.images, texts)
        for direction, matrix in (("I2T", scores), ("T2I", scores.T)):
            for index, row in enumerate(matrix):
                order = lab.model.rank(row).tolist()
                rows.append([field, direction, index, order[0], order.index(index) + 1])
            ranks = [record[-1] for record in rows[-len(matrix):]]
            print(f"{field:9} {direction} top1={ranks.count(1)}/{len(ranks)} top3={sum(rank <= 3 for rank in ranks)}/{len(ranks)}")
    with (output / "fields.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["field", "direction", "query_index", "best_index", "target_rank"])
        writer.writerows(rows)


def main():
    """Measure reference errors and compare aligned pairs with a cyclic one-row mismatch."""
    lab = Test()
    model = lab.model
    output = lab.root / "evidence"
    output.mkdir(exist_ok=True)
    metrics = dict(python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__)
    with np.load(lab.root / "demo_data/reference.npz", allow_pickle=False) as teacher:
        tokens = model.preprocess_text([row["text"] for row in lab.gallery])
        np.testing.assert_array_equal(tokens, teacher["tokens"])
        for name, features in (("image", lab.images), ("text", lab.texts)):
            reference = teacher[name + "_embeddings"]
            np.testing.assert_allclose(features, reference, rtol=5e-4, atol=5e-5)
            metrics[name + "_max_abs_error"] = float(abs(features - reference).max())
            lengths = np.sqrt((features * features).sum(axis=1))
            metrics[name + "_max_norm_error"] = float(abs(lengths - 1).max())
            np.testing.assert_allclose(lengths, 1, atol=1e-6)
    metrics["scale"] = float(np.exp(model.weights["logit_scale"]).item())
    check_boundaries(lab)
    shifted = np.concatenate((lab.texts[1:], lab.texts[:1]))
    for name, texts in (("aligned", lab.texts), ("shifted", shifted)):
        loss = model.contrastive_loss(lab.images, texts)
        independent = scalar_loss(lab.images, texts, metrics["scale"])
        metrics[name + "_loss"] = loss
        metrics[name + "_scalar_loss"] = independent
        check(math.isclose(loss, independent, rel_tol=1e-5, abs_tol=1e-6), "FP64 loss discrepancy")
    check(metrics["aligned_loss"] < metrics["shifted_loss"], "Unexpected loss ordering")
    matrix = model.similarity(lab.images, lab.texts)
    for label, scores in (("image_to_text", matrix), ("text_to_image", matrix.T)):
        ranks = [model.rank(row).tolist().index(index) + 1 for index, row in enumerate(scores)]
        metrics[label + "_top1"] = ranks.count(1)
        metrics[label + "_top3"] = sum(rank <= 3 for rank in ranks)
    with (output / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image/text", *range(len(lab.gallery))])
        for index, row in enumerate(matrix):
            writer.writerow([index, *row])
    rows = compare_queries(lab)
    compare_fields(lab, output)
    with (output / "queries.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = json.dumps(metrics, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
