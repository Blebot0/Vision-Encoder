"""Test metrics for reconstruction, retrieval, and segmentation."""

import torch

IGNORE_INDEX = 255


def l1_distance(prediction, target):
    return (prediction - target).abs().mean()


def mean_dice(logits, target, num_classes, ignore_index=IGNORE_INDEX):
    prediction = logits.argmax(dim=1)
    valid = target != ignore_index
    scores = []
    for class_id in range(num_classes):
        pred_c = (prediction == class_id) & valid
        true_c = (target == class_id) & valid
        intersection = (pred_c & true_c).sum().float()
        denom = pred_c.sum() + true_c.sum()
        if int(denom) == 0:
            scores.append(intersection.new_tensor(1.0))
        else:
            scores.append((2.0 * intersection) / denom.float())
    return torch.stack(scores).mean()


def confusion(prediction, target, num_classes, ignore_index=IGNORE_INDEX):
    valid = target != ignore_index
    pred = prediction[valid].view(-1).long()
    true = target[valid].view(-1).long()
    keep = (true >= 0) & (true < num_classes) & (pred >= 0) & (pred < num_classes)
    index = true[keep] * num_classes + pred[keep]
    return torch.bincount(index, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def scores_from_confusion(matrix):
    intersection = matrix.diag().float()
    target_count = matrix.sum(dim=1).float()
    pred_count = matrix.sum(dim=0).float()
    union = target_count + pred_count - intersection
    iou = []
    dice = []
    for class_id in range(matrix.shape[0]):
        if int(target_count[class_id]) == 0 and int(pred_count[class_id]) == 0:
            iou.append(intersection.new_tensor(1.0))
            dice.append(intersection.new_tensor(1.0))
            continue
        iou.append(intersection[class_id] / union[class_id].clamp(min=1.0))
        dice.append((2.0 * intersection[class_id]) / (target_count[class_id] + pred_count[class_id]).clamp(min=1.0))
    return torch.stack(iou).mean(), torch.stack(dice).mean()


def five_nn(train_vectors, train_labels, query_vectors, query_labels, k=5):
    """Majority vote over cosine neighbors. A tie uses the nearer neighbor's class."""
    if train_vectors.shape[0] < k:
        raise ValueError("need at least %d train vectors" % k)
    similarity = query_vectors @ train_vectors.t()
    _, index = similarity.topk(k, dim=1, largest=True)
    neighbor_labels = train_labels[index]
    chosen = []
    hits = []
    for row in range(neighbor_labels.shape[0]):
        labels = [int(value) for value in neighbor_labels[row].tolist()]
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        best = max(counts.values())
        tied = set(label for label, count in counts.items() if count == best)
        prediction = labels[0]
        for label in labels:
            if label in tied:
                prediction = label
                break
        chosen.append(prediction)
        hits.append(int(query_labels[row]) in labels)
    pred = torch.tensor(chosen, dtype=query_labels.dtype)
    knn_acc = (pred == query_labels.cpu()).float().mean().item()
    recall = torch.tensor(hits, dtype=torch.float32).mean().item()
    return knn_acc, recall


def classification_accuracy(logits, labels):
    return (logits.argmax(dim=1) == labels).float().mean()


def _check():
    target = torch.ones(2, 3, 4, 4)
    zeros = torch.zeros_like(target)
    if abs(l1_distance(zeros, target).item() - 1.0) > 1e-6:
        raise SystemExit("zeroed reconstruction L1")
    logits = torch.zeros(1, 2, 2, 2)
    mask = torch.tensor([[[0, 1], [1, 0]]])
    logits[0, 0, 0, 0] = 8
    logits[0, 1, 0, 1] = 8
    logits[0, 1, 1, 0] = 8
    logits[0, 0, 1, 1] = 8
    if abs(mean_dice(logits, mask, 2).item() - 1.0) > 1e-5:
        raise SystemExit("perfect mask dice")
    matrix = confusion(logits.argmax(1), mask, 2)
    miou, dice = scores_from_confusion(matrix)
    if abs(miou.item() - 1.0) > 1e-5 or abs(dice.item() - 1.0) > 1e-5:
        raise SystemExit("perfect mask miou")
    # Cosines decrease down the list, so neighbor order is fixed.
    # Votes tie between class 1 and class 0; the nearer neighbor is class 1.
    train = torch.nn.functional.normalize(torch.tensor([
        [1.0, 0.0],
        [0.9, 0.1],
        [0.8, 0.2],
        [0.7, 0.3],
        [0.0, 1.0],
    ]), dim=1)
    train_labels = torch.tensor([1, 0, 0, 1, 2])
    query = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0]]), dim=1)
    knn_acc, recall = five_nn(train, train_labels, query, torch.tensor([1]))
    if abs(knn_acc - 1.0) > 1e-6 or abs(recall - 1.0) > 1e-6:
        raise SystemExit("knn tie break failed: %s %s" % (knn_acc, recall))
    print("metrics ok")


if __name__ == "__main__":
    _check()
