import numpy as np

def calcular_iou(box_a, box_b):
    xA = max(box_a[0], box_b[0])
    yA = max(box_a[1], box_b[1])
    xB = min(box_a[2], box_b[2])
    yB = min(box_a[3], box_b[3])

    inter_area = max(0, xB - xA) * max(0, yB - yA)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    union = float(area_a + area_b - inter_area)
    return inter_area / union if union > 0 else 0.0

def avaliar_classe(gt_boxes, pred_boxes, pred_scores, iou_thresh=0.5):
    ordem = np.argsort(-np.array(pred_scores))
    pred_boxes = [pred_boxes[i] for i in ordem]

    tp = np.zeros(len(pred_boxes))
    fp = np.zeros(len(pred_boxes))
    gt_usados = set()

    for i, pbox in enumerate(pred_boxes):
        melhor_iou = 0.0
        melhor_gt = -1
        for j, gbox in enumerate(gt_boxes):
            if j in gt_usados:
                continue
            iou = calcular_iou(pbox, gbox)
            if iou > melhor_iou:
                melhor_iou = iou
                melhor_gt = j

        if melhor_iou >= iou_thresh:
            tp[i] = 1
            gt_usados.add(melhor_gt)
        else:
            fp[i] = 1

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recalls = tp_cum / max(len(gt_boxes), 1)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    ap = np.mean([
        np.max(precisions[recalls >= r]) if np.any(recalls >= r) else 0.0
        for r in np.linspace(0, 1, 11)
    ])
    return precisions[-1] if len(precisions) else 0.0, recalls[-1] if len(recalls) else 0.0, ap

if __name__ == "__main__":
    gt_pessoa = [[50, 50, 200, 300], [220, 60, 350, 310]]
    pred_pessoa = [[55, 48, 198, 305], [215, 65, 345, 300], [400, 100, 480, 200]]
    scores_pessoa = [0.95, 0.88, 0.60]

    p, r, ap = avaliar_classe(gt_pessoa, pred_pessoa, scores_pessoa)
    print(f"Classe Pessoa -> Precisão: {p:.2f} | Recall: {r:.2f} | AP@0.5: {ap:.2f}")
