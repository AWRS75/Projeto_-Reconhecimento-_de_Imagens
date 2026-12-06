"""Métricas de avaliação para detecção de objetos (Q1).

Implementa as métricas clássicas usadas para avaliar detectores:

* **IoU** (*Intersection over Union*) entre duas caixas ``[x1, y1, x2, y2]``.
* Casamento guloso (greedy) entre previsões e *ground truth* por ordem
  decrescente de confiança, cada GT podendo ser usado no máximo uma vez.
* **AP** (*Average Precision*) com interpolação contínua (estilo VOC2010+,
  a mesma ideia usada pelo COCO) e com interpolação em 11 pontos (VOC2007).
* Precisão, recall e F1 no limiar de confiança informado, além do melhor F1
  e do limiar correspondente.

Convenções
----------
- Caixas no formato ``[x1, y1, x2, y2]`` em pixels, com ``x2 > x1`` e
  ``y2 > y1``. Caixas invertidas ou com valores não finitos são rejeitadas
  com :class:`ValueError` (é melhor falhar cedo do que produzir métricas
  silenciosamente erradas).
- ``pred_scores`` deve ter o mesmo tamanho de ``pred_boxes``.

Exemplo
-------
>>> from q1_object_detection.avaliacao_metricas import avaliar_classe
>>> r = avaliar_classe([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.9])
>>> round(r.ap, 3)
1.0
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "ResultadoClasse",
    "avaliar_classe",
    "calcular_iou",
    "curva_precisao_recall",
]

_EPS = 1e-12


@dataclass(frozen=True)
class ResultadoClasse:
    """Resultado da avaliação de uma única classe.

    Os campos ``precisao``, ``recall`` e ``f1`` referem-se ao ponto de
    operação definido por ``score_thresh`` (todas as previsões com
    pontuação ``>= score_thresh``), e não ao último item da curva — isso
    evita o erro comum de reportar uma precisão que depende apenas da
    previsão de menor confiança.

    Attributes:
        precisao: precisão no ponto de operação.
        recall: recall no ponto de operação.
        f1: F1 no ponto de operação.
        ap: Average Precision com interpolação contínua (0.0 se não houver GT).
        ap_11: Average Precision com interpolação em 11 pontos (VOC2007).
        melhor_f1: maior F1 ao longo de toda a curva de confiança.
        limiar_melhor_f1: pontuação de confiança que produz ``melhor_f1``
            (``None`` se não houver previsões).
        iou_medio: IoU médio dos verdadeiros positivos (0.0 se não houver TP).
        tp: número de verdadeiros positivos.
        fp: número de falsos positivos.
        fn: número de falsos negativos.
        total_gt: número de caixas de ground truth.
        total_pred: número de previsões consideradas (após ``score_thresh``).
    """

    precisao: float
    recall: float
    f1: float
    ap: float
    ap_11: float
    melhor_f1: float
    limiar_melhor_f1: float | None
    iou_medio: float
    tp: int
    fp: int
    fn: int
    total_gt: int
    total_pred: int


def _validar_caixa(box: Sequence[float], nome: str = "caixa") -> tuple[float, float, float, float]:
    """Valida e converte uma caixa para ``(x1, y1, x2, y2)``."""
    if len(box) != 4:
        raise ValueError(f"{nome} deve ter 4 coordenadas [x1, y1, x2, y2], recebido {len(box)}.")
    x1, y1, x2, y2 = (float(v) for v in box)
    if not all(np.isfinite([x1, y1, x2, y2])):
        raise ValueError(f"{nome} contém valores não finitos: {box!r}.")
    if x2 < x1 or y2 < y1:
        raise ValueError(
            f"{nome} invertida: {box!r}. Esperado x2 >= x1 e y2 >= y1."
        )
    return x1, y1, x2, y2


def _como_matriz_caixas(boxes: Sequence[Sequence[float]] | np.ndarray, nome: str) -> np.ndarray:
    """Converte uma sequência de caixas em matriz ``(N, 4)`` validada."""
    array = np.asarray(boxes, dtype=float)
    if array.size == 0:
        return np.zeros((0, 4), dtype=float)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError(
            f"{nome} deve ter formato (N, 4), recebido {array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{nome} contém valores não finitos.")
    if np.any(array[:, 2] < array[:, 0]) or np.any(array[:, 3] < array[:, 1]):
        raise ValueError(f"{nome} contém caixas invertidas (x2 < x1 ou y2 < y1).")
    return array


def calcular_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Calcula o IoU entre duas caixas ``[x1, y1, x2, y2]``.

    Returns:
        Valor entre 0.0 e 1.0. Caixas sem área ou sem interseção retornam 0.0.

    Raises:
        ValueError: se alguma caixa for inválida (tamanho, valores ou ordem).
    """
    ax1, ay1, ax2, ay2 = _validar_caixa(box_a, "box_a")
    bx1, by1, bx2, by2 = _validar_caixa(box_b, "box_b")

    largura_inter = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    altura_inter = max(0.0, min(ay2, by2) - max(ay1, by1))
    area_inter = largura_inter * altura_inter

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    uniao = area_a + area_b - area_inter

    if uniao <= _EPS:
        return 0.0
    return float(area_inter / uniao)


def curva_precisao_recall(
    tp: np.ndarray,
    fp: np.ndarray,
    total_gt: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Constrói as curvas de precisão e recall a partir de TP/FP acumulados.

    Args:
        tp: vetor 0/1 indicando verdadeiro positivo para cada previsão.
        fp: vetor 0/1 indicando falso positivo para cada previsão.
        total_gt: quantidade de caixas de ground truth da classe.

    Returns:
        ``(recall, precisao)``, ambos com o mesmo tamanho de ``tp``.
    """
    tp = np.asarray(tp, dtype=float).ravel()
    fp = np.asarray(fp, dtype=float).ravel()
    if tp.size != fp.size:
        raise ValueError("tp e fp devem ter o mesmo tamanho.")

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    denominador_recall = max(int(total_gt), 1)
    recall = tp_cum / denominador_recall
    precisao = tp_cum / np.maximum(tp_cum + fp_cum, _EPS)
    return recall, precisao


def _ap_continua(precisao: np.ndarray, recall: np.ndarray, total_gt: int) -> float:
    """AP com interpolação contínua (envelope de precisão, estilo VOC2010+)."""
    if total_gt <= 0 or precisao.size == 0:
        return 0.0

    # Envelope: para cada nível de recall, a maior precisão alcançável.
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precisao, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    indices = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1])
    return float(np.clip(ap, 0.0, 1.0))


def _ap_11_pontos(precisao: np.ndarray, recall: np.ndarray, total_gt: int) -> float:
    """AP com interpolação em 11 pontos (VOC2007)."""
    if total_gt <= 0 or precisao.size == 0:
        return 0.0
    pontos = np.linspace(0.0, 1.0, 11)
    valores = []
    for ponto in pontos:
        mascara = recall >= ponto
        valores.append(float(np.max(precisao[mascara])) if np.any(mascara) else 0.0)
    return float(np.clip(np.mean(valores), 0.0, 1.0))


def avaliar_classe(
    gt_boxes: Sequence[Sequence[float]] | np.ndarray,
    pred_boxes: Sequence[Sequence[float]] | np.ndarray,
    pred_scores: Sequence[float] | np.ndarray,
    iou_thresh: float = 0.5,
    score_thresh: float = 0.0,
) -> ResultadoClasse:
    """Avalia uma classe com IoU, precisão, recall, F1 e AP.

    Args:
        gt_boxes: caixas de ground truth da classe, formato ``(N, 4)``.
        pred_boxes: caixas previstas para a mesma classe, formato ``(M, 4)``.
        pred_scores: confiança de cada previsão, tamanho ``M``.
        iou_thresh: IoU mínimo para considerar uma previsão correta.
        score_thresh: confiança mínima; previsões abaixo são descartadas
            antes do casamento (padrão 0.0, isto é, todas).

    Returns:
        :class:`ResultadoClasse` com as métricas.

    Raises:
        ValueError: para caixas/scores inválidos ou parâmetros fora de faixa.

    Notes:
        O casamento é guloso: as previsões são ordenadas por confiança
        decrescente e cada uma é associada ao GT ainda livre com maior IoU.
        Previsões duplicadas sobre o mesmo GT viram falsos positivos, como
        nos protocolos COCO/VOC.
    """
    if not 0.0 < float(iou_thresh) <= 1.0:
        raise ValueError(f"iou_thresh deve estar em (0, 1], recebido {iou_thresh}.")
    if not np.isfinite(score_thresh):
        raise ValueError("score_thresh deve ser um número finito.")

    gt = _como_matriz_caixas(gt_boxes, "gt_boxes")
    pred = _como_matriz_caixas(pred_boxes, "pred_boxes")
    scores = np.asarray(pred_scores, dtype=float).ravel()
    if scores.size != pred.shape[0]:
        raise ValueError(
            f"pred_scores tem {scores.size} valores, mas pred_boxes tem "
            f"{pred.shape[0]} caixas."
        )
    if not np.all(np.isfinite(scores)):
        raise ValueError("pred_scores contém valores não finitos (NaN/inf).")

    # Aplica o limiar de confiança antes do casamento.
    if pred.shape[0]:
        manter = scores >= float(score_thresh)
        pred = pred[manter]
        scores = scores[manter]

    ordem = np.argsort(-scores, kind="stable")
    pred = pred[ordem]
    scores = scores[ordem]

    n_pred = pred.shape[0]
    n_gt = gt.shape[0]

    tp = np.zeros(n_pred, dtype=float)
    fp = np.zeros(n_pred, dtype=float)
    ious_tp: list[float] = []
    gt_usados = np.zeros(n_gt, dtype=bool)

    for i in range(n_pred):
        melhor_iou = 0.0
        melhor_gt = -1
        for j in range(n_gt):
            if gt_usados[j]:
                continue
            iou = calcular_iou(pred[i], gt[j])
            if iou > melhor_iou:
                melhor_iou = iou
                melhor_gt = j

        if melhor_gt >= 0 and melhor_iou >= float(iou_thresh):
            tp[i] = 1.0
            gt_usados[melhor_gt] = True
            ious_tp.append(melhor_iou)
        else:
            fp[i] = 1.0

    recall, precisao = curva_precisao_recall(tp, fp, n_gt)

    tp_total = int(tp.sum())
    fp_total = int(fp.sum())
    fn_total = int(n_gt - tp_total)

    precisao_operacao = tp_total / n_pred if n_pred else 0.0
    recall_operacao = tp_total / n_gt if n_gt else 0.0
    f1_operacao = (
        2.0 * precisao_operacao * recall_operacao / (precisao_operacao + recall_operacao)
        if (precisao_operacao + recall_operacao) > 0.0
        else 0.0
    )

    if n_pred:
        denominador = np.maximum(precisao + recall, _EPS)
        f1_curva = 2.0 * precisao * recall / denominador
        indice_melhor = int(np.argmax(f1_curva))
        melhor_f1 = float(f1_curva[indice_melhor])
        limiar_melhor = float(scores[indice_melhor])
    else:
        melhor_f1 = 0.0
        limiar_melhor = None

    return ResultadoClasse(
        precisao=float(precisao_operacao),
        recall=float(recall_operacao),
        f1=float(f1_operacao),
        ap=_ap_continua(precisao, recall, n_gt),
        ap_11=_ap_11_pontos(precisao, recall, n_gt),
        melhor_f1=melhor_f1,
        limiar_melhor_f1=limiar_melhor,
        iou_medio=float(np.mean(ious_tp)) if ious_tp else 0.0,
        tp=tp_total,
        fp=fp_total,
        fn=fn_total,
        total_gt=int(n_gt),
        total_pred=int(n_pred),
    )


def _formatar(resultado: ResultadoClasse) -> str:
    limiar = (
        "n/d" if resultado.limiar_melhor_f1 is None
        else f"{resultado.limiar_melhor_f1:.2f}"
    )
    return (
        f"P={resultado.precisao:.3f} R={resultado.recall:.3f} "
        f"F1={resultado.f1:.3f} AP={resultado.ap:.3f} "
        f"AP11={resultado.ap_11:.3f} bestF1={resultado.melhor_f1:.3f}@{limiar} "
        f"TP={resultado.tp} FP={resultado.fp} FN={resultado.fn}"
    )


def _demo() -> None:
    """Demonstração com o exemplo do enunciado e casos-limite."""
    gt = [[50, 50, 200, 300], [220, 60, 350, 310]]
    pred = [[55, 48, 198, 305], [215, 65, 345, 300], [400, 100, 480, 200]]
    scores = [0.95, 0.88, 0.60]

    print("Exemplo da Q1 (2 pessoas no GT, 3 detecções):")
    for limiar in (0.0, 0.5, 0.9):
        resultado = avaliar_classe(gt, pred, scores, score_thresh=limiar)
        print(f"  limiar={limiar:.1f} -> {_formatar(resultado)}")

    print("\nCasos-limite:")
    perfeito = avaliar_classe(gt, gt, [0.99, 0.98])
    print(f"  previsão perfeita     -> {_formatar(perfeito)}")
    sem_gt = avaliar_classe([], pred, scores)
    print(f"  sem ground truth      -> {_formatar(sem_gt)}")
    sem_pred = avaliar_classe(gt, [], [])
    print(f"  sem previsões         -> {_formatar(sem_pred)}")


if __name__ == "__main__":
    _demo()
