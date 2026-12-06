"""Testes das métricas de detecção de objetos (Q1).

Execute a partir da raiz do projeto:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np

from q1_object_detection.avaliacao_metricas import (
    avaliar_classe,
    calcular_iou,
    curva_precisao_recall,
)


class TestIoU(unittest.TestCase):
    def test_caixas_identicas(self) -> None:
        self.assertAlmostEqual(calcular_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_caixas_disjuntas(self) -> None:
        self.assertAlmostEqual(calcular_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_caixas_que_apenas_se_tocam(self) -> None:
        self.assertAlmostEqual(calcular_iou([0, 0, 10, 10], [10, 0, 20, 10]), 0.0)

    def test_sobreposicao_parcial(self) -> None:
        # interseção 5x10 = 50; união 100 + 100 - 50 = 150.
        self.assertAlmostEqual(calcular_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)

    def test_caixa_degenerada(self) -> None:
        self.assertAlmostEqual(calcular_iou([0, 0, 0, 0], [0, 0, 10, 10]), 0.0)

    def test_rejeita_tamanho_invalido(self) -> None:
        with self.assertRaises(ValueError):
            calcular_iou([0, 0, 10], [0, 0, 10, 10])

    def test_rejeita_caixa_invertida(self) -> None:
        with self.assertRaises(ValueError):
            calcular_iou([10, 0, 0, 10], [0, 0, 10, 10])

    def test_rejeita_valores_nao_finitos(self) -> None:
        with self.assertRaises(ValueError):
            calcular_iou([0, 0, float("nan"), 10], [0, 0, 10, 10])


class TestCurvaPrecisaoRecall(unittest.TestCase):
    def test_curva_basica(self) -> None:
        recall, precisao = curva_precisao_recall(
            np.array([1, 1, 0]), np.array([0, 0, 1]), total_gt=2
        )
        np.testing.assert_allclose(recall, [0.5, 1.0, 1.0])
        np.testing.assert_allclose(precisao, [1.0, 1.0, 2 / 3])

    def test_tamanhos_diferentes(self) -> None:
        with self.assertRaises(ValueError):
            curva_precisao_recall(np.array([1]), np.array([0, 1]), total_gt=1)


class TestAvaliarClasse(unittest.TestCase):
    def test_previsao_perfeita(self) -> None:
        resultado = avaliar_classe(
            [[0, 0, 10, 10], [20, 20, 30, 30]],
            [[0, 0, 10, 10], [20, 20, 30, 30]],
            [0.9, 0.8],
        )
        self.assertAlmostEqual(resultado.ap, 1.0)
        self.assertAlmostEqual(resultado.ap_11, 1.0)
        self.assertAlmostEqual(resultado.precisao, 1.0)
        self.assertAlmostEqual(resultado.recall, 1.0)
        self.assertAlmostEqual(resultado.f1, 1.0)
        self.assertEqual((resultado.tp, resultado.fp, resultado.fn), (2, 0, 0))
        self.assertEqual(resultado.total_pred, 2)
        self.assertAlmostEqual(resultado.iou_medio, 1.0)

    def test_falso_positivo(self) -> None:
        resultado = avaliar_classe(
            [[0, 0, 10, 10]], [[50, 50, 60, 60]], [0.99]
        )
        self.assertEqual((resultado.tp, resultado.fp, resultado.fn), (0, 1, 1))
        self.assertAlmostEqual(resultado.ap, 0.0)
        self.assertAlmostEqual(resultado.precisao, 0.0)

    def test_duplicata_conta_como_falso_positivo(self) -> None:
        resultado = avaliar_classe(
            [[0, 0, 10, 10]],
            [[0, 0, 10, 10], [0, 0, 10, 10]],
            [0.9, 0.8],
        )
        self.assertEqual((resultado.tp, resultado.fp, resultado.fn), (1, 1, 0))
        self.assertAlmostEqual(resultado.precisao, 0.5)
        self.assertAlmostEqual(resultado.recall, 1.0)
        # O AP não é penalizado depois que o recall chega a 1.0 (comportamento
        # padrão do protocolo VOC/COCO).
        self.assertAlmostEqual(resultado.ap, 1.0)

    def test_valor_conhecido_de_ap(self) -> None:
        # TP, FP, TP => precisão 1.0, 0.5, 0.667 e recall 0.5, 0.5, 1.0.
        resultado = avaliar_classe(
            [[0, 0, 10, 10], [20, 20, 30, 30]],
            [[0, 0, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30]],
            [0.9, 0.8, 0.7],
        )
        self.assertAlmostEqual(resultado.ap, 5 / 6, places=6)
        self.assertAlmostEqual(resultado.ap_11, (6 * 1.0 + 5 * (2 / 3)) / 11, places=6)
        self.assertAlmostEqual(resultado.precisao, 2 / 3, places=6)
        self.assertAlmostEqual(resultado.recall, 1.0)

    def test_melhor_f1_aponta_limiar_correto(self) -> None:
        resultado = avaliar_classe(
            [[0, 0, 10, 10], [20, 20, 30, 30]],
            [[0, 0, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30]],
            [0.9, 0.8, 0.7],
        )
        self.assertAlmostEqual(resultado.melhor_f1, 0.8, places=6)
        self.assertAlmostEqual(resultado.limiar_melhor_f1, 0.7, places=6)

    def test_limiar_de_confianca_descarta_previsoes(self) -> None:
        resultado = avaliar_classe(
            [[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.2], score_thresh=0.5
        )
        self.assertEqual(resultado.total_pred, 0)
        self.assertEqual((resultado.tp, resultado.fp, resultado.fn), (0, 0, 1))
        self.assertAlmostEqual(resultado.ap, 0.0)
        self.assertIsNone(resultado.limiar_melhor_f1)

    def test_ordem_das_previsoes_nao_altera_resultado(self) -> None:
        gt = [[0, 0, 10, 10], [20, 20, 30, 30]]
        caixas = [[0, 0, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30]]
        scores = [0.9, 0.8, 0.7]

        normal = avaliar_classe(gt, caixas, scores)
        invertido = avaliar_classe(gt, caixas[::-1], scores[::-1])
        self.assertEqual(normal, invertido)

    def test_sem_ground_truth(self) -> None:
        resultado = avaliar_classe([], [[0, 0, 10, 10]], [0.9])
        self.assertEqual(resultado.total_gt, 0)
        self.assertEqual((resultado.tp, resultado.fp, resultado.fn), (0, 1, 0))
        self.assertAlmostEqual(resultado.ap, 0.0)
        self.assertAlmostEqual(resultado.recall, 0.0)

    def test_sem_previsoes(self) -> None:
        resultado = avaliar_classe([[0, 0, 10, 10], [20, 20, 30, 30]], [], [])
        self.assertEqual(resultado.total_pred, 0)
        self.assertEqual((resultado.tp, resultado.fp, resultado.fn), (0, 0, 2))
        self.assertAlmostEqual(resultado.ap, 0.0)
        self.assertAlmostEqual(resultado.recall, 0.0)
        self.assertIsNone(resultado.limiar_melhor_f1)

    def test_gt_e_predicoes_vazios(self) -> None:
        resultado = avaliar_classe([], [], [])
        self.assertEqual((resultado.tp, resultado.fp, resultado.fn), (0, 0, 0))
        self.assertAlmostEqual(resultado.ap, 0.0)
        self.assertAlmostEqual(resultado.precisao, 0.0)

    def test_rejeita_scores_de_tamanho_diferente(self) -> None:
        with self.assertRaises(ValueError):
            avaliar_classe([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.9, 0.8])

    def test_rejeita_iou_thresh_fora_da_faixa(self) -> None:
        for invalido in (0.0, -0.5, 1.5):
            with self.assertRaises(ValueError):
                avaliar_classe([[0, 0, 10, 10]], [[0, 0, 10, 10]], [0.9], iou_thresh=invalido)

    def test_rejeita_caixas_com_formato_invalido(self) -> None:
        with self.assertRaises(ValueError):
            avaliar_classe([[0, 0, 10]], [[0, 0, 10, 10]], [0.9])


if __name__ == "__main__":
    unittest.main()
