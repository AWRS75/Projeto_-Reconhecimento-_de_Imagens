"""Testes dos utilitários da Q1 que não dependem de TensorFlow."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from q1_object_detection.detector_webcam import (
    COCO_LABELS,
    Deteccao,
    MedidorFPS,
    converter_caixa,
    desenhar_deteccoes,
    validar_fonte_modelo,
)


class TestValidarFonteModelo(unittest.TestCase):
    def test_https_aceito(self) -> None:
        url = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
        self.assertEqual(validar_fonte_modelo(url), url)

    def test_http_rejeitado(self) -> None:
        with self.assertRaises(ValueError):
            validar_fonte_modelo("http://tfhub.dev/tensorflow/ssd_mobilenet_v2/2")

    def test_caminho_local_aceito(self) -> None:
        self.assertEqual(validar_fonte_modelo("./modelo_local"), "./modelo_local")

    def test_vazio_rejeitado(self) -> None:
        with self.assertRaises(ValueError):
            validar_fonte_modelo("   ")

    def test_esquema_invalido_rejeitado(self) -> None:
        with self.assertRaises(ValueError):
            validar_fonte_modelo("ftp://exemplo.com/modelo")


class TestConverterCaixa(unittest.TestCase):
    def test_caixa_cheia(self) -> None:
        self.assertEqual(converter_caixa(0.0, 0.0, 1.0, 1.0, 640, 480), (0, 0, 640, 480))

    def test_coordenadas_negativas_sao_recortadas(self) -> None:
        self.assertEqual(
            converter_caixa(-0.1, -0.1, 0.5, 0.5, 100, 100), (0, 0, 50, 50)
        )

    def test_coordenadas_acima_de_um_sao_recortadas(self) -> None:
        self.assertEqual(
            converter_caixa(0.9, 0.9, 1.5, 1.5, 100, 100), (90, 90, 100, 100)
        )

    def test_caixa_degenerada_tem_pelo_menos_1_pixel(self) -> None:
        x1, y1, x2, y2 = converter_caixa(0.5, 0.5, 0.5, 0.5, 100, 100)
        self.assertGreater(x2, x1)
        self.assertGreater(y2, y1)

    def test_dimensoes_invalidas(self) -> None:
        with self.assertRaises(ValueError):
            converter_caixa(0.0, 0.0, 1.0, 1.0, 0, 480)


class TestMedidorFPS(unittest.TestCase):
    def test_primeira_amostra_e_zero(self) -> None:
        medidor = MedidorFPS()
        self.assertEqual(medidor.atualizar(), 0.0)

    def test_fps_positivo(self) -> None:
        medidor = MedidorFPS()
        medidor.atualizar()
        import time

        time.sleep(0.01)
        self.assertGreater(medidor.atualizar(), 0.0)

    def test_janela_invalida(self) -> None:
        with self.assertRaises(ValueError):
            MedidorFPS(janela=1)


class TestDesenho(unittest.TestCase):
    def test_desenha_sem_alterar_formato(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        deteccoes = [Deteccao("Pessoa", 0.9, (10, 2, 200, 200))]
        resultado = desenhar_deteccoes(frame, deteccoes, fps=12.5)
        self.assertIs(resultado, frame)
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertGreater(int(frame.sum()), 0)

    def test_lista_vazia_apenas_desenha_fps(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        desenhar_deteccoes(frame, [], fps=None)
        self.assertEqual(int(frame.sum()), 0)

    def test_rotulos_do_coco(self) -> None:
        self.assertEqual(COCO_LABELS[1], "Pessoa")
        self.assertEqual(COCO_LABELS[62], "Cadeira")
        self.assertEqual(COCO_LABELS[77], "Celular")

    def test_deteccao_congelada(self) -> None:
        deteccao = Deteccao("Pessoa", 0.9, (0, 0, 10, 10))
        with self.assertRaises(FrozenInstanceError):
            deteccao.rotulo = "Outro"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
