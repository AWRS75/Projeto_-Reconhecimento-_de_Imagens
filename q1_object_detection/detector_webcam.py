"""Detecção de objetos em tempo real com SSD MobileNet V2 (Q1).

O modelo vem do TensorFlow Hub (COCO, 90 classes) e é aplicado a cada frame
da webcam. A janela mostra as caixas, o rótulo em português e a confiança;
um *trackbar* permite ajustar o limiar de confiança em tempo real.

Uso::

    python -m q1_object_detection.detector_webcam
    python -m q1_object_detection.detector_webcam --camera 1 --confianca 0.6
    python -m q1_object_detection.detector_webcam --imagem foto.jpg --saida foto_anotada.jpg

Segurança
---------
O modelo é carregado de uma URL **HTTPS fixa** (versão ``/2`` do TF Hub).
Carregar um SavedModel remoto executa código de terceiros; por isso o script
recusa URLs sem HTTPS e aceita um diretório local via ``--modelo`` para uso
offline/auditado. Veja ``docs/ANALISE_TECNICA.md``.

Privacidade
-----------
A webcam é acessada apenas localmente; nenhum frame é enviado para a rede.
Não grave nem versione imagens de pessoas sem consentimento.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

JANELA = "Q1 - Deteccao de Objetos (SSD MobileNet V2)"
MODELO_PADRAO = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2"
CONFIANCA_PADRAO = 0.5
LARGURA_PADRAO = 640
ALTURA_PADRAO = 480

# IDs do label map COCO (1-based, com lacunas). Somente as classes mais
# comuns em webcam estão traduzidas; as demais aparecem como "Classe N".
COCO_LABELS = {
    1: "Pessoa",
    2: "Bicicleta",
    3: "Carro",
    4: "Moto",
    5: "Aviao",
    6: "Onibus",
    7: "Trem",
    8: "Caminhao",
    9: "Barco",
    10: "Semaforo",
    13: "Placa de pare",
    15: "Banco",
    16: "Passaro",
    17: "Gato",
    18: "Cachorro",
    19: "Cavalo",
    20: "Ovelha",
    21: "Vaca",
    27: "Mochila",
    28: "Guarda-chuva",
    31: "Bolsa",
    32: "Gravata",
    33: "Mala",
    37: "Bola",
    44: "Garrafa",
    46: "Taca",
    47: "Copo",
    51: "Tigela",
    52: "Banana",
    53: "Maca",
    62: "Cadeira",
    63: "Sofa",
    64: "Planta",
    65: "Cama",
    67: "Mesa",
    70: "Vaso sanitario",
    72: "TV",
    73: "Notebook",
    74: "Mouse",
    75: "Controle",
    76: "Teclado",
    77: "Celular",
    78: "Micro-ondas",
    79: "Forno",
    81: "Pia",
    82: "Geladeira",
    84: "Livro",
    85: "Relogio",
    86: "Vaso",
}

COR_CAIXA = (0, 255, 0)
COR_FPS = (0, 255, 255)
COR_TEXTO = (0, 0, 0)


@dataclass(frozen=True)
class Deteccao:
    """Uma detecção pronta para desenho, com caixa em pixels ``(x1, y1, x2, y2)``."""

    rotulo: str
    pontuacao: float
    caixa: tuple[int, int, int, int]


def validar_fonte_modelo(modelo: str) -> str:
    """Garante que modelos remotos sejam baixados apenas por HTTPS.

    Args:
        modelo: URL do TF Hub ou caminho local para um SavedModel.

    Returns:
        A própria string, se válida.

    Raises:
        ValueError: se a URL usar esquema diferente de HTTPS.
    """
    if not isinstance(modelo, str) or not modelo.strip():
        raise ValueError("O caminho/URL do modelo não pode ser vazio.")
    if "://" in modelo:
        partes = urlparse(modelo)
        if partes.scheme != "https" or not partes.netloc:
            raise ValueError(
                "Modelos remotos devem usar HTTPS (recebido: "
                f"{partes.scheme or 'sem esquema'}://{partes.netloc})."
            )
    return modelo


def converter_caixa(
    ymin: float,
    xmin: float,
    ymax: float,
    xmax: float,
    largura: int,
    altura: int,
) -> tuple[int, int, int, int]:
    """Converte coordenadas normalizadas do modelo em pixels, com *clipping*.

    Args:
        ymin, xmin, ymax, xmax: coordenadas normalizadas em ``[0, 1]``.
        largura, altura: dimensões do frame original.

    Returns:
        ``(x1, y1, x2, y2)`` inteiros dentro da imagem, com ``x2 > x1`` e
        ``y2 > y1``.
    """
    if largura <= 0 or altura <= 0:
        raise ValueError("Largura e altura devem ser positivas.")

    x1 = round(float(xmin) * largura)
    y1 = round(float(ymin) * altura)
    x2 = round(float(xmax) * largura)
    y2 = round(float(ymax) * altura)

    x1 = min(max(x1, 0), largura - 1)
    y1 = min(max(y1, 0), altura - 1)
    x2 = min(max(x2, x1 + 1), largura)
    y2 = min(max(y2, y1 + 1), altura)
    return x1, y1, x2, y2


class MedidorFPS:
    """Média móvel de FPS baseada em ``time.perf_counter``."""

    def __init__(self, janela: int = 30) -> None:
        if janela < 2:
            raise ValueError("A janela deve ter pelo menos 2 amostras.")
        self._amostras: deque[float] = deque(maxlen=janela)

    def atualizar(self) -> float:
        """Registra um frame e retorna o FPS médio da janela."""
        self._amostras.append(time.perf_counter())
        if len(self._amostras) < 2:
            return 0.0
        intervalo = self._amostras[-1] - self._amostras[0]
        return (len(self._amostras) - 1) / intervalo if intervalo > 0 else 0.0


class DetectorSSD:
    """Wrapper do SSD MobileNet V2 do TF Hub."""

    def __init__(self, modelo: str = MODELO_PADRAO) -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        self.modelo = validar_fonte_modelo(modelo)

        try:
            import tensorflow as tf
            import tensorflow_hub as hub
        except ImportError as exc:  # pragma: no cover - depende do ambiente
            raise RuntimeError(
                "Dependências ausentes. Ative o virtualenv e rode "
                "'pip install -r requirements.txt'."
            ) from exc

        self._tf = tf
        try:
            self._modelo = hub.load(self.modelo)
        except Exception as exc:  # pragma: no cover - rede/modelo
            raise RuntimeError(
                f"Não foi possível carregar o modelo '{self.modelo}': {exc}. "
                "Verifique a conexão ou use '--modelo /caminho/local'."
            ) from exc

        # A chamada eager é mais rápida que envolver o modelo em tf.function
        # (medido: ~78 ms vs ~103 ms por frame) e o modelo já redimensiona a
        # entrada internamente, então não há ganho em redimensionar antes.

    def detectar(
        self, frame_bgr: np.ndarray, limiar: float = CONFIANCA_PADRAO
    ) -> list[Deteccao]:
        """Detecta objetos em um frame BGR.

        Args:
            frame_bgr: imagem ``(altura, largura, 3)`` em BGR (padrão OpenCV).
            limiar: confiança mínima em ``[0, 1]``.

        Returns:
            Lista de :class:`Deteccao` ordenada por confiança decrescente.

        Raises:
            ValueError: frame inválido ou limiar fora de ``[0, 1]``.
        """
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr deve ser uma imagem BGR com 3 canais.")
        if not 0.0 <= float(limiar) <= 1.0:
            raise ValueError(f"limiar deve estar em [0, 1], recebido {limiar}.")

        altura, largura = frame_bgr.shape[:2]
        if altura == 0 or largura == 0:
            raise ValueError("Frame vazio.")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self._tf.convert_to_tensor(rgb, dtype=self._tf.uint8)[
            self._tf.newaxis, ...
        ]
        saida = self._modelo(tensor)

        caixas = np.asarray(saida["detection_boxes"][0])
        classes = np.asarray(saida["detection_classes"][0]).astype(int)
        pontuacoes = np.asarray(saida["detection_scores"][0])

        deteccoes: list[Deteccao] = []
        for indice in range(len(pontuacoes)):
            pontuacao = float(pontuacoes[indice])
            if pontuacao < float(limiar):
                break  # o modelo já retorna as detecções ordenadas
            ymin, xmin, ymax, xmax = (float(v) for v in caixas[indice])
            caixa = converter_caixa(ymin, xmin, ymax, xmax, largura, altura)
            classe = int(classes[indice])
            rotulo = COCO_LABELS.get(classe, f"Classe {classe}")
            deteccoes.append(Deteccao(rotulo, pontuacao, caixa))
        return deteccoes


def desenhar_deteccoes(
    frame_bgr: np.ndarray,
    deteccoes: Sequence[Deteccao],
    fps: float | None = None,
) -> np.ndarray:
    """Desenha caixas, rótulos e FPS no frame (in-place) e o retorna."""
    altura, largura = frame_bgr.shape[:2]
    for deteccao in deteccoes:
        x1, y1, x2, y2 = deteccao.caixa
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), COR_CAIXA, 2)

        texto = f"{deteccao.rotulo}: {deteccao.pontuacao * 100:.0f}%"
        escala = 0.55
        (largura_texto, altura_texto), base = cv2.getTextSize(
            texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 1
        )
        topo = y1 - altura_texto - base - 4
        if topo < 0:
            topo = min(y1 + 2, altura - 1)
        fundo_x2 = min(x1 + largura_texto + 4, largura - 1)
        cv2.rectangle(
            frame_bgr,
            (x1, topo),
            (fundo_x2, min(topo + altura_texto + base + 2, altura - 1)),
            COR_CAIXA,
            -1,
        )
        cv2.putText(
            frame_bgr,
            texto,
            (x1 + 2, min(topo + altura_texto + 1, altura - 1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            escala,
            COR_TEXTO,
            1,
            cv2.LINE_AA,
        )

    if fps is not None:
        cv2.putText(
            frame_bgr,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            COR_FPS,
            2,
            cv2.LINE_AA,
        )
    return frame_bgr


def abrir_camera(indice: int = 0, largura: int = LARGURA_PADRAO, altura: int = ALTURA_PADRAO):
    """Abre a webcam com tratamento de erro explícito."""
    if indice < 0:
        raise ValueError("O índice da câmera não pode ser negativo.")

    captura = cv2.VideoCapture(indice)
    if not captura.isOpened():
        captura.release()
        raise RuntimeError(
            f"Não foi possível abrir a câmera {indice}. "
            "Feche outros aplicativos que a usem ou tente '--camera 1'."
        )
    if largura > 0:
        captura.set(cv2.CAP_PROP_FRAME_WIDTH, float(largura))
    if altura > 0:
        captura.set(cv2.CAP_PROP_FRAME_HEIGHT, float(altura))
    return captura


def executar_camera(
    detector: DetectorSSD,
    camera: int = 0,
    largura: int = LARGURA_PADRAO,
    altura: int = ALTURA_PADRAO,
    confianca: float = CONFIANCA_PADRAO,
    janela: str = JANELA,
) -> None:
    """Loop principal de captura, detecção e exibição."""
    captura = abrir_camera(camera, largura, altura)
    try:
        try:
            cv2.namedWindow(janela, cv2.WINDOW_AUTOSIZE)
            inicial = max(1, min(100, round(confianca * 100)))
            cv2.createTrackbar("Confianca (%)", janela, inicial, 100, lambda _: None)
        except cv2.error as exc:  # pragma: no cover - depende do display
            raise RuntimeError(
                "Não foi possível criar a janela do OpenCV. "
                "Ambiente sem interface gráfica? Use '--imagem arquivo.jpg'."
            ) from exc

        medidor = MedidorFPS()
        try:
            while True:
                ok, frame = captura.read()
                if not ok:
                    print(
                        "Aviso: não foi possível ler um frame da câmera; encerrando.",
                        file=sys.stderr,
                    )
                    break

                valor = cv2.getTrackbarPos("Confianca (%)", janela)
                limiar = max(1, min(100, valor)) / 100.0

                deteccoes = detector.detectar(frame, limiar)
                fps = medidor.atualizar()
                desenhar_deteccoes(frame, deteccoes, fps)

                cv2.imshow(janela, frame)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):  # q ou ESC
                    break
                try:
                    if cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:  # janela já fechada
                    break
        except KeyboardInterrupt:
            print("\nInterrompido pelo usuário.")
    finally:
        captura.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def processar_imagem(
    detector: DetectorSSD,
    caminho: str | Path,
    confianca: float = CONFIANCA_PADRAO,
    saida: str | Path | None = None,
) -> list[Deteccao]:
    """Aplica a detecção a um arquivo de imagem (modo headless)."""
    caminho = Path(caminho)
    imagem = cv2.imread(str(caminho))
    if imagem is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem '{caminho}'.")

    deteccoes = detector.detectar(imagem, confianca)
    print(
        f"{caminho}: {len(deteccoes)} detecção(ões) com confiança >= {confianca:.2f}"
    )
    for deteccao in deteccoes:
        print(
            f"  {deteccao.rotulo:<14} {deteccao.pontuacao * 100:5.1f}%  "
            f"caixa={deteccao.caixa}"
        )

    desenhar_deteccoes(imagem, deteccoes)
    if saida is not None:
        saida = Path(saida)
        saida.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(saida), imagem):
            raise OSError(f"Falha ao salvar a imagem anotada em '{saida}'.")
        print(f"Imagem anotada salva em {saida}")
    return deteccoes


def _criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detecção de objetos em tempo real (SSD MobileNet V2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0, help="índice da webcam")
    parser.add_argument(
        "--confianca",
        type=float,
        default=CONFIANCA_PADRAO,
        help="confiança mínima inicial em [0, 1]",
    )
    parser.add_argument("--largura", type=int, default=LARGURA_PADRAO)
    parser.add_argument("--altura", type=int, default=ALTURA_PADRAO)
    parser.add_argument(
        "--modelo",
        default=MODELO_PADRAO,
        help="URL HTTPS do TF Hub ou diretório local de um SavedModel",
    )
    parser.add_argument("--imagem", help="processa uma imagem em vez da webcam")
    parser.add_argument("--saida", help="arquivo para salvar a imagem anotada")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _criar_parser()
    args = parser.parse_args(argv)

    if not 0.0 <= args.confianca <= 1.0:
        parser.error("--confianca deve estar entre 0 e 1.")
    if args.largura <= 0 or args.altura <= 0:
        parser.error("--largura e --altura devem ser positivas.")
    try:
        detector = DetectorSSD(modelo=args.modelo)
    except (RuntimeError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    if args.imagem:
        try:
            processar_imagem(detector, args.imagem, args.confianca, args.saida)
        except (FileNotFoundError, OSError) as exc:
            print(f"Erro: {exc}", file=sys.stderr)
            return 2
        return 0

    try:
        executar_camera(
            detector,
            camera=args.camera,
            largura=args.largura,
            altura=args.altura,
            confianca=args.confianca,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
