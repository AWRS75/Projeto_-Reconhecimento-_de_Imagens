"""Reconhecimento facial em tempo real com MTCNN + FaceNet (Q2).

O MTCNN localiza os rostos e o FaceNet gera embeddings de 512 dimensões,
comparadas por similaridade de cosseno com os centroides salvos por
``gerar_embeddings.py``. Rótulos são suavizados entre frames para evitar
tremulação e a inferência roda em uma thread separada (a webcam continua
fluida enquanto os rostos são processados).

Uso::

    python -m q2_face_recognition.reconhecimento_webcam
    python -m q2_face_recognition.reconhecimento_webcam --limiar 0.65 --sincrono
    python -m q2_face_recognition.reconhecimento_webcam --imagem foto.jpg --saida anotada.jpg

Teclas: ``q`` ou ``ESC`` encerram.

Privacidade: tudo roda localmente; nenhuma imagem sai do computador.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

try:
    from .comum import (
        ARQ_EMBEDDINGS,
        CONFIANCA_ROSTO_PADRAO,
        DESCONHECIDO,
        INDEFINIDO,
        LIMIAR_SIMILARIDADE_PADRAO,
        MARGEM_AMBIGUIDADE_PADRAO,
        BaseFaces,
        ExtratorFaces,
        ProcessadorAssincrono,
        RastreadorRotulos,
        carregar_base,
        prever,
        recortar_rosto,
    )
except ImportError:  # execução direta
    from comum import (  # type: ignore[no-redef]
        ARQ_EMBEDDINGS,
        CONFIANCA_ROSTO_PADRAO,
        DESCONHECIDO,
        INDEFINIDO,
        LIMIAR_SIMILARIDADE_PADRAO,
        MARGEM_AMBIGUIDADE_PADRAO,
        BaseFaces,
        ExtratorFaces,
        ProcessadorAssincrono,
        RastreadorRotulos,
        carregar_base,
        prever,
        recortar_rosto,
    )

JANELA = "Q2 - Reconhecimento Facial (MTCNN + FaceNet)"
LARGURA_PADRAO = 640
ALTURA_PADRAO = 480
TAMANHO_MINIMO_ROSTO = 40

COR_CONHECIDO = (0, 200, 0)
COR_DESCONHECIDO = (0, 0, 255)
COR_INDEFINIDO = (0, 165, 255)
COR_TEXTO = (0, 0, 0)
COR_INFO = (0, 255, 255)


@dataclass(frozen=True)
class RostoReconhecido:
    """Resultado por rosto: caixa ``(x, y, w, h)`` e rótulo suavizado."""

    caixa: tuple[int, int, int, int]
    nome: str
    similaridade: float
    segunda_similaridade: float | None = None

    @property
    def cor(self) -> tuple[int, int, int]:
        if self.nome == INDEFINIDO:
            return COR_INDEFINIDO
        if self.nome == DESCONHECIDO:
            return COR_DESCONHECIDO
        return COR_CONHECIDO


class ReconhecedorFacial:
    """Pipeline MTCNN -> FaceNet -> similaridade de cosseno -> suavização."""

    def __init__(
        self,
        base: BaseFaces,
        extrator: ExtratorFaces | None = None,
        limiar: float = LIMIAR_SIMILARIDADE_PADRAO,
        margem: float = MARGEM_AMBIGUIDADE_PADRAO,
        confianca_rosto: float = CONFIANCA_ROSTO_PADRAO,
        rastrear: bool = True,
        tamanho_minimo: int = TAMANHO_MINIMO_ROSTO,
    ) -> None:
        if not 0.0 <= float(limiar) <= 1.0:
            raise ValueError("limiar deve estar em [0, 1].")
        if not 0.0 <= float(margem) <= 1.0:
            raise ValueError("margem deve estar em [0, 1].")
        if tamanho_minimo < 1:
            raise ValueError("tamanho_minimo deve ser >= 1.")

        self.base = base
        self.limiar = float(limiar)
        self.margem = float(margem)
        self.tamanho_minimo = int(tamanho_minimo)
        self.extrator = extrator or ExtratorFaces(confianca_minima=confianca_rosto)
        self.rastreador = RastreadorRotulos() if rastrear else None

    def reconhecer(self, frame_bgr: np.ndarray) -> list[RostoReconhecido]:
        """Detecta, extrai embeddings e reconhece todos os rostos do frame."""
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr deve ser uma imagem BGR com 3 canais.")

        imagem_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resultados: list[RostoReconhecido] = []

        for deteccao in self.extrator.rostos_confiaveis(imagem_rgb):
            caixa = tuple(
                round(float(valor)) for valor in deteccao["box"]
            )
            if caixa[2] < self.tamanho_minimo or caixa[3] < self.tamanho_minimo:
                continue
            try:
                recorte = recortar_rosto(imagem_rgb, caixa)
                previsao = prever(
                    self.extrator.embedding(recorte),
                    self.base,
                    self.limiar,
                    self.margem,
                )
            except ValueError:
                # Recorte inválido: ignora só este rosto, mantém o frame.
                continue

            resultados.append(
                RostoReconhecido(
                    caixa=caixa,
                    nome=previsao.nome,
                    similaridade=previsao.similaridade,
                    segunda_similaridade=previsao.segunda_similaridade,
                )
            )

        if self.rastreador is not None and resultados:
            suavizados = self.rastreador.atualizar(
                [(rosto.caixa, rosto.nome) for rosto in resultados]
            )
            resultados = [
                replace(rosto, nome=novo_nome)
                for rosto, (_, novo_nome) in zip(resultados, suavizados)
            ]

        return resultados


class MedidorFPS:
    """Média móvel de FPS baseada em ``time.perf_counter``."""

    def __init__(self, janela: int = 30) -> None:
        self._amostras: deque[float] = deque(maxlen=max(2, janela))

    def atualizar(self) -> float:
        self._amostras.append(time.perf_counter())
        if len(self._amostras) < 2:
            return 0.0
        intervalo = self._amostras[-1] - self._amostras[0]
        return (len(self._amostras) - 1) / intervalo if intervalo > 0 else 0.0


def abrir_camera(indice: int = 0, largura: int = LARGURA_PADRAO, altura: int = ALTURA_PADRAO):
    """Abre a webcam com erro explícito em vez de falhar silenciosamente."""
    if indice < 0:
        raise ValueError("O índice da câmera não pode ser negativo.")
    captura = cv2.VideoCapture(indice)
    if not captura.isOpened():
        captura.release()
        raise RuntimeError(
            f"Não foi possível abrir a câmera {indice}. Feche outros "
            "aplicativos que a usem ou tente '--camera 1'."
        )
    if largura > 0:
        captura.set(cv2.CAP_PROP_FRAME_WIDTH, float(largura))
    if altura > 0:
        captura.set(cv2.CAP_PROP_FRAME_HEIGHT, float(altura))
    return captura


def desenhar_resultados(
    frame_bgr: np.ndarray,
    resultados: Sequence[RostoReconhecido],
    fps: float | None,
    info: str = "",
) -> np.ndarray:
    """Desenha caixas, nomes, similaridade e FPS (in-place).

    ``fps=None`` (modo imagem) omite o indicador de FPS, que não faz sentido
    fora do vídeo.
    """
    altura, largura = frame_bgr.shape[:2]

    for rosto in resultados:
        x, y, w, h = rosto.caixa
        x1 = max(0, min(x, largura - 1))
        y1 = max(0, min(y, altura - 1))
        x2 = max(x1 + 1, min(x + w, largura - 1))
        y2 = max(y1 + 1, min(y + h, altura - 1))
        cor = rosto.cor
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), cor, 2)

        texto = f"{rosto.nome} {rosto.similaridade:.2f}"
        escala = 0.6
        (largura_texto, altura_texto), base = cv2.getTextSize(
            texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 1
        )
        topo = y1 - altura_texto - base - 4
        if topo < 0:
            topo = min(y1 + 2, altura - 1)
        cv2.rectangle(
            frame_bgr,
            (x1, topo),
            (min(x1 + largura_texto + 4, largura - 1), min(topo + altura_texto + base + 2, altura - 1)),
            cor,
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
            COR_INFO,
            2,
            cv2.LINE_AA,
        )
    if info:
        cv2.putText(
            frame_bgr,
            info,
            (10, 58 if fps is not None else 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            COR_INFO,
            1,
            cv2.LINE_AA,
        )
    return frame_bgr


def executar_camera(
    reconhecedor: ReconhecedorFacial,
    camera: int = 0,
    largura: int = LARGURA_PADRAO,
    altura: int = ALTURA_PADRAO,
    assincrono: bool = True,
    janela: str = JANELA,
) -> None:
    """Loop de captura e exibição; a inferência pode rodar em segundo plano."""
    captura = abrir_camera(camera, largura, altura)
    processador = (
        ProcessadorAssincrono(reconhecedor.reconhecer) if assincrono else None
    )
    medidor = MedidorFPS()
    erro_inferencia: BaseException | None = None

    try:
        try:
            cv2.namedWindow(janela, cv2.WINDOW_AUTOSIZE)
        except cv2.error as exc:  # pragma: no cover - depende do display
            raise RuntimeError(
                "Não foi possível criar a janela do OpenCV. Ambiente sem "
                "interface gráfica? Use '--imagem arquivo.jpg'."
            ) from exc

        info = (
            f"{len(reconhecedor.base.nomes)} cadastrado(s) | limiar "
            f"{reconhecedor.limiar:.2f}"
        )
        try:
            while True:
                ok, frame = captura.read()
                if not ok:
                    print(
                        "Aviso: não foi possível ler um frame da câmera; encerrando.",
                        file=sys.stderr,
                    )
                    break

                if processador is not None:
                    processador.enviar(frame)
                    if processador.ultimo_erro is not None:
                        erro_inferencia = processador.ultimo_erro
                        break
                    resultados = processador.resultado() or []
                else:
                    resultados = reconhecedor.reconhecer(frame)

                fps = medidor.atualizar()
                desenhar_resultados(frame, resultados, fps, info)
                cv2.imshow(janela, frame)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    break
                try:
                    if cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:  # janela já fechada
                    break
        except KeyboardInterrupt:
            print("\nInterrompido pelo usuário.")
    finally:
        if processador is not None:
            processador.fechar()
        captura.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    if erro_inferencia is not None:
        raise RuntimeError(f"Falha na inferência facial: {erro_inferencia}")


def processar_imagem(
    reconhecedor: ReconhecedorFacial,
    caminho: str | Path,
    saida: str | Path | None = None,
) -> list[RostoReconhecido]:
    """Reconhece rostos em um arquivo (modo headless) e opcionalmente salva."""
    caminho = Path(caminho)
    imagem = cv2.imread(str(caminho))
    if imagem is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem '{caminho}'.")

    resultados = reconhecedor.reconhecer(imagem)
    print(f"{caminho}: {len(resultados)} rosto(s) reconhecido(s)")
    for rosto in resultados:
        print(
            f"  {rosto.nome:<16} similaridade={rosto.similaridade:.3f} "
            f"caixa={rosto.caixa}"
        )

    desenhar_resultados(imagem, resultados, None, "modo imagem")
    if saida is not None:
        saida = Path(saida)
        saida.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(saida), imagem):
            raise OSError(f"Falha ao salvar a imagem anotada em '{saida}'.")
        print(f"Imagem anotada salva em {saida}")
    return resultados


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reconhecimento facial em tempo real (MTCNN + FaceNet).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0, help="índice da webcam")
    parser.add_argument("--largura", type=int, default=LARGURA_PADRAO)
    parser.add_argument("--altura", type=int, default=ALTURA_PADRAO)
    parser.add_argument(
        "--limiar",
        type=float,
        default=LIMIAR_SIMILARIDADE_PADRAO,
        help="similaridade mínima de cosseno para aceitar uma pessoa",
    )
    parser.add_argument(
        "--margem",
        type=float,
        default=MARGEM_AMBIGUIDADE_PADRAO,
        help="diferença mínima para o 2º colocado (evita ambiguidade)",
    )
    parser.add_argument(
        "--confianca-rosto",
        type=float,
        default=CONFIANCA_ROSTO_PADRAO,
        help="confiança mínima do MTCNN",
    )
    parser.add_argument("--embeddings", default=str(ARQ_EMBEDDINGS), help="base .npz")
    parser.add_argument("--cache-facenet", default=None, help="cache dos pesos do FaceNet")
    parser.add_argument(
        "--sem-rastreamento",
        action="store_true",
        help="desativa a suavização de rótulos entre frames",
    )
    parser.add_argument(
        "--sincrono",
        action="store_true",
        help="processa cada frame na thread principal (mais lento, mais simples)",
    )
    parser.add_argument("--imagem", help="processa uma imagem em vez da webcam")
    parser.add_argument("--saida", help="arquivo para salvar a imagem anotada")
    args = parser.parse_args(argv)

    if not 0.0 <= args.limiar <= 1.0:
        parser.error("--limiar deve estar entre 0 e 1.")
    if not 0.0 <= args.margem <= 1.0:
        parser.error("--margem deve estar entre 0 e 1.")
    if args.largura <= 0 or args.altura <= 0:
        parser.error("--largura e --altura devem ser positivas.")

    try:
        base = carregar_base(args.embeddings)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2

    print(
        f"Base: {len(base.nomes)} pessoa(s), {base.total_amostras} amostra(s), "
        f"dimensão {base.dimensao}"
    )
    print(f"Limiar: {args.limiar:.2f} | margem: {args.margem:.2f}")

    try:
        extrator = ExtratorFaces(
            cache_facenet=args.cache_facenet,
            confianca_minima=args.confianca_rosto,
        )
        reconhecedor = ReconhecedorFacial(
            base=base,
            extrator=extrator,
            limiar=args.limiar,
            margem=args.margem,
            confianca_rosto=args.confianca_rosto,
            rastrear=not args.sem_rastreamento,
        )
    except (RuntimeError, OSError) as exc:
        print(f"Erro ao carregar os modelos: {exc}", file=sys.stderr)
        return 1

    if args.imagem:
        try:
            processar_imagem(reconhecedor, args.imagem, args.saida)
        except (FileNotFoundError, OSError) as exc:
            print(f"Erro: {exc}", file=sys.stderr)
            return 2
        return 0

    try:
        executar_camera(
            reconhecedor,
            camera=args.camera,
            largura=args.largura,
            altura=args.altura,
            assincrono=not args.sincrono,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
