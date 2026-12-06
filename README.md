# Reconhecimento de Imagens

Este projeto implementa duas demonstrações executáveis: detecção de objetos com
SSD MobileNet V2 pré-treinado e identificação facial com MobileNetV2 treinado
por transfer learning. As janelas de webcam são encerradas com `q`; use `+` e
`-` para ajustar o limiar de confiança durante a execução.

## Instalação

Use Python 3.10–3.12, instale os pacotes e execute os comandos a partir da raiz:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

O modelo SSD MobileNet V2 do TensorFlow Hub e os pesos ImageNet do MobileNetV2
são baixados na primeira execução. A webcam precisa estar acessível ao OpenCV.

## Questão 1 — detecção de objetos

Execute a detecção em tempo real (o modelo COCO reconhece múltiplas classes):

```bash
python -m vision_project.cli detect --camera 0 --confidence 0.5
```

Cada bounding box mostra o rótulo e o score. O FPS aproximado e o limiar atual
também são mostrados. `--confidence` aceita valores de 0 a 1.

Para avaliação em um dataset COCO, forneça seu arquivo de anotações JSON e o
diretório contendo as imagens referidas no JSON:

```bash
python -m vision_project.cli evaluate-detection \
  --annotations /dados/annotations.json --images /dados/images \
  --confidence 0.5
```

O resultado JSON inclui precisão e recall por classe no IoU 0.5. Anotações
devem usar `images`, `annotations` e caixas COCO `[x, y, largura, altura]`.
Não é necessário converter para TFRecord porque este projeto usa um modelo
pré-treinado, em vez de treinamento customizado.

## Questão 2 — reconhecimento facial

Organize imagens com uma pasta por identidade; use pelo menos duas imagens de
rosto detectável por pessoa:

```text
dataset/
  Alice/
    001.jpg
    002.jpg
  Bruno/
    001.jpg
    002.jpg
```

Treine o classificador e gere métricas no conjunto de teste por identidade:

```bash
python -m vision_project.cli train-faces \
  --dataset /dados/dataset --model models/faces.keras --epochs 10
```

O pipeline detecta rostos com Haar Cascade, alinha os olhos quando ambos são
detectados, redimensiona para 160×160 e normaliza os pixels. O treinamento usa
80% das imagens por pessoa; as restantes compõem o teste. A saída contém
acurácia, matriz de confusão e curva ROC one-vs-rest com EER por identidade. O
modelo e o arquivo `models/faces.labels.json` guardam as identidades na ordem
das saídas do classificador.

Para identificação em tempo real, use o modelo treinado:

```bash
python -m vision_project.cli recognize --model models/faces.keras \
  --camera 0 --confidence 0.5
```

Rostos com score abaixo do limiar são exibidos como `Unknown`.

## Testes

Os testes das métricas, sem câmera nem download dos modelos, podem ser
executados com:

```bash
python -m unittest discover -s tests -v
```
