#<!--  --> Reconhecimento de Imagens com Álgebra Linear

Projeto da disciplina **Reconhecimento de Imagens Usando Álgebra Linear** (3º semestre)
com duas aplicações de visão computacional em Python:

| Questão | Tema | Tecnologia |
| --- | --- | --- |
| **Q1** | Detecção de objetos em webcam | SSD MobileNet V2 (COCO, TensorFlow Hub) |
| **Q2** | Reconhecimento facial em webcam | MTCNN (detecção) + FaceNet (embeddings de 512 D) |

A Q2 usa a ideia central da álgebra linear: cada rosto vira um vetor de 512
dimensões; pessoas são representadas por **centroides** (média normalizada) e a
decisão é feita por **similaridade de cosseno** (produto interno de vetores com
norma 1), com rejeição de desconhecidos por limiar e de casos ambíguos por margem.

---

## Estrutura do projeto

```
.
├── q1_object_detection/
│   ├── detector_webcam.py      # detecção em tempo real + modo imagem
│   ├── avaliacao_metricas.py   # IoU, precisão, recall, AP (contínuo e 11 pontos)
│   └── __init__.py
├── q2_face_recognition/
│   ├── comum.py                # embeddings, base .npz segura, cosseno, rastreamento
│   ├── gerar_embeddings.py     # cadastro: dataset/treino/<pessoa>/*.jpg
│   ├── reconhecimento_webcam.py# reconhecimento em tempo real + modo imagem
│   ├── avaliacao_facial.py     # acurácia, matriz de confusão, JSON
│   └── dataset/
│       ├── treino/<pessoa>/    # fotos de cadastro (não versionadas)
│       └── teste/<pessoa>/     # fotos de avaliação (não versionadas)
├── tests/                      # testes automatizados (unittest)
├── docs/ANALISE_TECNICA.md     # análise de correção, melhorias e segurança
├── requirements.txt            # dependências diretas (pinadas)
└── requirements.lock.txt       # ambiente completo testado (pip freeze)
```

## Instalação

Requer **Python 3.12** e webcam (para os modos em tempo real).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.lock.txt   # conjunto exato testado
# alternativa: pip install -r requirements.txt   (dependências diretas)
```

> **Atenção ao shell:** em `pip install pacote>=versao` sem aspas, o `>` é
> interpretado como redirecionamento e cria arquivos como `=0.1.1` no projeto.
> Use sempre aspas: `pip install "pacote>=versao"`. O `.gitignore` já bloqueia
> esses artefatos.

Na primeira execução da Q1 o modelo (algumas dezenas de MB) é baixado do TensorFlow Hub; na Q2
os pesos do FaceNet (~100 MB) são baixados uma única vez e verificados por
SHA-256. Depois disso tudo funciona offline.

## Q1 — Detecção de objetos

```bash
# webcam (q/ESC encerram; trackbar ajusta a confiança)
python -m q1_object_detection.detector_webcam

# outra câmera e limiar inicial
python -m q1_object_detection.detector_webcam --camera 1 --confianca 0.6

# modo headless (sem janela), útil para testar sem webcam
python -m q1_object_detection.detector_webcam \
    --imagem "Q1 - Deteccao de Objetos (SSD MobileNet V2)_screenshot_06.12.2026.png" \
    --saida resultado.jpg

# demonstração das métricas
python -m q1_object_detection.avaliacao_metricas
```

O modelo detecta as classes COCO (pessoa, cadeira, celular, garrafa, etc.) e
mostra rótulo em português, confiança e FPS. No CPU deste ambiente a inferência
fica em ~13 FPS a 640×480 (≈78 ms/frame); o modelo redimensiona a entrada
internamente.

### Métricas (`avaliacao_metricas.py`)

- **IoU** entre caixas `[x1, y1, x2, y2]`, com validação de entrada.
- Casamento guloso por confiança (cada GT é usado no máximo uma vez;
  duplicatas contam como falso positivo).
- **AP contínuo** (envelope de precisão, estilo VOC2010+/COCO) e **AP@11
  pontos** (VOC2007).
- Precisão/recall/F1 **no limiar informado** (não no último item da curva),
  melhor F1 e o limiar correspondente.
- Casos-limite tratados: sem GT, sem previsões, caixas invertidas etc.

## Q2 — Reconhecimento facial

### 1. Monte o dataset

Uma subpasta por pessoa, com 3 a 10 fotos nítidas e frontais:

```
q2_face_recognition/dataset/treino/Ana/ana1.jpg
q2_face_recognition/dataset/treino/Ana/ana2.jpg
q2_face_recognition/dataset/treino/Bruno/bruno1.jpg
```

Use apenas imagens de pessoas que **consentiram** com o cadastro (dado
biométrico é dado pessoal sensível — LGPD, art. 5º, II).

### 2. Gere a base de embeddings

```bash
python -m q2_face_recognition.gerar_embeddings
# opções úteis: --aumento-flip, --min-imagens 3, --saida outra_base.npz
```

A base `embeddings.npz` guarda todas as amostras + centroides, com metadados e
SHA-256 em `embeddings.meta.json`. O carregamento usa `allow_pickle=False` e
confere o hash — arquivos adulterados são rejeitados.

### 3. Reconheça

```bash
python -m q2_face_recognition.reconhecimento_webcam
python -m q2_face_recognition.reconhecimento_webcam --imagem foto.jpg --saida anotada.jpg
python -m q2_face_recognition.reconhecimento_webcam --limiar 0.65 --margem 0.08
```

- Similaridade de cosseno contra os centroides.
- Abaixo de `--limiar` → **Desconhecido**; diferença pequena para o 2º lugar
  (`--margem`) → **Indefinido**.
- O rastreamento entre frames (IoU) suaviza o rótulo e evita tremulação.
- A inferência roda em thread separada (a menos de `--sincrono`), então o vídeo
  continua fluido enquanto MTCNN + FaceNet processam o frame mais recente.

### 4. Avalie

```bash
python -m q2_face_recognition.avaliacao_facial
```

Gera relatório de precisão/recall/F1 por pessoa, acurácia, matriz de confusão
(`resultados/matriz_confusao.png`) e JSON com detalhes. Pessoas do teste que não
estão cadastradas são avisadas e ignoradas.

## Testes automatizados

```bash
python -m unittest discover -s tests -v
```

87 testes cobrindo IoU/AP, conversão de caixas, normalização, cosseno,
persistência segura, rejeição de pickle, hash, rastreamento e processamento
assíncrono — sem exigir webcam, TensorFlow ou internet.

## Segurança e privacidade

Resumo (detalhes e severidades em [`docs/ANALISE_TECNICA.md`](docs/ANALISE_TECNICA.md)):

- **Download de modelos**: apenas HTTPS; a URL fixa aponta para uma versão
  específica do TF Hub e `--modelo` aceita um diretório local auditado. Baixar
  um SavedModel remoto executa código de terceiros — trate a origem como
  confiável.
- **Dependências**: versões pinadas + lock; `pip-audit` e `bandit` executados
  (ver relatório). Há um risco residual conhecido em `setuptools<81`, exigido
  pelo TF Hub 0.16.1 (ver análise).
- **Arquivos de embeddings**: `np.load(..., allow_pickle=False)` + verificação
  SHA-256; escrita atômica.
- **Privacidade**: processamento 100% local; nenhuma imagem é enviada para a
  rede. Não versione fotos de rostos nem screenshots com pessoas
  identificáveis — o `.gitignore` já ignora imagens novas, mas os 5 screenshots
  antigos continuam no histórico Git (veja o relatório).
- **Recursos**: câmera e threads são liberadas em `finally`, mesmo com Ctrl+C.

## Solução de problemas

| Sintoma | Solução |
| --- | --- |
| `Não foi possível abrir a câmera 0` | Feche apps que usam a webcam ou use `--camera 1`. |
| Janela não abre (servidor/SSH) | Use `--imagem arquivo.jpg` (modo headless). |
| `home` somente leitura (sandbox) | `--cache-facenet ./cache` e `TFHUB_CACHE_DIR=./cache`. |
| Erro ao baixar modelo | Verifique a internet ou use `--modelo /caminho/do/saved_model`. |
| `pkg_resources` deprecado | Mantenha `setuptools<81` (dependência do TF Hub 0.16.1). |
| Nenhum rosto detectado no cadastro | Use fotos frontais, nítidas, com bom contraste e sem oclusão. |

## Referências

- COCO label map (TensorFlow Object Detection API).
- [SSD MobileNet V2 no TF Hub](https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2).
- Average Precision — protocolos VOC/COCO.
- MTCNN (Zhang et al., 2016) e FaceNet (Schroff et al., 2015).
- Lei Geral de Proteção de Dados (Lei 13.709/2018), arts. 5º, 7º e 11.
