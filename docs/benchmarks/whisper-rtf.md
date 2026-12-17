# Benchmark Empírico de RTF — `faster-whisper` (GPU e CPU)

Medição real do **Real-Time Factor (`RTF = tempo_de_inferencia / duracao_do_audio`)** do motor local `src/transcription` (`transcription`) com `faster-whisper==1.2.1` e Silero VAD (`vad_filter=True`, `language="pt"`, `beam_size=5`).

## Ambiente e Hardware

- **GPU:** NVIDIA GeForce RTX 3060 (12 GiB VRAM, driver `620.73.04`, CUDA + cuBLAS/cuDNN via `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`)
- **CPU:** Intel(R) Core(TM) i7-9700K @ 3.60 GHz (8 CPUs)
- **Sistema:** Linux `7.0.0-44-generic` (`x86_64`), Python `3.12.3`
- **Áudio de teste:** fala natural em português brasileiro (PT-BR), `22.56 s`, mono, `16 kHz`, PCM `s16le` (gerado fora do repositório em `/tmp/opencode/pt_br_sample.wav`)
- **Parâmetros:** `language="pt"`, `vad_filter=True`, `beam_size=5`, `runs=3` (1 passagem *cold* + 2 passagens *warm*), modelos já presentes em cache local do Hugging Face para isolar tempo de carregamento em disco/memória de download de rede.

## Resultados Medidos (RTF)

| Dispositivo | Modelo | `compute_type` | Carga em cache (s) | Inferência *cold* (s) | RTF *cold* | Média *warm* (s) | **RTF *warm*** | Velocidade vs. tempo real |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU (RTX 3060) | `large-v3` | `float16` | 4.562 | 1.892 | 0.0839 | 1.659 | **0.0735** | ~13.6x |
| CPU (i7-9700K) | `small` | `int8` | 1.105 | 2.705 | 0.1199 | 2.702 | **0.1198** | ~8.3x |
| CPU (i7-9700K) | `medium` | `int8` | 2.553 | 7.107 | 0.3150 | 7.063 | **0.3131** | ~3.2x |

### Observações Empíricas

- **GPU (`large-v3` / `float16`):** atingiu **RTF 0.0735** (média *warm*), bem abaixo de `1.0`, com sobra ampla para janelas de 2–5 s em tempo real e transcrição precisa em PT-BR (incluindo termos técnicos como `PipeWire`).
- **Fallback CPU (`small` / `int8`):** padrão de fallback em CPU atingiu **RTF 0.1198** (~8.3x mais rápido que tempo real) com apenas `1.10 s` de carga em cache, garantindo operação fluida em máquinas sem GPU.
- **CPU (`medium` / `int8`):** atingiu **RTF 0.3131** (~3.2x mais rápido que tempo real), viável quando se busca melhor precisão em CPU sem ultrapassar o orçamento de tempo real.
- **Pipeline streaming (`StreamingTranscriber`):** validado de ponta a ponta sobre o mesmo áudio de `22.56 s` fatiado em chunks de `200 ms` com `SpeechWindowBuffer` (janelas de `2.0–5.0 s`, `overlap_s=0.5`), emitindo 5 segmentos contínuos em PT-BR com timestamps `[mm:ss]` corretos e sem duplicação na fronteira de overlap.

## Como Reproduzir

```bash
# GPU (RTX 3060 / CUDA): large-v3 em float16
uv run python -m transcription.benchmark /caminho/para/audio_ptbr.wav \
  --device cuda --model large-v3 --compute-type float16 --language pt --runs 3

# CPU fallback padrão: small em int8
uv run python -m transcription.benchmark /caminho/para/audio_ptbr.wav \
  --device cpu --model small --compute-type int8 --language pt --runs 3

# CPU alternativa de maior precisão: medium em int8
uv run python -m transcription.benchmark /caminho/para/audio_ptbr.wav \
  --device cpu --model medium --compute-type int8 --language pt --runs 3
```
