# AI VIEW LIVE

Overlay "AI view" per video in auto: rilevamento e tracking di veicoli, pedoni, semafori e cartelli, **sfocatura automatica di targhe e volti**, **velocità stimata dal video** e un HUD stilizzato.
Funziona **in tempo reale** (anche con l'iPhone come telecamera) e su **clip già registrate**: in uscita un MP4 con l'audio originale.

Tutto gira in locale in Python: YOLO (Ultralytics) + ByteTrack per gli oggetti, [open-image-models](https://github.com/ankandrew/open-image-models) per le targhe, OpenCV per il flusso ottico e il disegno, ffmpeg per il video.

> Non legge le targhe e non riconosce le persone: rileva solo oggetti generici e sfoca targhe e volti.
> Non usarlo mentre guidi: il computer lo gestisce un passeggero, oppure registri e elabori dopo.

## Installazione (Windows)

Servono Python 3.14 (`py`), ffmpeg nel PATH (`winget install ffmpeg`) e, per andare veloce, una GPU NVIDIA.

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

Lo script crea `.venv`, installa PyTorch con CUDA, Ultralytics, OpenCV, ONNX Runtime (DirectML) e open-image-models.
Al primo avvio vengono scaricati i pesi `yolo11s.pt` e il modello ONNX per le targhe.

## iPhone come telecamera

1. Installa un'app "iPhone come webcam" che abbia anche il client per Windows, per esempio **Camo** o **DroidCam** (app sull'iPhone + programma sul PC).
2. Collega l'iPhone via USB (meno ritardo) o Wi‑Fi e avvia il client sul PC.
3. Trova l'indice della telecamera:
   ```powershell
   .\.venv\Scripts\python.exe aiview.py cameras
   ```
4. Usa l'obiettivo **1x** (lo 0,5x distorce troppo per la stima della velocità).

In alternativa, qualsiasi app che trasmetta un flusso RTSP/HTTP va bene: `--source rtsp://...`.

## Uso

```powershell
# Live (q esci, r avvia/ferma registrazione, h mostra/nascondi HUD, s screenshot)
.\.venv\Scripts\python.exe aiview.py live --source 1

# Clip registrata -> clip_aiview.mp4 accanto all'originale
.\.venv\Scripts\python.exe aiview.py process C:\Video\clip.mp4

# Cartella intera, con anteprima
.\.venv\Scripts\python.exe aiview.py process C:\Video\auto -o C:\Video\out --preview
```

Per le clip dall'iPhone registra in **SDR**: Impostazioni › Fotocamera › Registra video › HDR disattivato, e Formati › "Più compatibile". Con le clip HDR/Dolby Vision i colori escono slavati.

Le registrazioni live vanno in `recordings/`, gli screenshot in `screenshots/`.

## Calibrare la velocità

La velocità è stimata guardando come scorre l'asfalto davanti all'auto, quindi l'iPhone deve essere fisso e puntato avanti.

1. Monta l'iPhone in auto, poi:
   ```powershell
   .\.venv\Scripts\python.exe aiview.py calibrate --source 1
   ```
   (oppure `--source clip.mp4`). Clic sinistro sull'orizzonte, clic destro sul bordo del cofano, INVIO. Poi inserisci l'altezza dell'iPhone da terra e il campo visivo.
2. L'area verde è la strada usata per la stima: deve coprire asfalto, non il cofano.
3. Fai un tratto a velocità costante (da passeggero) e confronta con il tachimetro. In `config.yaml` metti `speed.scale = tachimetro / valore mostrato`.

Precisione attesa dopo la taratura: circa ±10–15% su strada normale. Peggiora su asfalto liscio e uniforme, di notte, sulle buche e in curva stretta.

## Privacy

- Targhe: rilevate a ogni frame. Il blur resta agganciato al veicolo anche se per qualche frame la targa non viene vista.
- Volti: sfocata la zona testa di ogni persona rilevata.
- Se il modello delle targhe non si carica, `process` e la registrazione live **si rifiutano di salvare** il video. `--no-blur` disattiva tutto, sconsigliato se pubblichi.

## Configurazione

Tutto è in `config.yaml`: modello YOLO (`yolo11n.pt` più veloce, `yolo11m.pt` più preciso), classi, soglie, stile del blur (`blur` / `pixelate`), colori e testi dell'HUD, encoder (NVENC o x264).

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Il test della velocità genera una strada sintetica in prospettiva a velocità nota (30/50/90 km/h, e da fermo) e verifica che la stima resti entro il 5%.

## Licenze

Il codice di questo progetto è MIT (vedi `LICENSE`). Le dipendenze hanno le loro licenze: Ultralytics YOLO è **AGPL-3.0** (per uso personale nessun problema; se distribuisci il programma o lo offri come servizio valgono gli obblighi AGPL), open-image-models è MIT.
