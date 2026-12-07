# AI VIEW LIVE

Overlay "AI view" per video in auto: rilevamento e tracking di 80 tipi di oggetti (veicoli, pedoni, animali, semafori, cartelli, cose in casa e per strada), **marca, modello, colore e tipo delle auto**, **ferme o in movimento**, **sfocatura automatica di targhe e volti**, **velocità** (GPS dell'iPhone o stimata dal video), meteo e un'interfaccia stilizzata.
Funziona **in tempo reale** con l'iPhone come telecamera e schermo, e su **clip già registrate**: in uscita un MP4 con l'audio originale.

Tutto gira in locale in Python: YOLO (Ultralytics) + ByteTrack per gli oggetti, [open-image-models](https://github.com/ankandrew/open-image-models) per le targhe, CLIP (open_clip) per marca, modello e colore, OpenCV per il flusso ottico, ffmpeg per il video. Facoltativo: Claude (API di Anthropic) come seconda opinione sui modelli delle auto.

> Non legge le targhe e non riconosce le persone: le targhe e i volti vengono sfocati, e le targhe nelle schede risultano sempre "MASCHERATA".
> Non usarlo mentre guidi: il computer lo gestisce un passeggero, oppure registri e elabori dopo.

## Installazione (Windows)

Servono Python 3.14 (`py`), ffmpeg nel PATH (`winget install ffmpeg`) e, per andare veloce, una GPU NVIDIA.

```powershell
powershell -ExecutionPolicy Bypass -File install.ps1
```

Lo script crea `.venv`, installa PyTorch con CUDA, Ultralytics, OpenCV, ONNX Runtime (DirectML), open-image-models, open_clip e la libreria di Anthropic (usata solo se attivi il cloud).
Al primo avvio vengono scaricati i pesi `yolo11s.pt`, il modello ONNX per le targhe e il modello CLIP (circa 570 MB).

## iPhone come telecamera e schermo (Safari)

L'iPhone riprende e mostra il video con l'interfaccia, tutto dentro Safari: niente app webcam. Il PC fa il lavoro AI e rimanda all'iPhone solo i risultati (riquadri, schede, contatori), non il video: l'iPhone mostra la sua fotocamera a piena qualità e ci disegna sopra, sincronizzando ogni fotogramma con la sua analisi.

Serve **Tailscale**, sul PC e sull'iPhone, con lo stesso account. Safari dà la fotocamera solo alle pagine `https`, e Tailscale fornisce l'indirizzo `https` con un certificato valido. Nella console di Tailscale, alla voce DNS, devono essere attivi MagicDNS e "HTTPS Certificates".

```powershell
.\.venv\Scripts\python.exe aiview.py live --source phone
```

- Sul PC si apre una finestra con un **QR code**: inquadralo con la Fotocamera dell'iPhone, oppure apri in Safari l'indirizzo stampato (es. `https://nomepc.tailxxxx.ts.net/?k=xxxxxxxx`). Tailscale deve essere acceso sull'iPhone.
- Quando Safari lo chiede, consenti la fotocamera. Se l'hai negata: Impostazioni › App › Safari › Fotocamera.
- Safari chiede anche la **posizione**: serve per la velocità GPS, la direzione e il meteo. Se la neghi, la velocità viene stimata dal video e il meteo non c'è.
- **Due layout**: in verticale 9:16 (intestazione, video quadrato, pannelli sotto) e in orizzontale 16:9 (video a tutto schermo, pannelli ai lati). Segue la rotazione del telefono; **LAYOUT** lo blocca su verticale o orizzontale.
- Cosa mostra: riquadri per ogni oggetto con nome e ID; per le auto più vicine una **scheda** con marca e modello, colore, tipo, ferma/in movimento (con velocità stimata), distanza, affidabilità dell'identificazione e targa mascherata. In alto: fotocamera, collegamento col PC, meteo, GPS e i contatori della sessione (veicoli, in movimento, fermi, targhe, identificati, persone, animali, oggetti).
- **VEICOLO HOST**: inquadra volante e cruscotto per qualche secondo e prova a riconoscere la tua auto. Su strada stima il colore del cofano.
- **ULTIME AUTO / GALLERIA**: i ritagli delle ultime 50 auto viste (già sfocati), con l'ora e cosa è stato riconosciuto. Tocca il pannello o **GALLERIA** per vederle tutte; tieni premuto su un'immagine per salvarla.
- **REC** registra **sull'iPhone** esattamente quello che vedi (video MP4, sfocature comprese); a fine registrazione tocca **SALVA VIDEO** e scegli "Salva video". Se sul PC la sfocatura delle targhe non è attiva, REC si rifiuta. **FOTO** salva un'immagine dello schermo. **HUD** lascia solo il video sfocato. **CAM** passa a un'altra fotocamera (usa la 1x; la scelta viene ricordata).
- Se un fotogramma non ha ancora la sua analisi, l'iPhone lo mostra tutto sfocato: niente di non sfocato finisce sullo schermo o nel video.
- La pagina tiene lo schermo acceso. Tocca lo schermo per far ricomparire i pulsanti. Puoi aggiungerla alla schermata Home: l'indirizzo resta uguale tra un avvio e l'altro.
- L'indirizzo esiste solo finché il programma è aperto ed è raggiungibile solo dai tuoi dispositivi Tailscale. Il server locale ascolta solo su `127.0.0.1`, quindi il firewall di Windows non c'entra.
- In auto, collega il portatile all'hotspot dell'iPhone. Il traffico viaggia diretto tra i due (circa 15–25 Mbit/s dall'iPhone al PC, pochissimo al ritorno), ma controlla con `tailscale status` che la connessione all'iPhone sia `direct` e non `relay`: in relay passerebbe dalla rete cellulare. Se va a scatti, abbassa `phone.jpeg_quality` o `phone.upload_width` in `config.yaml`.

Sul PC di sviluppo (RTX 3050 Laptop) l'analisi di un fotogramma richiede circa 35 ms, quindi circa 28 fotogrammi al secondo. L'iPhone mostra il video con un ritardo di circa 0,1–0,3 s, adattato da solo a quanto ci mette il PC a rispondere. Il primo avvio scarica il modello CLIP (circa 570 MB).

## iPhone come webcam (DroidCam / Camo)

In alternativa l'iPhone fa solo da webcam e guardi l'overlay sul PC. Con questo metodo l'iPhone non può anche mostrare l'overlay: quando apri Safari, iOS ferma la fotocamera dell'app webcam e il video diventa verde.

1. Installa un'app "iPhone come webcam" che abbia anche il client per Windows, per esempio **Camo** o **DroidCam** (app sull'iPhone + programma sul PC).
2. Collega l'iPhone via USB (meno ritardo) o Wi‑Fi e avvia il client sul PC.
3. Trova la sorgente della telecamera:
   ```powershell
   .\.venv\Scripts\python.exe aiview.py cameras
   ```
   Stampa per esempio `iPhone trovato: python aiview.py live --source msmf:1`.
   DroidCam funziona solo tramite Media Foundation (`msmf:N`), non con l'indice DirectShow.
   Puoi anche usare il nome: `--source droidcam`, ma l'avvio è più lento perché prima cerca tra le telecamere.
4. Usa l'obiettivo **1x** (lo 0,5x distorce troppo per la stima della velocità).

In alternativa, qualsiasi app che trasmetta un flusso RTSP/HTTP va bene: `--source rtsp://...`.

## Uso

```powershell
# Live con l'iPhone in Safari (vedi sopra)
.\.venv\Scripts\python.exe aiview.py live --source phone

# Live con webcam o DroidCam (q esci, r avvia/ferma registrazione, h mostra/nascondi HUD, s screenshot)
.\.venv\Scripts\python.exe aiview.py live --source msmf:1

# Clip registrata -> clip_aiview.mp4 accanto all'originale
.\.venv\Scripts\python.exe aiview.py process C:\Video\clip.mp4

# Cartella intera, con anteprima
.\.venv\Scripts\python.exe aiview.py process C:\Video\auto -o C:\Video\out --preview
```

Per le clip dall'iPhone registra in **SDR**: Impostazioni › Fotocamera › Registra video › HDR disattivato, e Formati › "Più compatibile". Con le clip HDR/Dolby Vision i colori escono slavati.

Le registrazioni live vanno in `recordings/`, gli screenshot in `screenshots/`.

## Guardare l'overlay da un altro dispositivo

Con una webcam o con DroidCam, il PC può mandare il video elaborato a un telefono o tablet, che lo guarda in Safari:

```powershell
.\.venv\Scripts\python.exe aiview.py live --source msmf:1 --serve
```

- Il programma stampa uno o più indirizzi del tipo `http://192.168.1.20:8080/?k=xxxxxxxx`: aprilo in Safari sull'iPhone (stessa rete Wi‑Fi, o portatile collegato all'hotspot dell'iPhone).
- La chiave `k` serve perché altri sulla stessa rete non vedano la telecamera. Resta uguale tra un avvio e l'altro (file `.stream_token`), quindi puoi salvarla come segnalibro o con "Aggiungi alla schermata Home".
- I pulsanti in basso nella pagina: **REC** avvia/ferma la registrazione sul PC, **HUD** mostra/nasconde il pannello, **FOTO** salva uno screenshot sul PC.
- `--no-window` non apre la finestra sul PC (si guarda solo dal telefono, Ctrl+C per uscire).
- La prima volta Windows chiede se consentire Python sulla rete: consenti sulle reti **private**.
- Lo stream è ridotto a 960 px di larghezza per non pesare sulla rete (`stream.max_width` in `config.yaml`).

Non usarlo sullo stesso iPhone che fa da webcam con DroidCam: iOS ferma la fotocamera appena passi a Safari. Per avere telecamera e schermo sullo stesso iPhone usa `--source phone`.

## Calibrare la velocità

La velocità è stimata guardando come scorre l'asfalto davanti all'auto, quindi l'iPhone deve essere fisso e puntato avanti.

1. Monta l'iPhone in auto, poi:
   ```powershell
   .\.venv\Scripts\python.exe aiview.py calibrate --source phone
   ```
   (oppure `--source msmf:1` con DroidCam, o `--source clip.mp4`). Con `phone`, apri la pagina sull'iPhone come per il live: dopo 2 secondi di video il PC blocca un fotogramma. Clic sinistro sull'orizzonte, clic destro sul bordo del cofano, INVIO. Poi inserisci l'altezza dell'iPhone da terra e il campo visivo.
2. L'area verde è la strada usata per la stima: deve coprire asfalto, non il cofano.
3. Fai un tratto a velocità costante (da passeggero) e confronta con il tachimetro. In `config.yaml` metti `speed.scale = tachimetro / valore mostrato`.

Precisione attesa dopo la taratura: circa ±10–15% su strada normale. Peggiora su asfalto liscio e uniforme, di notte, sulle buche e in curva stretta.

## Privacy

- Targhe: rilevate a ogni frame. Il blur resta agganciato al veicolo anche se per qualche frame la targa non viene vista.
- Volti: sfocata la zona testa di ogni persona rilevata.
- Se il modello delle targhe non si carica, `process` e la registrazione live (anche il REC sull'iPhone) **si rifiutano di salvare** il video. `--no-blur` disattiva tutto, sconsigliato se pubblichi.
- Cosa esce dal PC: al servizio meteo [Open-Meteo](https://open-meteo.com) solo la posizione arrotondata a circa 1 km, ogni 15 minuti. Con il cloud attivo, ad Anthropic i ritagli delle auto e la vista dell'abitacolo, già sfocati. Le coordinate GPS non vengono mostrate sullo schermo né salvate.

## Riconoscimento con Claude (facoltativo)

In locale CLIP indovina marca, modello, colore e tipo in pochi millisecondi, ma sbaglia spesso il modello. Con il cloud attivo, per ogni auto abbastanza vicina il PC chiede anche a Claude (una sola volta per auto); quando arriva la risposta la scheda passa da `LOCALE` a `CLOUD` e aggiunge la generazione. Lo stesso per la tua auto, dall'abitacolo.

1. Serve un account della [Claude Console](https://platform.claude.com) (separato da claude.ai, con il suo credito prepagato). Crea una chiave API in Settings › API keys.
2. Nella cartella del progetto apri il file della chiave, incolla la chiave, salva e chiudi:
   ```powershell
   notepad .anthropic_key
   ```
   Il file è escluso da git e lo legge solo questo programma. Evita invece di impostare `ANTHROPIC_API_KEY` per tutto l'utente con `setx`: varrebbe anche per altri programmi, Claude Code compreso. Se hai installato la CLI `ant`, va bene anche `ant auth login` al posto della chiave.
3. Sull'iPhone il tasto **CLOUD** lo accende e lo spegne durante la sessione: azzurro = acceso, giallo = acceso ma c'è un problema (chiave mancante o rifiutata, niente rete, limite di spesa), grigio = spento, solo riconoscimento locale. `cloud.enabled` in `config.yaml` decide come parte (`true` = acceso). Finché non lo accendi almeno una volta, il PC non si collega ad Anthropic. Se aggiungi la chiave a sessione avviata, spegni e riaccendi il tasto.

Costo indicativo con `claude-opus-5-5` (predefinito): circa 1 centesimo di dollaro per auto. Con `claude-haiku-5-5` circa 40 volte meno, ma meno preciso. Ogni sessione si ferma da sola a `cloud.max_requests` richieste (100) o a `cloud.max_usd` dollari stimati (1,00); la spesa stimata è nella riga LINK dell'iPhone. Senza rete o senza credenziale resta tutto locale. Se un controllo di sicurezza rifiuta una richiesta, risponde un altro modello (fallback lato server); il cloud funziona solo con `live --source phone`.

## Benchmark: l'iPhone ce la fa da solo?

Per capire se un giorno si può fare a meno del PC, questa pagina fa girare gli stessi modelli direttamente in Safari sull'iPhone (onnxruntime-web, sulla GPU con WebGPU o sulla CPU):

```powershell
.\.venv\Scripts\python.exe aiview.py bench
```

1. La prima volta il PC prepara i modelli in `web_models/`, servono alcuni minuti e circa 250 MB su disco (ogni modello anche in versione fp16, a mezza precisione).
2. Poi stampa un indirizzo `https://.../bench?k=...` da aprire in Safari, con Tailscale acceso come per il live, e quanti MB scaricherà l'iPhone.
3. Sull'iPhone i modelli si scaricano una volta sola (meglio col Wi-Fi), poi restano nel browser. Per la GPU serve WebGPU, attivo da iOS 26.

La pagina ha tre passi:

- **Velocità dei modelli**: ogni modello (oggetti, targhe, marca/modello, in più misure, fp32 e fp16) gira 20 volte sulla stessa foto della fotocamera, su GPU (WebGPU), NPU (WebNN, solo se il browser lo offre: è l'unica strada dal browser verso il Neural Engine) o CPU; la tabella mostra caricamento, tempo di calcolo e FPS.
- **Prova dal vivo**: fotocamera, oggetti e targhe e volti sfocati, come in auto, con le targhe anche a fotogrammi alterni. La prova da 3 o 5 minuti confronta gli FPS dell'inizio con quelli della fine, così si vede se il telefono si scalda e rallenta.
- **Risultati**: ogni test arriva al PC appena finisce (riepilogo nella finestra, file in `bench_results/`, uno per sessione). Se iOS ricarica la pagina, i test fatti restano e la serie riprende da sola. Il file contiene solo il modello di telefono/browser e i tempi, niente immagini.

## App nativa per iPhone (prototipo)

Il modo più efficiente di far girare tutto sull'iPhone è un'app vera che usa Core ML sul Neural Engine, che dal browser non si raggiunge. In `native/` c'è un prototipo: fotocamera, oggetti, marca/modello e colore, con le misure di velocità, temperatura e batteria e una prova di 5 minuti. Si costruisce in cloud con GitHub Actions (non serve un Mac) e si installa da Windows con Sideloadly: istruzioni in [native/README.md](native/README.md).

## Configurazione

Tutto è in `config.yaml`: modello YOLO (`yolo11n.pt` più veloce, `yolo11m.pt` più preciso), classi, soglie, stile del blur (`blur` / `pixelate`), colori e testi dell'HUD, encoder (NVENC o x264), riconoscimento locale (`recognition`: modello CLIP, dimensione minima delle auto, quante tenerne in galleria), iPhone (`phone`: risoluzione, qualità, titolo, meteo, qualità del video registrato) e cloud (`cloud`).

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Il test della velocità genera una strada sintetica in prospettiva a velocità nota (30/50/90 km/h, e da fermo) e verifica che la stima resti entro il 5%. Gli altri controllano il collegamento con l'iPhone (chiave, pagina, fotogrammi e risposte, galleria, GPS), la scena (classi stabili, galleria e contatori che sopravvivono a una ricarica della pagina), il cloud con un client finto (senza rete e senza costi, incluso il tasto CLOUD) e le pagine del benchmark (chiave, file consentiti, invio dei risultati).

## Licenze

Il codice di questo progetto è MIT (vedi `LICENSE`). Le dipendenze hanno le loro licenze: Ultralytics YOLO è **AGPL-3.0** (per uso personale nessun problema; se distribuisci il programma o lo offri come servizio valgono gli obblighi AGPL), open-image-models e open_clip sono MIT. I pesi di MobileCLIP2 (usati dalla pagina di benchmark e dall'app nativa) sono di Apple e hanno una licenza propria, indicata nella pagina del modello.
